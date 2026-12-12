"""One live pick: reset, chat-selected target, GraspGenX, guarded grasp and lift."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import subprocess

import numpy as np

from .pick_runtime import pick_runtime
from .pick_config import NUMERICAL_WORKER_ENV, load_pick_config, validate_pick_artifacts
from .calibration import sha256
from .pick_protocol import select_target, status, write_json
from .pick_geometry import matrix
from .pick_planning import PlannedPick, plan_pick
from .pick_place import PlaceTarget
from .pick_support import PlacementRegionRejected
from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.hardware.fast_ik import build_fast_ik_solver
from galaxea_a1_runtime.runtime.a1_client import A1ClientError
from galaxea_a1_runtime.runtime.local_ipc import process_state_root


def invoke(config, module, *arguments, token=None):
    import embodied_ops

    emb_parent = Path(embodied_ops.__file__).resolve().parent.parent
    env = {**os.environ, **NUMERICAL_WORKER_ENV}
    env["PYTHONPATH"] = os.pathsep.join(
        (
            str(config.root / "src"),
            str(config.root / "external/graspgenx"),
            str(emb_parent),
        )
    )
    command = [
        str(config.root / ".venv/bin/python")
        if module in {"prepare", "registration_capture"}
        else str(config.paths["model_python"]),
        "-m",
        "galaxea_a1_runtime.apps.graspgenx." + module,
    ]
    command.extend(str(x) for x in arguments)
    # MCP reserves stdout for JSON-RPC. Helpers only read observations or run inference.
    if token is None:
        subprocess.run(command, cwd=config.root, env=env, check=True)
        return
    token.raise_if_cancelled()
    with subprocess.Popen(
        command, cwd=config.root, env=env, stdout=sys.stderr
    ) as child:
        while child.poll() is None:
            if token.event.wait(0.05):
                child.kill()
                token.raise_if_cancelled()
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)


def capture(config, output, *, token=None):
    invoke(
        config,
        "registration_capture",
        "--system",
        config.paths["system"],
        "--camera-info",
        config.paths["camera_info"],
        "--duration-s",
        config["capture_duration_s"],
        "--max-joint-range-rad",
        config["capture_joint_range_rad"],
        "--max-time-skew-s",
        config["capture_skew_s"],
        "--output",
        output,
        token=token,
    )


def prepare_scene(config, initial, box, target, scene, *, token=None):
    invoke(
        config,
        "prepare",
        "--capture",
        initial,
        "--box",
        *box,
        "--target",
        target,
        "--output",
        scene,
        token=token,
    )


def run(config, job, target, destination=None):
    from .pick_motion import PickMotion

    validate_pick_artifacts(config)
    system = load_system_config(config.paths["system"])
    motion = None
    with pick_runtime(config, job):
        try:
            status(job, "starting", target=target)
            solver = build_fast_ik_solver(system)
            motion = PickMotion(config, system, solver)
            status(job, "resetting", target=target)
            needs_reset = (
                np.max(np.abs(np.asarray(motion.current()) - motion.pose.positions))
                > motion.pose.motion.goal_tolerance_rad
            )
            # Capture while parked; open only when the screened motion is ready.
            if needs_reset:
                motion.move(motion.pose.positions, reset=True)
            initial = job / "capture"
            capture(config, initial)
            selection_feedback = None
            selection_limit = config["place_selection_attempts"] if destination else 1
            for selection_attempt in range(1, selection_limit + 1):
                selection = select_target(
                    job,
                    target,
                    initial,
                    config["selection_timeout_s"],
                    destination=destination,
                    attempt=selection_attempt,
                    feedback=selection_feedback,
                )
                scene = job / "scene"
                if selection_attempt == 1:
                    box = selection["box"]
                    prepare_scene(config, initial, box, target, scene)
                try:
                    placement = (
                        PlaceTarget.from_scene(
                            config,
                            system,
                            initial,
                            scene,
                            selection["place_box"],
                            destination,
                        )
                        if destination
                        else None
                    )
                except PlacementRegionRejected as exc:
                    if selection_attempt == selection_limit:
                        raise
                    selection_feedback = {
                        "rejected_place_box": selection["place_box"],
                        "fixed_source_box": box,
                        "reason": str(exc),
                    }
                    continue
                break
            if placement is not None:
                write_json(
                    job / "place_target.json", placement.record(), exclusive=True
                )
            pick = plan_pick(
                config,
                system,
                solver,
                motion,
                job,
                initial,
                target,
                invoke,
                start_joints=motion.current(),
                placement=placement,
            )
            execute_pick(
                motion,
                pick,
                placement=placement,
                destination=destination,
            )
        finally:
            if sys.exc_info()[0] is not None and motion is not None:
                try:
                    feedback = motion.arm.controller_status
                except A1ClientError as exc:
                    feedback = {"error": str(exc)}
                write_json(job / "failure_feedback.json", feedback)
                log = process_state_root() / "a1-runtime.log"
                if log.is_file():
                    with (job / "relay_failure.log").open("w") as relay_log:
                        subprocess.run(
                            ["tail", "-n", "80", str(log)],
                            stdout=relay_log,
                            check=False,
                        )


def execute_pick(
    motion,
    pick: PlannedPick,
    *,
    placement=None,
    destination=None,
    before_arm=None,
):
    """Recheck the scene and execute only the screened routes in one lease."""
    config, system, solver = motion.config, motion.system, motion.solver
    job, initial, target = pick.job, pick.capture, pick.target
    scene = job / "scene"
    plan, geometry = pick.plan, pick.geometry
    approach_route, carry_route, retreat_route = pick.approach, pick.carry, pick.retreat
    place_execution = pick.placement
    # One fresh scene comparison covers the selection/inference/planning delay.
    fresh_capture = job / "before_motion"
    capture(config, fresh_capture, token=motion.token)
    previous = np.load(initial / "capture.npz", allow_pickle=False)["depth_mm"].astype(
        float
    )
    current = np.load(fresh_capture / "capture.npz", allow_pickle=False)[
        "depth_mm"
    ].astype(float)
    import cv2

    mask = cv2.imread(str(scene / "mask.png"), 0) > 0
    valid = mask & (previous > 0) & (current > 0)
    if (
        valid.sum() < 100
        or np.quantile(np.abs(previous[valid] - current[valid]), 0.9) / 1000
        > config["scene_change_m"]
    ):
        raise RuntimeError("Target moved since selection; request a new pick")
    if placement is not None:
        x, y, w, h = placement.box
        old_patch, new_patch = (
            previous[y : y + h, x : x + w],
            current[y : y + h, x : x + w],
        )
        known = (old_patch > 0) & (new_patch > 0)
        if (
            known.mean() < config["place_min_depth_fraction"]
            or np.quantile(np.abs(old_patch[known] - new_patch[known]), 0.9) / 1000
            > config["scene_change_m"]
        ):
            raise RuntimeError("放置区域已变化，未开始抓取，请重新发指令")
    motion.check_alignment(approach_route)
    if before_arm is not None:
        before_arm()
    with motion.execution_session():
        motion.check_alignment(approach_route)
        motion.move(motion.current(), grip=1.0)
        status(job, "grasping", target=target, candidate_id=plan["candidate_id"])
        motion.follow(approach_route, geometry)
        try:
            arrived = motion.arrival(np.asarray(plan["grasp"]), grasp=True)
        except RuntimeError:
            motion.check_cancelled()
            # Real tracking errors still require correction before closing.
            arrived = motion.reach(np.asarray(plan["grasp"]), geometry, grasp=True)
        write_json(job / "arrival.json", arrived, exclusive=True)
        closed_q = motion.current()
        closed_tip = matrix(solver, closed_q)
        motion.move(closed_q, grip=0.0)
        width = motion.stroke()
        write_json(
            job / "close.json",
            {"opening_m": width, "joint_positions": list(motion.current())},
            exclusive=True,
        )
        if width <= config["empty_gripper_max_m"]:
            status(job, "empty_grasp", target=target, opening_m=width)
            motion.move(motion.current(), grip=1.0)
            motion.follow(retreat_route, geometry)
            motion.move(motion.current(), grip=0.0)
            return False
        actual_lift = 0.0
        if place_execution is not None:
            status(job, "placing", target=target, destination=destination)

            def carrying_waypoint(index, joints):
                nonlocal actual_lift
                if index == 1:
                    actual_lift = float(matrix(solver, joints)[2, 3] - closed_tip[2, 3])

            motion.follow(
                place_execution["carry"],
                place_execution["carry_geometry"],
                on_waypoint=carrying_waypoint,
            )
            try:
                released_at = motion.arrival(place_execution["release_pose"])
            except RuntimeError:
                motion.check_cancelled()
                # Correct measured tracking error with the held object's
                # collision geometry before allowing release.
                released_at = motion.reach(
                    place_execution["release_pose"],
                    place_execution["carry_geometry"],
                )
            write_json(job / "place_arrival.json", released_at, exclusive=True)
            status(job, "releasing", target=target, destination=destination)
            motion.move(motion.current(), grip=1.0)
            if (
                motion.stroke()
                < system.gripper.stroke_max_mm / 1000 - config["empty_gripper_max_m"]
            ):
                raise RuntimeError("夹爪未充分张开，停止退回")
            status(job, "returning", target=target, destination=destination)
            motion.follow(
                place_execution["retreat"], place_execution["retreat_geometry"]
            )
            motion.move(motion.current(), grip=0.0)
        else:
            actual_lift = 0.0

            def lifted_waypoint(index, joints):
                nonlocal actual_lift
                actual_lift = float(matrix(solver, joints)[2, 3] - closed_tip[2, 3])
                status(
                    job,
                    "returning",
                    target=target,
                    measured_lift_m=actual_lift,
                    opening_m=width,
                    object_lift_verified=False,
                    detail="Continuous lift and return; outcome observed by operator",
                )

            # The apex reverses direction without a presentation dwell.
            motion.follow(carry_route, geometry, on_waypoint=lifted_waypoint)
            # Require measured return to the grasp location before releasing.
            motion.arrival(np.asarray(plan["grasp"]), grasp=True)
            motion.move(motion.current(), grip=1.0)
            motion.follow(retreat_route, geometry)
            motion.move(motion.current(), grip=0.0)
        status(
            job,
            "completed",
            target=target,
            measured_lift_m=actual_lift,
            opening_m=width,
            object_lift_verified=False,
            destination=destination,
            detail="Pick/place/return executed; outcome judged by operator"
            if destination
            else "Grasp/lift/return executed; effect judged by operator",
        )
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    config = load_pick_config(args.config)
    job = args.job.resolve()
    if job.parent != config.spool / "jobs":
        raise ValueError("Job is outside configured spool")
    request = json.loads((job / "request.json").read_text())
    if (
        set(request) not in ({"target"}, {"target", "destination"})
        or not isinstance(request["target"], str)
        or not request["target"].strip()
    ):
        raise ValueError("Expected one nonempty target string")

    if "destination" in request and (
        not isinstance(request["destination"], str)
        or not request["destination"].strip()
        or len(request["destination"]) > 200
    ):
        raise ValueError("Expected explicit placement destination")

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Pick interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    # If the resident owner disappears, run the same fail-closed cleanup.
    import ctypes

    owner_pid = os.getppid()
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot bind worker lifetime to owner")
    if os.getppid() != owner_pid:
        raise RuntimeError("Pick service disappeared before worker startup")
    write_json(
        job / "inputs.json",
        {
            "configuration": str(config.path),
            "behavior": config.values,
            "paths": {key: str(value) for key, value in config.paths.items()},
            "file_sha256": {
                str(path): sha256(path)
                for path in [config.path, *config.paths.values()]
                if path.is_file() and path.suffix in {".toml", ".json"}
            },
        },
        exclusive=True,
    )
    try:
        run(config, job, request["target"], request.get("destination"))
    except BaseException as exc:
        status(
            job,
            "failed",
            target=request["target"],
            error=str(exc) or type(exc).__name__,
        )
        raise


if __name__ == "__main__":
    main()
