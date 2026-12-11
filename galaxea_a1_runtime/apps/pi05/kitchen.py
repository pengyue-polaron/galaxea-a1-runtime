"""Kitchen Object Placement through Camera Bridge and the guarded A1 Robot service."""

from __future__ import annotations

import argparse
import json
import signal
import socket
import threading
import time
from contextlib import ExitStack, suppress
from itertools import count
from pathlib import Path

import numpy as np
from embodied_ops.operator_panel import announce_progress

from galaxea_a1_runtime.apps.pi05.kitchen_eef import (
    absolute_eef_chunk,
    eef_joint_command,
)
from galaxea_a1_runtime.apps.pi05.kitchen_model import (
    EEF_CONTRACT,
    HORIZON,
    KitchenConfig,
    commands_for_chunk,
    REPLAN_STEPS,
    kitchen_rgb,
    load_config,
    load_verified_stats,
)
from galaxea_a1_runtime.apps.pi05.kitchen_preview import record_model_input
from galaxea_a1_runtime.apps.pi05.kitchen_worker import (
    open_worker,
    receive_result,
    send,
)
from galaxea_a1_runtime.configuration.paths import KITCHEN_CONFIG
from galaxea_a1_runtime.console import info, success
from galaxea_a1_runtime.hardware.eef_bridge import pose_msg_to_xyz_quat
from galaxea_a1_runtime.hardware.freshness import LatestMessageCache
from galaxea_a1_runtime.hardware.video_recorder import recording_run_id
from galaxea_a1_runtime.runtime.ros_feedback import (
    A1JointStateCache,
    GripperFeedbackCache,
)
from galaxea_a1_runtime.policies.eef_actions import build_action_transform_config


class LiveObservations:
    def __init__(self, config: KitchenConfig, root: Path, resources: ExitStack):
        from galaxea_a1_runtime.apps.policy_camera import PolicyCameraSession
        from galaxea_a1_runtime.runtime.ros1_env import configure_ros1_python

        configure_ros1_python(root)
        import rospy
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import JointState

        rospy.init_node(
            "kitchen_pi05_observation", anonymous=True, disable_signals=True
        )
        self.config = config
        self.pose = LatestMessageCache()
        self.joints = A1JointStateCache(config.system.joint_safety.names)
        self.gripper = GripperFeedbackCache()
        topics = config.system.topics
        for topic, message, callback in (
            (topics.eef_pose, PoseStamped, self.pose.callback),
            (topics.joint_states, JointState, self.joints.callback),
            (topics.gripper_feedback, JointState, self.gripper.callback),
        ):
            subscriber = rospy.Subscriber(topic, message, callback, queue_size=1)
            resources.callback(subscriber.unregister)
        self.cameras = PolicyCameraSession(
            config.system, front_key="front", wrist_key="wrist"
        )
        resources.callback(self.cameras.close)

    def read_joints(self) -> np.ndarray | None:
        return self.joints.positions(
            max_age_s=self.config.system.joint_safety.max_feedback_age_s
        )

    def read(self, after: float, stop: threading.Event) -> dict[str, np.ndarray] | None:
        system = self.config.system
        deadline = time.monotonic() + system.joint_safety.state_timeout_s
        while not stop.is_set() and time.monotonic() < deadline:
            images = self.cameras.read_observation(after_monotonic_s=after)
            pose = pose_msg_to_xyz_quat(
                self.pose.get(max_age_s=system.eef.max_feedback_age_s),
                min_quat_norm=system.eef.min_quat_norm,
            )
            joints = self.read_joints()
            gripper = self.gripper.normalized(
                max_age_s=system.joint_safety.max_feedback_age_s,
                stroke_min_mm=system.gripper.stroke_min_mm,
                stroke_max_mm=system.gripper.stroke_max_mm,
            )
            if (
                images is not None
                and pose is not None
                and joints is not None
                and gripper is not None
            ):
                xyz, quaternion = pose
                state = np.asarray(
                    (*xyz, *quaternion, *joints, gripper), dtype=np.float32
                )
                if images["front"].shape != (480, 480, 3) or images["wrist"].shape != (
                    480,
                    640,
                    3,
                ):
                    raise ValueError(
                        "Live Kitchen cameras differ from the checkpoint training geometry"
                    )
                return {**images, "state": state}
            stop.wait(0.005)
        if stop.is_set():
            return None
        raise RuntimeError(
            "No fresh paired RGB, EEF pose, joint feedback and gripper feedback for Kitchen"
        )


def predict(
    worker: socket.socket,
    observation: dict[str, np.ndarray],
    prompt: str,
    timeout_s: float,
    *,
    action_dim: int,
    preview_task: str | None = None,
) -> tuple[np.ndarray, int]:
    observation = {
        **observation,
        "front": kitchen_rgb(observation["front"]),
        "wrist": kitchen_rgb(observation["wrist"]),
    }
    worker.settimeout(timeout_s)
    send(worker, prompt=np.array(prompt), **observation)
    result = receive_result(worker)
    actions, capped = result["actions"], int(result["capped"])
    if (
        actions.shape != (HORIZON, action_dim)
        or not np.isfinite(actions).all()
        or np.any((actions[:, -1] < 0.0) | (actions[:, -1] > 1.0))
        or not 0 <= capped <= HORIZON
    ):
        raise ValueError("π0.5 worker returned invalid actions")
    if preview_task is not None:
        with suppress(OSError):
            record_model_input(observation["front"], observation["wrist"], preview_task)
    return actions, capped


def offline(
    config: KitchenConfig, worker: socket.socket, samples: Path, stop: threading.Event
) -> None:
    total = clipped = rejected = 0
    task_ids = {prompt: task for task, prompt in config.prompts.items()}
    eef_mode = config.action_contract == EEF_CONTRACT
    action_config = build_action_transform_config(system=config.system)
    with np.load(samples, allow_pickle=False) as bundle:
        if eef_mode and (
            "episode_origin" not in bundle
            or bundle["episode_origin"].shape != (len(bundle["prompt"]), 7)
        ):
            raise ValueError(
                "EEF samples require one recorded episode-origin pose per observation"
            )
        for i, prompt in enumerate(bundle["prompt"]):
            if stop.is_set():
                break
            obs = {key: bundle[key][i] for key in ("front", "wrist", "state")}
            started = time.monotonic()
            actions, count = predict(
                worker, obs, str(prompt), 10.0, action_dim=config.action_dim
            )
            clipped += count
            total += 1
            try:
                if eef_mode:
                    absolute_eef_chunk(
                        actions,
                        bundle["episode_origin"][i],
                        action_config,
                        config.steps_per_chunk,
                    )
                else:
                    commands_for_chunk(actions, config)
            except ValueError as exc:
                info(f"Recorded sample {i + 1} rejected by action validation: {exc}")
                rejected += 1
            info(
                f"Recorded sample {i + 1} {task_ids[str(prompt)]} "
                f"time={(time.monotonic() - started) * 1000:.1f}ms capped={count}"
            )
    success(
        f"Recorded inference complete: chunks={total} capped_gripper_values={clipped} action_rejections={rejected}"
    )


def live(
    config: KitchenConfig,
    root: Path,
    worker: socket.socket,
    task: str,
    execute: bool,
    stop: threading.Event,
    *,
    steps_per_chunk: int,
    max_steps: int | None = None,
) -> None:
    max_steps = config.max_steps if max_steps is None else max_steps
    if not execute:
        dry_run_steps = steps_per_chunk * config.dry_run_chunks
        max_steps = (
            dry_run_steps if max_steps is None else min(max_steps, dry_run_steps)
        )
    max_chunks = None if max_steps is None else (max_steps - 1) // steps_per_chunk + 1
    budget = (
        "unlimited action steps"
        if max_steps is None
        else f"max {max_steps} action steps"
    )
    info(f"Kitchen plan: {steps_per_chunk} steps per replan, {budget}")
    completed_steps = 0

    def report_steps(*, force: bool = False) -> None:
        announce_progress(
            "inference-steps",
            "Action steps" if execute else "Dry-run steps",
            completed_steps,
            max_steps,
            force=force,
        )

    with ExitStack() as resources:
        resources.callback(report_steps, force=True)
        observations = LiveObservations(config, root, resources)
        prompt = config.prompts[task]
        announce_progress(
            "inference",
            "Kitchen inference",
            0,
            None,
            phase="Warming up",
            detail="Reading cameras and robot feedback",
            force=True,
        )
        warmup = observations.read(0.0, stop)
        if warmup is None:
            return
        eef_mode = config.action_contract == EEF_CONTRACT
        episode_origin = warmup["state"][:7].copy()
        action_config = build_action_transform_config(system=config.system)
        solver = None
        if execute and eef_mode:
            from galaxea_a1_runtime.hardware.eef_ik import build_eef_ik_solver

            solver = build_eef_ik_solver(config.system)
            resources.callback(solver.close)
        warmup_actions, _ = predict(
            worker, warmup, prompt, 10.0, action_dim=config.action_dim
        )
        service = config.system.robot_service
        robot = None
        if execute and config.recording_enabled:
            if stop.is_set():
                return
            if config.recording_root is None:
                raise ValueError("Inference recording output is not configured")
            identity = recording_run_id(
                f"{config.collection_id}-{task}-{config.weights_id}"
            )
            front_path, wrist_path = observations.cameras.start_camera_recording(
                output_root=config.recording_root, run_id=identity
            )
            info(f"Recording: front={front_path}, wrist={wrist_path}")
        if execute:
            from galaxea_a1_protocol import A1RuntimeClient

            warmup_steps = min(steps_per_chunk, max_steps or steps_per_chunk)
            if solver is not None:
                targets = absolute_eef_chunk(
                    warmup_actions, episode_origin, action_config, warmup_steps
                )
                eef_joint_command(targets[0], solver, observations.read_joints)
            else:
                commands_for_chunk(warmup_actions, config, steps=warmup_steps)
            if stop.is_set():
                return
            robot = A1RuntimeClient(
                endpoint=service.endpoint,
                client_name="kitchen-pi05",
                connect_timeout_s=service.device_connect_timeout_s,
                rpc_timeout_s=service.rpc_timeout_s,
            )
            robot.connect()
            resources.callback(robot.disconnect)
        period = 1.0 / config.rate_hz
        next_request_after = time.monotonic()
        chunks = count(1) if max_chunks is None else range(1, max_chunks + 1)
        for chunk in chunks:
            steps = steps_per_chunk
            if max_steps is not None:
                steps = min(steps, max_steps - completed_steps)
            query_started = time.monotonic()
            obs = observations.read(next_request_after, stop)
            if obs is None:
                return
            started = time.monotonic()
            actions, capped = predict(
                worker,
                obs,
                prompt,
                service.command_timeout_s,
                action_dim=config.action_dim,
                preview_task=task,
            )
            elapsed = time.monotonic() - started
            if stop.is_set():
                return
            try:
                if eef_mode:
                    commands = absolute_eef_chunk(
                        actions, episode_origin, action_config, steps
                    )
                    validation = "EEF workspace in range"
                else:
                    commands = commands_for_chunk(actions, config, steps=steps)
                    validation = "in range"
            except ValueError as exc:
                if execute:
                    raise
                validation = str(exc)
                commands = []
            print(
                json.dumps(
                    {
                        "chunk": chunk,
                        "task": task,
                        "inference_ms": round(elapsed * 1000, 2),
                        "observe_and_infer_ms": round(
                            (time.monotonic() - query_started) * 1000, 2
                        ),
                        "capped_gripper_values": capped,
                        "scheduled_steps": len(commands),
                        "action_validation"
                        if eef_mode
                        else "joint_validation": validation,
                    }
                ),
                flush=True,
            )
            if robot is not None:
                for step, command in enumerate(commands):
                    if stop.is_set():
                        return
                    tick = time.monotonic()
                    if solver is not None:
                        command = eef_joint_command(
                            command, solver, observations.read_joints
                        )
                        if stop.is_set():
                            return
                    robot.command(command)
                    completed_steps += 1
                    report_steps()
                    if step + 1 < len(commands):
                        if stop.wait(max(0.0, period - (time.monotonic() - tick))):
                            return
            else:
                completed_steps += steps
                report_steps()
            step_progress = (
                str(completed_steps)
                if max_steps is None
                else f"{completed_steps}/{max_steps}"
            )
            announce_progress(
                "inference",
                "Kitchen inference",
                chunk,
                max_chunks,
                phase="Executing" if execute else "Dry run",
                detail=(
                    f"{step_progress} "
                    f"{'executed' if execute else 'planned'} steps · "
                    f"{elapsed * 1000:.0f} ms per chunk · {capped} gripper targets capped"
                ),
                force=chunk == max_chunks,
            )
            next_request_after = time.monotonic()
        success(
            f"Kitchen {'execution' if execute else 'live dry run'} finished after {max_chunks} chunks ({completed_steps} {'executed' if execute else 'planned'} action steps)"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "offline", "dry-run", "run"))
    parser.add_argument("--config", type=Path, default=KITCHEN_CONFIG)
    parser.add_argument("--task")
    parser.add_argument("--weights")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--steps-per-chunk", type=int, choices=REPLAN_STEPS)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--system-path", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    path = (root / args.config).resolve()
    try:
        config = load_config(path, root, weights_id=args.weights)
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be a positive integer")
    if (
        args.task is not None or args.mode in {"dry-run", "run"}
    ) and args.task not in config.prompts:
        parser.error(f"--task must be one of {', '.join(config.prompts)}")
    steps_per_chunk = args.steps_per_chunk or config.steps_per_chunk
    load_verified_stats(
        config.checkpoint,
        config.sha256,
        expected_contract=config.action_contract,
        system=config.system,
    )
    if args.mode == "validate":
        if args.system_path:
            print(config.system.path)
        else:
            success("Inference deployment validated")
        return 0
    if args.mode == "offline" and args.samples is None:
        parser.error("offline requires --samples")
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    if args.mode in {"dry-run", "run"}:
        info(f"Weights: {config.weights_id}")
        announce_progress(
            "inference",
            "Kitchen inference",
            0,
            None,
            phase="Loading model",
            detail="Preparing the checkpoint on the 5090",
            force=True,
        )
    try:
        with open_worker(config, root) as worker:
            if args.mode == "offline":
                offline(config, worker, args.samples, stop)
            else:
                live(
                    config,
                    root,
                    worker,
                    args.task,
                    args.mode == "run",
                    stop,
                    steps_per_chunk=steps_per_chunk,
                    max_steps=args.max_steps,
                )
    except (EOFError, BrokenPipeError, ConnectionResetError):
        if not stop.is_set():
            raise
    if stop.is_set():
        info("Kitchen stopped on request.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
