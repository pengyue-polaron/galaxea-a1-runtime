"""Convert calibrated GraspGenX candidates to A1 EEF targets and check offline IK.

There is deliberately no ROS publisher or execute option. Saved scenes and
predicted joint seeds cannot authorize live motion.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from galaxea_a1_runtime.apps.graspgenx.calibration import (
    SCENE_FRAME,
    positive,
    provenance,
    read_record,
    sha256,
    transform,
    write_record,
)
from galaxea_a1_runtime.configuration.base import require_exact_keys
from galaxea_a1_runtime.apps.graspgenx.deployment_calibration import (
    load_robot_calibration,
)
from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.runtime.ros_feedback import ordered_joint_positions

TOOL_KEYS = {
    "schema_version",
    "setup_id",
    "measured_at",
    "measured_by",
    "units",
    "tip_link",
    "gripper_id",
    "urdf_sha256",
    "geometry_sha256",
    "tip_from_grasp",
    "approach_axis_grasp",
    "evidence_path",
    "evidence_sha256",
}
OFFLINE_LIMITATIONS = [
    "Snapshot only: no fresh RGB-D, scene-change detection or live target tracking",
    "No swept arm/tool/object collision check, table clearance or transit planning",
    "Predicted IK seeds are not fresh measured feedback or arrival confirmation",
    "No guarded live execution adapter is enabled; no robot commands are published",
]


def load_result(path: Path, system):
    report = read_record(path / "report.json")
    scene = report["scene"]
    if scene["camera_serial"] != system.cameras.front.serial:
        raise ValueError("Saved result camera differs from System AgentView")
    if scene["coordinate_frame"] != SCENE_FRAME:
        raise ValueError("Saved result must use the full color optical frame in meters")
    with np.load(path / "grasps.npz", allow_pickle=False) as archive:
        poses = archive["poses"].copy()
        scores = archive["scores"].copy()
        free = archive["collision_free"].copy()
    if (
        poses.ndim != 3
        or poses.shape[1:] != (4, 4)
        or len(poses) == 0
        or scores.shape != (len(poses),)
        or not np.isfinite(scores).all()
        or free.shape != (len(poses),)
        or free.dtype != bool
    ):
        raise ValueError("Malformed candidate archive")
    for pose in poses:
        transform(pose, "camera_from_grasp")
    return report, poses, scores, free


def geometry_hashes(report: dict) -> dict:
    name = report["gripper"]
    if not isinstance(name, str) or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Invalid gripper id")
    root = Path(report["arguments"]["gripper_assets"])
    directory = root / "gripper_descriptions/assets/x_grippers" / name
    return {name: sha256(directory / name) for name in ("config.json", "coll_mesh.obj")}


def load_tool(path: Path, report: dict, calibration: dict, system):
    tool = read_record(path)
    require_exact_keys(tool, required=TOOL_KEYS, label="tool measurement")
    provenance(tool)
    expected = {
        "units": "m",
        "tip_link": system.eef_ik.tip_link,
        "gripper_id": report["gripper"],
        "urdf_sha256": sha256(system.eef_ik.urdf),
        "setup_id": calibration.get("setup_id")
        or calibration["measurements"]["setup_id"],
        "geometry_sha256": geometry_hashes(report),
    }
    for key, value in expected.items():
        if tool[key] != value:
            raise ValueError(f"Tool measurement {key} does not match this setup/result")
    if not isinstance(tool["evidence_path"], str) or not tool["evidence_path"].strip():
        raise ValueError("Tool geometry/TCP measurement evidence is required")
    evidence = Path(tool["evidence_path"])
    if not evidence.is_absolute():
        evidence = path.parent / evidence
    if sha256(evidence) != tool["evidence_sha256"]:
        raise ValueError("Tool geometry/TCP evidence hash differs")
    tip_from_grasp = transform(tool["tip_from_grasp"], "tip_from_grasp")
    axis = np.asarray(tool["approach_axis_grasp"], dtype=np.float64)
    if (
        axis.shape != (3,)
        or not np.isfinite(axis).all()
        or not np.isclose(np.linalg.norm(axis), 1.0, atol=1e-6, rtol=0)
    ):
        raise ValueError("approach_axis_grasp must be a measured unit direction")
    return tip_from_grasp, axis


def check_workspace(pose: np.ndarray, system) -> None:
    xyz = pose[:3, 3]
    if np.any(xyz < system.eef.xyz_min) or np.any(xyz > system.eef.xyz_max):
        # Capping a geometric grasp would move it off the object.
        raise ValueError(f"Grasp waypoint outside System workspace: {xyz.tolist()}")


def waypoints(
    base_from_camera,
    camera_from_grasp,
    tip_from_grasp,
    axis,
    *,
    approach_m,
    lift_base_m,
    cartesian_step_m,
    open_gripper,
    closed_gripper,
):
    from scipy.spatial.transform import Rotation

    base_from_grasp = base_from_camera @ camera_from_grasp
    grasp = base_from_grasp @ np.linalg.inv(tip_from_grasp)
    pregrasp = grasp.copy()
    pregrasp[:3, 3] -= base_from_grasp[:3, :3] @ axis * approach_m
    lifted = grasp.copy()
    lifted[:3, 3] += lift_base_m
    sequence = [("pregrasp", pregrasp, open_gripper)]
    for label, start, end, grip in (
        ("approach", pregrasp, grasp, open_gripper),
        ("lift", grasp, lifted, closed_gripper),
    ):
        if label == "lift":
            sequence.append(("close", grasp.copy(), closed_gripper))
        count = int(
            np.ceil(np.linalg.norm(end[:3, 3] - start[:3, 3]) / cartesian_step_m)
        )
        for i in range(1, count + 1):
            pose = start.copy()
            pose[:3, 3] += (end[:3, 3] - start[:3, 3]) * i / count
            sequence.append((label, pose, grip))
    return [
        (
            label,
            pose,
            np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat(), grip],
        )
        for label, pose, grip in sequence
    ]


def plan(args, system, report, poses, scores, free) -> dict:
    from galaxea_a1_runtime.hardware.eef_ik import A1EefIkTargetRejected
    from galaxea_a1_runtime.hardware.fast_ik import build_fast_ik_solver

    calibration = load_robot_calibration(args.calibration, system)
    tool, axis = load_tool(args.tool, report, calibration, system)
    if not 0 <= args.candidate_id < len(poses) or not free[args.candidate_id]:
        raise ValueError(
            "Select an existing candidate that passed observed-surface screening"
        )
    approach = positive(args.approach_m, "approach_m")
    step = positive(args.cartesian_step_m, "cartesian_step_m")
    lift = np.asarray(args.lift_base_m)
    if not np.isfinite(lift).all() or np.linalg.norm(lift) == 0:
        raise ValueError("lift_base_m must be a finite nonzero base-frame displacement")
    if not 0 <= args.closed_gripper < args.open_gripper <= 1:
        raise ValueError("Need 0 <= closed_gripper < open_gripper <= 1")
    seed = read_record(args.seed)
    require_exact_keys(
        seed, required={"name", "position", "source"}, label="offline seed"
    )
    if not isinstance(seed["source"], str) or not seed["source"].strip():
        raise ValueError("Offline seed provenance is required")
    joints = ordered_joint_positions(
        SimpleNamespace(**seed),
        system.joint_safety.names,
        label="offline IK seed",
        allow_unnamed=False,
    )
    if set(seed["name"]) != set(system.joint_safety.names):
        raise ValueError("Offline seed must contain exactly the configured joints")
    if np.any(np.asarray(joints) < system.joint_safety.lower_limits) or np.any(
        np.asarray(joints) > system.joint_safety.upper_limits
    ):
        raise ValueError("Offline joint seed outside System limits")
    sequence = waypoints(
        np.asarray(calibration["base_from_camera"]),
        poses[args.candidate_id],
        tool,
        axis,
        approach_m=approach,
        lift_base_m=lift,
        cartesian_step_m=step,
        open_gripper=args.open_gripper,
        closed_gripper=args.closed_gripper,
    )
    for _, pose, _ in sequence:
        check_workspace(pose, system)
    result = {
        "mode": "offline_ik_review",
        "robot_execution": False,
        "candidate_id": args.candidate_id,
        "model_score": float(scores[args.candidate_id]),
        "base_link": system.eef_ik.base_link,
        "tip_link": system.eef_ik.tip_link,
        "joint_names": list(system.joint_safety.names),
        "seed": seed,
        "inputs_sha256": {
            str(path.resolve()): sha256(path)
            for path in (
                args.result / "report.json",
                args.result / "grasps.npz",
                args.calibration,
                args.tool,
                args.seed,
                system.path,
                system.eef_ik.urdf,
            )
        },
        "behavior": {
            key: getattr(args, key)
            for key in (
                "approach_m",
                "lift_base_m",
                "cartesian_step_m",
                "open_gripper",
                "closed_gripper",
            )
        },
        "limitations": OFFLINE_LIMITATIONS,
        "waypoints": [],
        "offline_ik_passed": False,
    }
    solver = build_fast_ik_solver(system)
    try:
        for label, _, action in sequence:
            row = {"phase": label, "action_xyz_xyzw_gripper": action.tolist()}
            result["waypoints"].append(row)
            try:
                solution = solver.solve(joints, action[:3], action[3:7])
                xyz, _ = solver.forward(solution.joint_positions)
                solved_pose = np.eye(4)
                solved_pose[:3, 3] = xyz
                check_workspace(solved_pose, system)
            except (A1EefIkTargetRejected, ValueError) as exc:
                row["rejected"] = str(exc)
                return result
            row["ik"] = asdict(solution)
            joints = solution.joint_positions
    finally:
        solver.close()
    result["offline_ik_passed"] = True
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("inspect", "plan"):
        child = sub.add_parser(command)
        child.add_argument("--system", type=Path, required=True)
        child.add_argument("--result", type=Path, required=True)
        child.add_argument("--output", type=Path, required=True)
        if command == "plan":
            for name in ("calibration", "tool", "seed"):
                child.add_argument(f"--{name}", type=Path, required=True)
            child.add_argument("--candidate-id", type=int, required=True)
            child.add_argument("--approach-m", type=float, required=True)
            child.add_argument("--lift-base-m", type=float, nargs=3, required=True)
            child.add_argument("--cartesian-step-m", type=float, required=True)
            child.add_argument("--open-gripper", type=float, required=True)
            child.add_argument("--closed-gripper", type=float, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    system = load_system_config(args.system)
    report, poses, scores, free = load_result(args.result, system)
    if args.command == "inspect":
        result = {
            "mode": "offline_integration_inventory",
            "robot_execution": False,
            "camera_serial": report["scene"]["camera_serial"],
            "camera_frame": SCENE_FRAME,
            "base_link": system.eef_ik.base_link,
            "tip_link": system.eef_ik.tip_link,
            "gripper_id": report["gripper"],
            "geometry_sha256": geometry_hashes(report),
            "urdf_sha256": sha256(system.eef_ik.urdf),
            "candidate_count": len(poses),
            "screened_candidate_ids": np.flatnonzero(free).tolist(),
            "required_measurements": [
                "AgentView color optical -> base_link, with independent check points",
                "arm_seg6 <- model grasp frame and physical finger geometry evidence",
                "Named joint seed for offline review; fresh feedback for live motion",
            ],
            "limitations": OFFLINE_LIMITATIONS,
            "existing_control_route": [
                system.topics.joint_target,
                system.topics.staged_command,
                system.topics.host_command,
            ],
        }
    else:
        result = plan(args, system, report, poses, scores, free)
    write_record(args.output, result)
    print(f"Saved {args.command} report: {args.output}; robot_execution=false")
    if args.command == "plan" and not result["offline_ik_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
