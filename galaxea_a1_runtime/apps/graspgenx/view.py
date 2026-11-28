"""View saved GraspGenX results without loading model weights or opening hardware."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--robot-plan", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--system", type=Path)
    parser.add_argument("--observation", type=Path)
    args = parser.parse_args()
    report = json.loads((args.result / "report.json").read_text())
    run = report["arguments"]
    assets = Path(run["gripper_assets"]).resolve()
    checkpoint = Path(run["checkpoint_root"]).resolve()
    if not assets.is_dir() or not checkpoint.is_dir():
        raise FileNotFoundError("Saved run's asset directories are unavailable")
    os.environ["GRASPGENX_GRIPPER_CFG_DIR"] = str(assets)
    os.environ["GRASPGENX_CHECKPOINT_DIR"] = str(checkpoint)
    args.scene = Path(run["scene"])

    import numpy as np

    from graspgenx.x_grippers import resolve_gripper_info

    from galaxea_a1_runtime.apps.graspgenx.preview import serve

    with np.load(args.scene / "scene.npz", allow_pickle=False) as scene:
        points = scene["scene_xyz"].copy()
        colors = scene["scene_rgb"].copy()
        target = scene["target_mask"].copy()
    with np.load(args.result / "grasps.npz", allow_pickle=False) as result:
        poses = result["poses"].copy()
        scores = result["scores"].copy()
        shown = result["displayed_indices"].copy()
    if args.robot_plan:
        if not args.calibration or not args.system:
            parser.error("--robot-plan requires --calibration and --system")
        from galaxea_a1_runtime.apps.graspgenx.calibration import sha256
        from galaxea_a1_runtime.apps.graspgenx.deployment_calibration import (
            load_robot_calibration,
        )
        from galaxea_a1_runtime.configuration.system import load_system_config

        plan = json.loads(args.robot_plan.read_text())
        inputs = plan["inputs_sha256"]
        for path, digest in inputs.items():
            if sha256(Path(path)) != digest:
                raise ValueError(f"Robot plan input changed: {path}")
        for path in (args.calibration, args.system, args.result / "grasps.npz"):
            if str(path.resolve()) not in inputs:
                raise ValueError(f"Robot plan does not reference {path}")
        if not plan["offline_ik_passed"]:
            raise ValueError("Only a complete offline IK plan can be displayed")
        calibration = load_robot_calibration(
            args.calibration, load_system_config(args.system)
        )
        args.robot_plan_data = plan
        args.camera_from_base = np.linalg.inv(calibration["base_from_camera"])
        candidate = plan["candidate_id"]
        shown = np.array([candidate, *(i for i in shown if i != candidate)])
    if args.observation:
        if not args.robot_plan:
            parser.error("--observation requires --robot-plan")
        observation = json.loads((args.observation / "report.json").read_text())
        arrival = json.loads((args.observation / "arrival.json").read_text())
        waypoint_index = arrival.get("waypoint_index", 0)
        if type(waypoint_index) is not int or not 0 <= waypoint_index < len(
            plan["waypoints"]
        ):
            raise ValueError("Invalid arrival waypoint index")
        if (
            observation["camera_serial"] != report["scene"]["camera_serial"]
            or observation["joint_positions"] != arrival["observed_joint_positions"]
            or arrival["target_joint_positions"]
            != plan["waypoints"][waypoint_index]["ik"]["joint_positions"]
        ):
            raise ValueError("Arrival observation does not match this plan/setup")
        args.arrival_data = arrival
    gripper = resolve_gripper_info(
        run["gripper"], str(assets / "gripper_descriptions/assets")
    )
    serve(args, points, colors, target, poses, scores, shown, gripper)


if __name__ == "__main__":
    main()
