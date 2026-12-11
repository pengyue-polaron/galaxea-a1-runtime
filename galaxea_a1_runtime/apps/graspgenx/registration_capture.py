"""Read stationary RGB-D and joint samples from the camera and telemetry services."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from galaxea_a1_runtime.apps.graspgenx.calibration import (
    positive,
    read_record,
    sha256,
    write_record,
)
from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.runtime.telemetry_ipc import (
    TelemetryIpcClient,
    joint_positions,
    relay_status,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--camera-info", type=Path, required=True)
    parser.add_argument("--duration-s", type=float, required=True)
    parser.add_argument("--max-joint-range-rad", type=float, required=True)
    parser.add_argument("--max-time-skew-s", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for key in ("duration_s", "max_joint_range_rad", "max_time_skew_s"):
        positive(getattr(args, key), key)
    if args.output.exists():
        raise FileExistsError(args.output)
    system = load_system_config(args.system)
    info = read_record(args.camera_info)
    front = system.cameras.front
    if not front.depth or not front.align_depth_to_color:
        raise ValueError("Enable System AgentView aligned depth first")
    if (info["width"], info["height"]) != (front.width, front.height):
        raise ValueError("CameraInfo dimensions differ from System")
    if (
        info["distortion_model"] != "plumb_bob"
        or info["frame_id"] != "front_color_optical_frame"
    ):
        raise ValueError("Expected AgentView color optical plumb_bob CameraInfo")
    k = np.asarray(info["k"], dtype=float).reshape(3, 3)
    d = np.asarray(info["d"], dtype=float)
    if (
        not np.isfinite(k).all()
        or not np.isfinite(d).all()
        or min(k[0, 0], k[1, 1]) <= 0
    ):
        raise ValueError("Invalid camera intrinsics")

    import cv2
    from galaxea_a1_runtime.hardware.camera_bridge import CameraBridgeReaders

    telemetry = TelemetryIpcClient()
    cameras = CameraBridgeReaders(system.cameras)
    captured_joints = []
    locked_status = None
    relay_received = 0.0
    sample = None
    try:
        cameras.start(timeout_s=system.startup.feedback_timeout_s)
        begin = time.monotonic()
        while time.monotonic() - begin < args.duration_s:
            if cameras.exception() is not None:
                raise RuntimeError("Camera bridge failed") from cameras.exception()
            snapshot = telemetry.poll()
            status = relay_status(snapshot, max_age_s=system.relay.max_status_age_s)
            if status is not None:
                if status["state"] != "LOCKED" or status["enabled_requested"]:
                    raise RuntimeError(
                        "Stationary registration requires the relay LOCKED"
                    )
                locked_status = status
                relay_received = snapshot["relay_status"]["received_at_s"]
            values = joint_positions(
                snapshot,
                system.joint_safety.names,
                max_age_s=system.joint_safety.max_feedback_age_s,
            )
            if values is not None:
                if np.any(
                    np.asarray(values) < system.joint_safety.lower_limits
                ) or np.any(np.asarray(values) > system.joint_safety.upper_limits):
                    raise ValueError("Joint feedback outside System limits")
                joint_sample = snapshot["signals"]["measured_joints"]
                received_at_s = joint_sample["received_at_s"]
                if not captured_joints or received_at_s > captured_joints[-1][1]:
                    captured_joints.append(
                        (joint_sample["source_stamp_ns"], received_at_s, values)
                    )
            if sample is None and time.monotonic() - begin >= args.duration_s / 2:
                pair = cameras.latest_pair()
                if pair is not None:
                    candidate = pair[0]
                    if (
                        time.monotonic() - candidate.monotonic_s
                        <= system.cameras.max_age_s
                    ):
                        sample = candidate
            time.sleep(0.01)
        if sample is None or len(captured_joints) < 2 or locked_status is None:
            raise RuntimeError("Missing fresh RGB-D, joint or relay observations")
        now = time.monotonic()
        if (
            now - captured_joints[-1][1] > system.joint_safety.max_feedback_age_s
            or now - relay_received > system.relay.max_status_age_s
        ):
            raise RuntimeError("Robot feedback became stale")
        q = np.asarray([item[2] for item in captured_joints])
        ranges = np.ptp(q, axis=0)
        if ranges.max() > args.max_joint_range_rad:
            raise RuntimeError(
                f"Arm was not stationary: joint ranges {ranges.tolist()}"
            )
        closest = min(
            captured_joints, key=lambda item: abs(item[1] - sample.monotonic_s)
        )
        skew_s = abs(closest[1] - sample.monotonic_s)
        if skew_s > args.max_time_skew_s:
            raise RuntimeError(
                f"Camera/joint acquisition skew exceeds the limit: {skew_s:g} s"
            )
        depth = sample.value.depth_mm
        if depth is None:
            raise RuntimeError("No aligned depth in camera sample")
        v, u = np.nonzero(depth)
        pixels = np.stack((u, v), axis=-1).astype(np.float64)
        xy = cv2.undistortPoints(pixels[:, None], k, d)[:, 0]
        z = depth[v, u].astype(np.float64) / 1000.0
        points = np.c_[xy * z[:, None], z]
        args.output.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(
            args.output / "capture.npz",
            xyz_m=points.astype(np.float32),
            point_rgb=sample.value.color_bgr[v, u, ::-1],
            depth_mm=depth,
            color_bgr=sample.value.color_bgr,
        )
        cv2.imwrite(str(args.output / "rgb.png"), sample.value.color_bgr)
        write_record(
            args.output / "report.json",
            {
                "camera_serial": front.serial,
                "camera_info": info,
                "camera_seq": sample.seq,
                "camera_stamp_ns": sample.source_stamp_ns,
                "joint_stamp_ns": closest[0],
                "camera_monotonic_s": sample.monotonic_s,
                "joint_monotonic_s": closest[1],
                "monotonic_skew_s": skew_s,
                "joint_names": list(system.joint_safety.names),
                "joint_positions": list(closest[2]),
                "joint_ranges_rad": ranges.tolist(),
                "relay": locked_status,
                "system_sha256": sha256(system.path),
                "urdf_sha256": sha256(system.eef_ik.urdf),
                "capture_arguments": {
                    key: str(val) if isinstance(val, Path) else val
                    for key, val in vars(args).items()
                },
                "robot_commands_published": False,
                "point_count": len(points),
                "depth_units": "Color-aligned uint16 millimeters",
                "coordinate_frame": info["frame_id"],
            },
        )
        print(
            f"Saved {len(points)} points; joint/image skew {skew_s:.6f} s; relay LOCKED: {args.output}"
        )
    finally:
        cameras.close()


if __name__ == "__main__":
    main()
