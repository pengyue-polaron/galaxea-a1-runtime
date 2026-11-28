"""Read a stationary RGB-D/joint sample from the existing camera and ROS owners."""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np

from galaxea_a1_runtime.apps.graspgenx.calibration import (
    positive,
    read_record,
    sha256,
    write_record,
)
from galaxea_a1_runtime.configuration.base import discover_repo_root
from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.runtime.ros_feedback import ordered_joint_positions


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
    from galaxea_a1_runtime.runtime.ros1_env import configure_ros1_python

    configure_ros1_python(discover_repo_root(system.path))
    import rospy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    joints, relay, errors = [], [], []
    lock = threading.Lock()

    def joint_cb(msg):
        try:
            values = ordered_joint_positions(
                msg,
                system.joint_safety.names,
                label="registration",
                allow_unnamed=False,
            )
            if np.any(np.asarray(values) < system.joint_safety.lower_limits) or np.any(
                np.asarray(values) > system.joint_safety.upper_limits
            ):
                raise ValueError("Joint feedback outside System limits")
            with lock:
                joints.append((msg.header.stamp.to_nsec(), time.monotonic(), values))
        except Exception as exc:
            with lock:
                errors.append(str(exc))

    def relay_cb(msg):
        try:
            status = json.loads(msg.data)
            if status["state"] != "LOCKED" or status["enabled_requested"]:
                raise RuntimeError("Stationary registration requires the relay LOCKED")
            with lock:
                relay.append((time.monotonic(), status))
        except Exception as exc:
            with lock:
                errors.append(str(exc))

    rospy.init_node(
        "graspgenx_registration_capture", anonymous=True, disable_signals=True
    )
    subscribers = [
        rospy.Subscriber(
            system.topics.joint_states, JointState, joint_cb, queue_size=100
        ),
        rospy.Subscriber(system.topics.relay_status, String, relay_cb, queue_size=10),
    ]
    cameras = CameraBridgeReaders(system.cameras)
    sample = None
    try:
        cameras.start(timeout_s=system.startup.topic_timeout_s)
        begin = time.monotonic()
        while time.monotonic() - begin < args.duration_s:
            if rospy.is_shutdown():
                raise RuntimeError("ROS shutdown during acquisition")
            if cameras.exception() is not None:
                raise RuntimeError("Camera bridge failed") from cameras.exception()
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
        with lock:
            captured_joints, captured_relay, captured_errors = (
                list(joints),
                list(relay),
                list(errors),
            )
        if captured_errors:
            raise RuntimeError(str(captured_errors))
        if sample is None or len(captured_joints) < 2 or not captured_relay:
            raise RuntimeError("Missing fresh RGB-D, joint or relay observations")
        now = time.monotonic()
        if (
            now - captured_joints[-1][1] > system.joint_safety.max_feedback_age_s
            or now - captured_relay[-1][0] > system.relay.max_status_age_s
        ):
            raise RuntimeError("Robot feedback became stale")
        q = np.asarray([item[2] for item in captured_joints])
        ranges = np.ptp(q, axis=0)
        if ranges.max() > args.max_joint_range_rad:
            raise RuntimeError(
                f"Arm was not stationary: joint ranges {ranges.tolist()}"
            )
        closest = min(
            captured_joints, key=lambda item: abs(item[0] - sample.source_stamp_ns)
        )
        skew_s = abs(closest[0] - sample.source_stamp_ns) / 1e9
        if skew_s > args.max_time_skew_s:
            raise RuntimeError(f"Camera/joint source clocks do not match: {skew_s:g} s")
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
                "source_skew_s": skew_s,
                "joint_names": list(system.joint_safety.names),
                "joint_positions": list(closest[2]),
                "joint_ranges_rad": ranges.tolist(),
                "relay": captured_relay[-1][1],
                "system_sha256": sha256(system.path),
                "urdf_sha256": sha256(system.eef_ik.urdf),
                "capture_arguments": {
                    key: str(val) if isinstance(val, Path) else val
                    for key, val in vars(args).items()
                },
                "robot_commands_published": False,
                "point_count": len(points),
                "depth_units": "ROS aligned 16UC1 millimeters",
                "coordinate_frame": info["frame_id"],
            },
        )
        print(
            f"Saved {len(points)} points; joint/image skew {skew_s:.6f} s; relay LOCKED: {args.output}"
        )
    finally:
        cameras.close()
        for sub in subscribers:
            sub.unregister()
        rospy.signal_shutdown("read-only capture finished")


if __name__ == "__main__":
    main()
