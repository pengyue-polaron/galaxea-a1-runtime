#!/usr/bin/env python3
# ruff: noqa: E402
"""Live mid-air hardware benchmark suite for the 500 Hz C++ smooth controller.

Evaluates straight SE(3) lines and 4-corner G2 blended flights across selected
speed profiles via A1MotionClient, then returns home and locks the relay.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from galaxea_a1_runtime.configuration.system import SYSTEM_CONFIG
from galaxea_a1_runtime.console import ArgumentParser, info, step, success
from galaxea_a1_runtime.kinematics import SPEED_PROFILES, A1MotionClient

Q_HOVER = np.array([0.0, 1.55, -1.30, -1.55, 0.55, 0.0], dtype=np.float64)
BOX_WAYPOINTS = [
    [0.36, 0.08, 0.34],
    [0.36, -0.08, 0.34],
    [0.42, -0.08, 0.28],
    [0.40, 0.00, 0.38],
]


def _summarize_ee(
    ee_log: list[tuple[float, list[float]]], target_xyz: list[float]
) -> tuple[float, float]:
    if len(ee_log) < 3:
        return float("nan"), float("nan")
    ee_t = np.array([x[0] for x in ee_log], dtype=np.float64)
    ee_arr = np.array([x[1] for x in ee_log], dtype=np.float64)
    p_end = np.mean(ee_arr[ee_t >= ee_t[-1] - 0.20], axis=0)
    end_err_mm = float(np.linalg.norm(p_end - np.asarray(target_xyz)) * 1000.0)
    dt = np.maximum(np.diff(ee_t)[:, None], 1e-3)
    peak_vel = float(np.max(np.linalg.norm(np.diff(ee_arr, axis=0) / dt, axis=1)))
    return end_err_mm, peak_vel


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT_DIR / SYSTEM_CONFIG)
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=["gentle", "normal", "fast"],
        choices=tuple(SPEED_PROFILES.keys()),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Required to arm relay and move live hardware",
    )
    args = parser.parse_args()

    if not args.execute:
        info("Dry run: pass --execute after confirming the mid-air workspace is clear.")
        return

    with A1MotionClient(
        repo_root=ROOT_DIR,
        config_path=args.config,
        profile="gentle",
        node_name="a1_smooth_bench",
    ) as arm:
        import rospy
        from geometry_msgs.msg import PoseStamped

        q_home = arm.current_joints()
        assert q_home is not None

        ee_log: list[tuple[float, list[float]]] = []

        def _ee_cb(msg: PoseStamped) -> None:
            p = msg.pose.position
            ee_log.append((time.monotonic(), [p.x, p.y, p.z]))

        sub_ee = rospy.Subscriber(
            arm.system.topics.eef_pose,
            PoseStamped,
            _ee_cb,
            queue_size=50,
            tcp_nodelay=True,
        )
        try:
            step("Moving safely to mid-air hover...")
            arm.goto_joints(Q_HOVER, profile="normal")

            for prof in args.profiles:
                step(f"=== Benchmarking profile={prof} ===")
                arm.set_profile(prof)
                time.sleep(0.1)

                # 1. 16 cm straight SE(3) line
                arm.goto_xyz(0.36, 0.08, 0.34, profile=prof)
                ee_log.clear()
                t0 = time.monotonic()
                arm.goto_xyz(0.36, -0.08, 0.34, profile=prof)
                dur = time.monotonic() - t0
                err_mm, peak_v = _summarize_ee(ee_log, [0.36, -0.08, 0.34])
                ev = (arm.controller_status or {}).get("last_ee_event", "")
                info(
                    f"  [{prof}] 16cm line: dur={dur:.2f}s end_err={err_mm:.2f}mm "
                    f"peak_v={peak_v:.3f}m/s ({ev})"
                )

                # 2. 4-corner G2 blended SE(3) flight (476 mm)
                arm.goto_joints(Q_HOVER, profile=prof)
                ee_log.clear()
                t0 = time.monotonic()
                arm.goto_waypoints(BOX_WAYPOINTS, profile=prof)
                dur = time.monotonic() - t0
                err_mm, peak_v = _summarize_ee(ee_log, BOX_WAYPOINTS[-1])
                ev = (arm.controller_status or {}).get("last_ee_event", "")
                info(
                    f"  [{prof}] 4-corner G2 box: dur={dur:.2f}s end_err={err_mm:.2f}mm "
                    f"peak_v={peak_v:.3f}m/s ({ev})"
                )

            step("Returning cleanly to home...")
            arm.goto_joints(q_home, profile="gentle")
            success("Smooth controller benchmark complete!")
        finally:
            sub_ee.unregister()
            try:
                arm.goto_joints(q_home, profile="gentle", timeout_s=8.0)
            except Exception:
                pass
    info("Relay locked.")


if __name__ == "__main__":
    main()
