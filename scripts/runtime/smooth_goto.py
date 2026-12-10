#!/usr/bin/env python3
# ruff: noqa: E402
"""Smoothly move the Galaxea A1 arm to a coordinate, blended waypoints, or joints.

Supports dry-run trajectory previews (relay stays LOCKED), live one-shot moves
(--execute), and an interactive live pilot REPL (--interactive --execute),
delegating all ROS/relay safety plumbing to A1MotionClient.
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
from galaxea_a1_runtime.kinematics import (
    DEFAULT_G2_TCP_Z_M,
    SPEED_PROFILES,
    A1MotionClient,
    CartesianMotionPlanner,
    SCurveJointTrajectory,
    flange_to_tcp_xyz,
    quaternion_from_rotation,
    rotation_from_rpy,
    tcp_to_flange_xyz,
)

Q_HOVER = np.array([0.0, 1.55, -1.30, -1.55, 0.55, 0.0], dtype=np.float64)


def _parse_waypoints(raw: str) -> list[np.ndarray]:
    pts: list[np.ndarray] = []
    for chunk in raw.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        vals = [float(v.strip()) for v in chunk.split(",")]
        if len(vals) != 3:
            raise ValueError(f"Waypoint must be x,y,z (got {chunk!r})")
        pts.append(np.asarray(vals, dtype=np.float64))
    if not pts:
        raise ValueError("No valid waypoints parsed")
    return pts


def _run_pilot_repl(arm: A1MotionClient, *, q_home: np.ndarray, use_tcp: bool) -> None:
    """Interactive live coordinate/waypoint/gripper pilot loop (relay ACTIVE)."""
    info(
        "Pilot ready! Commands:\n"
        "  x y z                 -> smooth straight-line move (m)\n"
        "  d dx dy dz            -> relative straight-line jog (m)\n"
        "  w x1,y1,z1;x2,y2,z2   -> continuous G2 corner-blended flight\n"
        "  g <0..1>              -> G2 gripper (0=close, 1=open)\n"
        "  p gentle|normal|fast|turbo -> switch speed profile live\n"
        "  tcp on|off            -> toggle fingertip TCP offset\n"
        "  hover | home | pose | q"
    )
    while True:
        try:
            raw = input(f"a1[{arm.profile}|{'tcp' if use_tcp else 'flange'}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            continue
        low = raw.lower()
        if low in ("q", "quit", "exit"):
            break
        try:
            if low == "pose":
                p, q = arm.current_pose(tcp=use_tcp)
                j = arm.current_joints()
                info(
                    f"{'TCP' if use_tcp else 'EE'}: xyz={np.round(p, 4).tolist()} "
                    f"quat={np.round(q, 4).tolist()} joints={np.round(j, 4).tolist() if j is not None else None}"
                )
            elif low == "home":
                arm.goto_joints(q_home, wait=False)
                info("-> Smoothly returning to home...")
            elif low == "hover":
                arm.goto_joints(Q_HOVER, wait=False)
                info("-> Smoothly moving to mid-air hover...")
            elif low.startswith("p "):
                prof = low.split(None, 1)[1].strip()
                arm.set_profile(prof)
                info(f"Profile -> {prof}")
            elif low.startswith("tcp "):
                flag = low.split(None, 1)[1].strip()
                use_tcp = flag in ("on", "1", "true")
                info(f"Coordinate frame -> {'TCP' if use_tcp else 'flange'}")
            elif low.startswith("g "):
                val = float(low.split(None, 1)[1].strip())
                arm.set_gripper(val)
                info(f"-> Gripper {val:.2f}")
            elif low.startswith("d "):
                delta = np.array([float(v) for v in raw.split()[1:4]], dtype=np.float64)
                p_cur, _ = arm.current_pose(tcp=use_tcp)
                target = p_cur + delta
                arm.goto_xyz(
                    float(target[0]),
                    float(target[1]),
                    float(target[2]),
                    tcp=use_tcp,
                    wait=False,
                )
                info(f"-> SE(3) jog to {np.round(target, 4).tolist()}")
            elif low.startswith("w "):
                pts = _parse_waypoints(raw[2:])
                arm.goto_waypoints(pts, tcp=use_tcp, wait=False)
                info(f"-> G2 blended {len(pts)} waypoints")
            else:
                xyz = [float(v) for v in raw.split()]
                if len(xyz) != 3:
                    info("Expected 3 floats: x y z")
                    continue
                arm.goto_xyz(xyz[0], xyz[1], xyz[2], tcp=use_tcp, wait=False)
                info(f"-> SE(3) move to {xyz}")
        except Exception as exc:
            info(f"Command rejected: {exc}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT_DIR / SYSTEM_CONFIG)
    parser.add_argument("--xyz", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--dxyz", type=float, nargs=3, metavar=("DX", "DY", "DZ"))
    parser.add_argument(
        "--waypoints",
        type=str,
        default=None,
        help="Semicolon-separated x,y,z list for continuous G2 corner-blended flight",
    )
    parser.add_argument(
        "--blend", type=float, default=0.035, help="Corner blend radius (m)"
    )
    parser.add_argument("--quat", type=float, nargs=4, metavar=("QX", "QY", "QZ", "QW"))
    parser.add_argument("--rpy", type=float, nargs=3, metavar=("R", "P", "Y"))
    parser.add_argument(
        "--joints", type=float, nargs=6, metavar=("J1", "J2", "J3", "J4", "J5", "J6")
    )
    parser.add_argument(
        "--tcp",
        action="store_true",
        help="Interpret coordinates as G2 gripper fingertip TCP rather than arm_seg6 flange",
    )
    parser.add_argument("--tcp-z", type=float, default=DEFAULT_G2_TCP_Z_M)
    parser.add_argument(
        "--profile",
        default="normal",
        choices=tuple(SPEED_PROFILES.keys()),
        help="Speed profile (gentle / normal / fast / turbo)",
    )
    parser.add_argument("--speed-scale", type=float, default=1.0)
    parser.add_argument("--min-link-z", type=float, default=0.06)
    parser.add_argument("--hold-s", type=float, default=0.35)
    parser.add_argument(
        "--execute", action="store_true", help="Arm relay and move live hardware"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Stay armed for instant live coordinate/waypoint/gripper pilot REPL",
    )
    args = parser.parse_args()

    mode_count = sum(
        x is not None for x in (args.xyz, args.dxyz, args.waypoints, args.joints)
    )
    if not args.interactive and mode_count != 1:
        parser.error(
            "Specify exactly one of --xyz, --dxyz, --waypoints, or --joints (or --interactive)"
        )
    if args.interactive and mode_count > 0:
        parser.error("--interactive cannot be combined with one-shot target flags")
    if args.quat is not None and args.rpy is not None:
        parser.error("Specify at most one of --quat or --rpy")

    client = A1MotionClient(
        repo_root=ROOT_DIR,
        config_path=args.config,
        profile=args.profile,
        tcp_z_m=args.tcp_z,
        node_name="a1_smooth_goto",
    ).connect()

    q_start = client.current_joints()
    assert q_start is not None
    p_flange, quat_start = client.current_pose(tcp=False)
    p_disp = (
        flange_to_tcp_xyz(p_flange, quat_start, args.tcp_z) if args.tcp else p_flange
    )
    info(f"Current joints: {np.round(q_start, 4).tolist()}")
    info(
        f"Current {'TCP' if args.tcp else 'EE'} pose: "
        f"xyz={np.round(p_disp, 4).tolist()} quat={np.round(quat_start, 4).tolist()}"
    )

    if args.interactive:
        if not args.execute:
            info(
                "Pass --execute with --interactive to arm the robot for live pilot control."
            )
            return
        client.arm()
        try:
            _run_pilot_repl(client, q_home=q_start, use_tcp=args.tcp)
        finally:
            client.disarm()
            info("Relay locked.")
        return

    # Plan & validate preview locally before ever arming hardware
    target_quat = None
    if args.quat is not None:
        q_in = np.asarray(args.quat, dtype=np.float64)
        target_quat = q_in / np.linalg.norm(q_in)
    elif args.rpy is not None:
        target_quat = quaternion_from_rotation(rotation_from_rpy(args.rpy))
    ref_quat = quat_start if target_quat is None else target_quat

    planner = CartesianMotionPlanner(client.model, min_link_z_m=args.min_link_z)
    limits = SPEED_PROFILES[args.profile].scaled(args.speed_scale)

    if args.joints is not None:
        q_goal = np.asarray(args.joints, dtype=np.float64)
        traj = SCurveJointTrajectory.build(q_start, q_goal, limits=limits)
        info(
            f"Planned smooth joint move: dur={traj.duration:.2f}s target={np.round(q_goal, 4).tolist()}"
        )
    elif args.waypoints is not None:
        pts_in = _parse_waypoints(args.waypoints)
        pts_flange = [
            tcp_to_flange_xyz(pt, ref_quat, args.tcp_z) if args.tcp else pt
            for pt in pts_in
        ]
        try:
            traj, stats = planner.plan_cartesian_waypoints(
                q_start,
                [(pt, target_quat) for pt in pts_flange],
                limits=limits,
                blend_radius_m=args.blend,
            )
            info(
                f"Planned G2 blended SE(3) ({len(pts_in)} wps, profile={args.profile}): "
                f"dist={stats['pos_dist_m'] * 1000:.1f}mm dur={traj.duration:.2f}s "
                f"max_ik_err={stats['max_pos_err_mm']:.2f}mm min_z={stats['min_link_z_m']:.3f}m"
            )
        except ValueError as exc:
            info(
                f"SE(3) straight-line preview unavailable ({exc}); "
                "500 Hz controller will evaluate multi-seed IK joint-transit fallback."
            )
    else:
        p_target = (
            np.asarray(args.xyz, dtype=np.float64)
            if args.xyz is not None
            else p_disp + np.asarray(args.dxyz, dtype=np.float64)
        )
        p_goal_flange = (
            tcp_to_flange_xyz(p_target, ref_quat, args.tcp_z) if args.tcp else p_target
        )
        try:
            traj, stats = planner.plan_cartesian_move(
                q_start, p_goal_flange, target_quat, limits=limits
            )
            info(
                f"Planned TOPP SE(3) line (profile={args.profile}): "
                f"dist={stats['pos_dist_m'] * 1000:.1f}mm dur={traj.duration:.2f}s "
                f"max_ik_err={stats['max_pos_err_mm']:.2f}mm min_z={stats['min_link_z_m']:.3f}m"
            )
        except ValueError as exc:
            ik_fb = planner.solve_ik(
                p_goal_flange, ref_quat, seed_q=Q_HOVER, position_priority=True
            )
            info(
                f"SE(3) line blocked from current posture ({exc}); "
                f"multi-seed IK transit preview: pos_err={ik_fb.pos_error_m * 1000:.2f}mm "
                f"(500 Hz controller handles automatic smooth joint-transit fallback)."
            )

    if not args.execute:
        info("Dry run complete (relay remained LOCKED). Re-run with --execute to move.")
        return

    step("Arming relay and executing on 500 Hz smooth controller...")
    client.arm()
    try:
        if args.joints is not None:
            client.goto_joints(args.joints, profile=args.profile, wait=True)
        elif args.waypoints is not None:
            client.goto_waypoints(
                _parse_waypoints(args.waypoints),
                quat=target_quat,
                profile=args.profile,
                tcp=args.tcp,
                wait=True,
            )
        else:
            p_target = (
                np.asarray(args.xyz, dtype=np.float64)
                if args.xyz is not None
                else p_disp + np.asarray(args.dxyz, dtype=np.float64)
            )
            client.goto_xyz(
                float(p_target[0]),
                float(p_target[1]),
                float(p_target[2]),
                quat=target_quat,
                profile=args.profile,
                tcp=args.tcp,
                wait=True,
            )
        time.sleep(max(0.0, args.hold_s))
        p_final, _ = client.current_pose(tcp=args.tcp)
        success(
            f"Reached target ({'TCP' if args.tcp else 'EE'}): xyz={np.round(p_final, 4).tolist()}"
        )
    finally:
        client.disarm()


if __name__ == "__main__":
    main()
