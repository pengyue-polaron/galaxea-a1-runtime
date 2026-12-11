#!/usr/bin/env python3
# ruff: noqa: E402
"""Interactive EEF-to-IK nudge tool for staged hardware acceptance tests."""

from __future__ import annotations

import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from galaxea_a1_runtime.configuration.system import SYSTEM_CONFIG
from galaxea_a1_runtime.console import ArgumentParser, info, step, warning
from galaxea_a1_runtime.hardware.eef_bridge import check_ik_feedback
from galaxea_a1_runtime.hardware.eef_ik import build_eef_ik_solver
from galaxea_a1_runtime.kinematics import A1MotionClient


def run_nudges(arm: A1MotionClient, *, execute: bool) -> None:
    system = arm.system
    solver = build_eef_ik_solver(system)
    info(f"Current EEF xyz={np.round(arm.current_pose()[0], 4).tolist()}")
    if execute:
        arm.arm()

    for label, delta in sequence(NUDGE_STEP_M):
        command = (
            input(f"[eef-nudge] Enter=nudge {label}, s=skip, q=quit: ").strip().lower()
        )
        if command in {"q", "quit", "exit"}:
            break
        if command in {"s", "skip"}:
            continue
        joints = arm.current_joints()
        if joints is None:
            raise RuntimeError("No fresh named joint feedback for the IK nudge")
        xyz, quat = solver.forward(joints)
        target = xyz + delta
        if np.any(target < system.eef.xyz_min) or np.any(target > system.eef.xyz_max):
            warning(
                f"Skipped {label}: {np.round(target, 4).tolist()} is outside the EEF workspace."
            )
            continue
        solution = solver.solve(joints, target, quat)
        solution = check_ik_feedback(solver, solution, arm.current_joints())
        step(
            f"Solved IK {label} target_xyz={np.round(target, 4).tolist()} "
            f"delta_cm={np.round(delta * 100.0, 2).tolist()}"
        )
        if execute:
            arm.stream_joints(solution.joint_positions)
            time.sleep(NUDGE_SETTLE_S)
            actual, _ = arm.current_pose()
            info(
                f"Observed xyz={np.round(actual, 4).tolist()} "
                f"observed_delta_cm={np.round((actual - xyz) * 100.0, 2).tolist()}"
            )


def sequence(step_m: float) -> tuple[tuple[str, np.ndarray], ...]:
    step = float(step_m)
    return (
        ("x+", np.array([step, 0.0, 0.0], dtype=np.float64)),
        ("x-", np.array([-step, 0.0, 0.0], dtype=np.float64)),
        ("y+", np.array([0.0, step, 0.0], dtype=np.float64)),
        ("y-", np.array([0.0, -step, 0.0], dtype=np.float64)),
        ("z+", np.array([0.0, 0.0, step], dtype=np.float64)),
        ("z-", np.array([0.0, 0.0, -step], dtype=np.float64)),
    )


def parse_args() -> Namespace:
    parser = ArgumentParser(
        description="Step-gated EEF IK nudge through the staged joint runtime."
    )
    parser.add_argument(
        "--execute", action="store_true", help="Enable relay and publish commands."
    )
    parser.add_argument("--config", type=Path, default=ROOT_DIR / SYSTEM_CONFIG)
    return parser.parse_args()


# Fixed acceptance-tool motion, independent of production System configuration.
NUDGE_STEP_M = 0.03
NUDGE_SETTLE_S = 1.0


def main() -> int:
    args = parse_args()
    arm = A1MotionClient(repo_root=ROOT_DIR, config_path=args.config).connect()
    try:
        run_nudges(arm, execute=args.execute)
    finally:
        arm.disarm()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
