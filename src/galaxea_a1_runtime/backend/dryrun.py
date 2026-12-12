"""Pure-Python kinematic DryRun backend for Galaxea A1."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Sequence

from embodied_ops.runtime import ArmSample, ArmSpec, RobotSnapshot
from embodied_ops.skills import CancellationToken

from galaxea_a1_runtime.configuration.system import SystemConfig
from galaxea_a1_runtime.hardware.fast_ik import FastLmIkSolver, build_fast_ik_solver

from .base import (
    A1_ARM_ID,
    DEFAULT_READY_POSE_RAD,
    A1ExecutionResult,
    a1_arm_spec,
    validate_joint_limits,
    xyzw_to_wxyz,
)


class DryRunA1Backend:
    """Deterministic hardware-free backend using A1's tracked URDF and limits."""

    name = "dryrun"
    gripper_duration_s = 0.2

    def __init__(
        self,
        system: SystemConfig,
        *,
        initial_q_rad: Sequence[float] = DEFAULT_READY_POSE_RAD,
        initial_gripper_open_fraction: float = 1.0,
        ik_solver: FastLmIkSolver | None = None,
    ) -> None:
        self.system = system
        self._spec = a1_arm_spec(system)
        self._ik = ik_solver if ik_solver is not None else build_fast_ik_solver(system)
        self._lock = threading.Lock()
        self._q = validate_joint_limits(initial_q_rad, self._spec)
        if not math.isfinite(initial_gripper_open_fraction) or not (
            0.0 <= initial_gripper_open_fraction <= 1.0
        ):
            raise ValueError("initial_gripper_open_fraction must be within [0, 1]")
        self._gripper = float(initial_gripper_open_fraction)
        self._seq = 1
        self._mono_s = time.monotonic()

    @property
    def ik_solver(self) -> FastLmIkSolver:
        return self._ik

    def arm_specs(self) -> tuple[ArmSpec, ...]:
        return (self._spec,)

    def snapshot(self) -> RobotSnapshot:
        with self._lock:
            q = self._q
            grip = self._gripper
            seq = self._seq
            mono_s = self._mono_s
        xyz, quat_xyzw = self._ik.forward(q)
        return RobotSnapshot(
            robot_id="galaxea_a1",
            mode=self.name,
            arms={
                A1_ARM_ID: ArmSample(
                    arm_id=A1_ARM_ID,
                    q_rad=q,
                    gripper_open_fraction=grip,
                    seq=seq,
                    monotonic_s=mono_s,
                    tcp_position_m=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
                    tcp_quat_wxyz=xyzw_to_wxyz(quat_xyzw),
                )
            },
            live=True,
        )

    @staticmethod
    def move_duration(start, goal, speed_scale=0.8):
        max_delta = max(abs(g - s) for g, s in zip(goal, start, strict=True))
        return max_delta / max(0.3 * speed_scale, 1e-3)

    def move_joints(
        self,
        target_q_rad: Sequence[float],
        *,
        gripper_open_fraction: float | None = None,
        speed_scale: float = 0.8,
        token: CancellationToken | None = None,
    ) -> A1ExecutionResult:
        if not math.isfinite(speed_scale) or not (0.05 <= speed_scale <= 1.0):
            raise ValueError("speed_scale must be within [0.05, 1.0]")
        goal = validate_joint_limits(target_q_rad, self._spec)
        if gripper_open_fraction is not None:
            if not math.isfinite(gripper_open_fraction) or not (
                0.0 <= gripper_open_fraction <= 1.0
            ):
                raise ValueError("gripper_open_fraction must be within [0, 1]")
        if token is not None and token.is_cancelled:
            return A1ExecutionResult(
                False, "ABORTED", 0, 1, 0.0, token.reason or "cancelled"
            )

        with self._lock:
            start = self._q
            max_delta = max(abs(g - s) for g, s in zip(goal, start, strict=True))
            steps = max(1, int(math.ceil(max_delta / 0.05)))
            duration = self.move_duration(start, goal, speed_scale)
            self._q = goal
            if gripper_open_fraction is not None:
                self._gripper = float(gripper_open_fraction)
            self._seq += 1
            self._mono_s = time.monotonic()

        return A1ExecutionResult(
            ok=True,
            reason="OK",
            executed_steps=steps,
            total_steps=steps,
            duration_s=duration,
            detail="dry-run complete",
        )

    def set_gripper(
        self,
        open_fraction: float,
        *,
        token: CancellationToken | None = None,
    ) -> A1ExecutionResult:
        if not math.isfinite(open_fraction) or not (0.0 <= open_fraction <= 1.0):
            raise ValueError("open_fraction must be within [0, 1]")
        if token is not None and token.is_cancelled:
            return A1ExecutionResult(
                False, "ABORTED", 0, 1, 0.0, token.reason or "cancelled"
            )
        with self._lock:
            self._gripper = float(open_fraction)
            self._seq += 1
            self._mono_s = time.monotonic()
        return A1ExecutionResult(
            True, "OK", 1, 1, self.gripper_duration_s, f"gripper -> {open_fraction:.3f}"
        )

    def close(self) -> None:
        """The in-process IK solver holds no external resources."""
