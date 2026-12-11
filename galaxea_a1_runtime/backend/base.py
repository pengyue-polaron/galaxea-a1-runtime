"""ROS-free execution backend contracts for Galaxea A1 over embodied-ops v0.11."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from embodied_ops.runtime import ArmSpec, RobotSnapshot, StateReader
from embodied_ops.skills import CancellationToken

from galaxea_a1_runtime.configuration.system import SystemConfig

A1_ARM_ID = "arm"
DEFAULT_READY_POSE_RAD: tuple[float, ...] = (0.0, 1.50, -1.25, -1.20, 0.50, 0.0)
DEFAULT_PARK_POSE_RAD: tuple[float, ...] = (
    0.013,
    0.001,
    -0.074,
    -1.569,
    0.337,
    -0.049,
)


def a1_arm_spec(system: SystemConfig) -> ArmSpec:
    """Build canonical ``embodied_ops.runtime.ArmSpec`` for the 6-DoF Galaxea A1 arm."""
    return ArmSpec(
        arm_id=A1_ARM_ID,
        joint_names=tuple(system.joint_safety.names),
        lower_limits_rad=tuple(float(v) for v in system.joint_safety.lower_limits),
        upper_limits_rad=tuple(float(v) for v in system.joint_safety.upper_limits),
        has_gripper=True,
        gripper_binary=False,
    )


def xyzw_to_wxyz(quat_xyzw: Sequence[float]) -> tuple[float, float, float, float]:
    if len(quat_xyzw) != 4:
        raise ValueError("quaternion must have 4 elements")
    x, y, z, w = (float(v) for v in quat_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("quaternion must be finite and non-zero")
    return (w / norm, x / norm, y / norm, z / norm)


def wxyz_to_xyzw(quat_wxyz: Sequence[float]) -> tuple[float, float, float, float]:
    if len(quat_wxyz) != 4:
        raise ValueError("quaternion must have 4 elements")
    w, x, y, z = (float(v) for v in quat_wxyz)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("quaternion must be finite and non-zero")
    return (x / norm, y / norm, z / norm, w / norm)


def validate_joint_limits(q_rad: Sequence[float], spec: ArmSpec) -> tuple[float, ...]:
    """Reject non-finite, wrong-length, or out-of-range joint targets without silent clamping."""
    if len(q_rad) != spec.dof:
        raise ValueError(f"expected {spec.dof} joints, got {len(q_rad)}")
    values = tuple(float(v) for v in q_rad)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("joint target contains non-finite values")
    assert spec.lower_limits_rad is not None and spec.upper_limits_rad is not None
    for idx, (val, lo, hi) in enumerate(
        zip(values, spec.lower_limits_rad, spec.upper_limits_rad, strict=True)
    ):
        if val < lo - 1e-6 or val > hi + 1e-6:
            raise ValueError(
                f"joint {spec.joint_names[idx]} target {val:.4f} rad outside [{lo:.4f}, {hi:.4f}]"
            )
    return values


@dataclass(frozen=True, slots=True)
class A1ExecutionResult:
    """Result of executing one guarded joint or gripper command sequence on A1."""

    ok: bool
    reason: str
    executed_steps: int
    total_steps: int
    duration_s: float
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "executed_steps": self.executed_steps,
            "total_steps": self.total_steps,
            "duration_s": round(float(self.duration_s), 4),
            "detail": self.detail,
        }


class A1Backend(StateReader, Protocol):
    """Swappable ROS-free execution backend protocol for Galaxea A1 (DryRun / Real)."""

    name: str
    system: SystemConfig

    def arm_specs(self) -> tuple[ArmSpec, ...]: ...

    def snapshot(self) -> RobotSnapshot: ...

    def move_joints(
        self,
        target_q_rad: Sequence[float],
        *,
        gripper_open_fraction: float | None = None,
        speed_scale: float = 0.8,
        token: CancellationToken | None = None,
    ) -> A1ExecutionResult: ...

    def set_gripper(
        self,
        open_fraction: float,
        *,
        token: CancellationToken | None = None,
    ) -> A1ExecutionResult: ...

    def close(self) -> None: ...
