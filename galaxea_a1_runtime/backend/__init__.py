"""Swappable ROS-free execution backends (DryRun and UDS-Real) for Galaxea A1."""

from .base import (
    A1_ARM_ID,
    DEFAULT_PARK_POSE_RAD,
    DEFAULT_READY_POSE_RAD,
    A1Backend,
    A1ExecutionResult,
    a1_arm_spec,
    validate_joint_limits,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)
from .dryrun import DryRunA1Backend
from .real import RealA1Backend

__all__ = [
    "A1_ARM_ID",
    "DEFAULT_PARK_POSE_RAD",
    "DEFAULT_READY_POSE_RAD",
    "A1Backend",
    "A1ExecutionResult",
    "DryRunA1Backend",
    "RealA1Backend",
    "a1_arm_spec",
    "validate_joint_limits",
    "wxyz_to_xyzw",
    "xyzw_to_wxyz",
]
