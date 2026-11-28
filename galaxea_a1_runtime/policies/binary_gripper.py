"""Pure optional thresholding of normalized policy gripper commands."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BinaryGripperConfig:
    threshold: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold) or not 0.0 < self.threshold < 1.0:
            raise ValueError("execution.gripper_binary.threshold must be within (0, 1)")


def apply_binary_gripper(value: float, config: BinaryGripperConfig | None) -> float:
    """Above threshold opens; equality and lower values close. None is continuous."""
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Policy gripper must be finite and within [0, 1]")
    return value if config is None else float(value > config.threshold)
