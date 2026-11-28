"""Typed teleoperation configuration schema."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from embodied_ops import CollectionResetPolicy, LeadingStillnessConfig

from galaxea_a1_runtime.configuration.system import SystemConfig


DEFAULT_LEADER_JOINT_KEYS = tuple(f"joint{index}.pos" for index in range(6))
DEFAULT_GRIPPER_INPUT_KEY = "gripper.pos"
LEADER_DEGREE_PERIOD = 360.0


@dataclass(frozen=True)
class JointMappingConfig:
    scale: tuple[float, ...]
    sign: tuple[float, ...]
    bias_rad: tuple[float, ...]
    lower_limits: tuple[float, ...]
    upper_limits: tuple[float, ...]

    def validate(self, dof: int) -> None:
        for name, values in (
            ("scale", self.scale),
            ("sign", self.sign),
            ("bias_rad", self.bias_rad),
            ("lower_limits", self.lower_limits),
            ("upper_limits", self.upper_limits),
        ):
            if len(values) != dof:
                raise ValueError(f"{name} expects {dof} values, got {len(values)}")
        for lo, hi in zip(self.lower_limits, self.upper_limits, strict=True):
            if lo > hi:
                raise ValueError(f"invalid joint limit: lower={lo} upper={hi}")


@dataclass(frozen=True)
class TeleopRuntimeConfig:
    bridge_startup_timeout_s: float
    bridge_stop_timeout_s: float

    @property
    def prefix(self) -> str:
        return "a1-teleop"

    @property
    def run_dir(self) -> str:
        return "/tmp/a1-teleop"


@dataclass(frozen=True)
class TeleopResetConfig:
    config: Path


@dataclass(frozen=True)
class TeleopLeaderConfig:
    port: str
    id: str
    motor_write_retries: int


@dataclass(frozen=True)
class TeleopBridgeConfig:
    hz: float
    mapping: JointMappingConfig
    max_joint_action_step_rad: float


@dataclass(frozen=True)
class TeleopGripperConfig:
    source_min: float
    source_max: float
    invert: bool
    saturate_out_of_range: bool


@dataclass(frozen=True)
class RawRetentionConfig:
    """Global size cap for raw collection bags under data/recordings."""

    max_bytes: int


@dataclass(frozen=True)
class TeleopCollectionConfig:
    dataset_root: Path
    repo_id_prefix: str
    fps: float
    max_duration_s: float
    reset_policy: CollectionResetPolicy
    leading_stillness: LeadingStillnessConfig
    raw_retention: RawRetentionConfig | None
    ready_timeout_s: float


@dataclass(frozen=True)
class TeleopConfig:
    path: Path
    system: SystemConfig
    runtime: TeleopRuntimeConfig
    reset: TeleopResetConfig
    leader: TeleopLeaderConfig
    bridge: TeleopBridgeConfig
    gripper: TeleopGripperConfig
    collection: TeleopCollectionConfig
