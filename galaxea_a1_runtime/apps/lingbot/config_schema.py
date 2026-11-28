"""Typed LingBot deployment configuration schema."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from galaxea_a1_runtime.configuration.system import SystemConfig
from galaxea_a1_runtime.apps.lingbot.ik_subgoal import IkSubgoalConfig
from embodied_ops import TaskCatalog
from galaxea_a1_runtime.models.backend import CodeBackendConfig
from galaxea_a1_runtime.models.config import ModelArtifactConfig
from galaxea_a1_runtime.policies.binary_gripper import BinaryGripperConfig


PoseMode = Literal["absolute", "episode-relative"]
AttentionMode = Literal["torch", "flashattn"]
TextEncoderDevice = Literal["cpu", "cuda"]


@dataclass(frozen=True)
class LingBotServerConfig:
    host: str
    port: int
    connect_timeout_s: float
    close_timeout_s: float


@dataclass(frozen=True)
class LingBotPolicyServerConfig:
    backend: CodeBackendConfig
    model: ModelArtifactConfig
    vendor_config: str
    save_root: Path
    master_port: int
    startup_timeout_s: float
    shutdown_timeout_s: float
    expected_weight_sha256: str
    expected_transformer_config_sha256: str
    model_action_dim: int
    action_channel_ids: tuple[int, ...]
    text_encoder_device: TextEncoderDevice
    enable_offload: bool
    attention_mode: AttentionMode
    seed: int
    height: int
    width: int
    frame_chunk_size: int
    action_per_frame: int
    attention_window: int
    guidance_scale: float
    action_guidance_scale: float
    video_inference_steps: int
    action_inference_steps: int
    snr_shift: float
    action_snr_shift: float
    q01_source: tuple[float, ...]
    q99_source: tuple[float, ...]
    gripper_latent_reject_limit: float
    deployment_ready: bool
    base_model: ModelArtifactConfig | None = None
    model_subdirectory: str = ""

    @property
    def world_size(self) -> int:
        return 1

    @property
    def transformer_root(self) -> Path:
        return self.model.artifact_root / self.model_subdirectory

    @property
    def foundation_root(self) -> Path:
        return (self.base_model or self.model).artifact_root


@dataclass(frozen=True)
class LingBotFixedWaitConfig:
    min_wait_s: float
    timeout_s: float


@dataclass(frozen=True)
class LingBotSettleConfig:
    min_wait_s: float
    stable_window_s: float
    timeout_s: float
    joint_range_rad: float
    gripper_range: float


@dataclass(frozen=True)
class LingBotExecutionConfig:
    execute: bool
    max_model_calls: int
    ik_replan_max_attempts: int
    ik_solve_max_attempts: int
    ik_subgoal: IkSubgoalConfig | None
    settle: LingBotSettleConfig | LingBotFixedWaitConfig | None
    gripper_binary: BinaryGripperConfig | None
    execute_frames: int
    kv_observations_per_frame: int
    exec_rate: float
    print_actions: bool
    review_deadband_m: float


@dataclass(frozen=True)
class LingBotObservationConfig:
    front_key: str
    wrist_key: str
    wait_timeout_s: float


@dataclass(frozen=True)
class LingBotActionModeConfig:
    pose_mode: PoseMode


@dataclass(frozen=True)
class LingBotRecordingConfig:
    camera_videos_enabled: bool
    output_root: Path


@dataclass(frozen=True)
class LingBotConfig:
    path: Path
    system: SystemConfig
    server: LingBotServerConfig
    task_catalog: TaskCatalog
    policy_server: LingBotPolicyServerConfig
    execution: LingBotExecutionConfig
    observations: LingBotObservationConfig
    action: LingBotActionModeConfig
    recording: LingBotRecordingConfig
