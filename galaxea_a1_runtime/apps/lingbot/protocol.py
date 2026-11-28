"""Pure LingBot server/bridge deployment contract handshake."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
from embodied_ops import add_contract_digest, validate_exact_metadata

from galaxea_a1_runtime.apps.lingbot.config_schema import (
    LingBotConfig,
    LingBotFixedWaitConfig,
)
from galaxea_a1_runtime.configuration.cameras import required_front_roi


PROTOCOL_VERSION = "galaxea_a1_lingbot_eef_v8"


def project_gripper_quantile_latent(
    values: object,
    *,
    reject_limit: float,
) -> np.ndarray:
    """Project finite gripper latents to the quantile interval or reject them."""

    latent = np.asarray(values, dtype=np.float64)
    if latent.size == 0 or not np.isfinite(latent).all():
        raise ValueError("LingBot gripper latent must be non-empty and finite")
    maximum = float(np.max(np.abs(latent)))
    if maximum > reject_limit:
        raise ValueError(
            "LingBot gripper latent exceeds the tracked training envelope: "
            f"max_abs={maximum:.17g}, limit={reject_limit:.17g}"
        )
    return np.clip(latent, -1.0, 1.0)


def server_metadata(config: LingBotConfig) -> dict[str, Any]:
    policy = config.policy_server
    front_roi = required_front_roi(config.system.cameras)
    wrist = config.system.cameras.wrist
    contract: dict[str, Any] = {
        "protocol": PROTOCOL_VERSION,
        "backend": policy.backend.backend_id,
        "code_repository": policy.backend.source.repository,
        "code_revision": policy.backend.source.revision,
        "environment": {
            "manager": policy.backend.environment.manager,
            "python_version": policy.backend.environment.python_version,
            "lock_sha256": policy.backend.environment.lock_sha256,
        },
        "model_repo_id": policy.model.source.repo_id,
        "model_revision": policy.model.source.revision,
        "model_artifact": {
            "manifest_sha256": policy.model.manifest.sha256,
            "transformer_weight_sha256": policy.expected_weight_sha256,
            "transformer_config_sha256": policy.expected_transformer_config_sha256,
        },
        "vendor_config": policy.vendor_config,
        "task_catalog": config.task_catalog.protocol_contract(),
        "camera_keys": [
            config.observations.front_key,
            config.observations.wrist_key,
        ],
        "camera_shapes": [
            [front_roi.height, front_roi.width, 3],
            [wrist.height, wrist.width, 3],
        ],
        "policy_image_shape": [policy.height, policy.width, 3],
        "action_shape": [8, policy.frame_chunk_size, policy.action_per_frame],
        "model_action_dim": policy.model_action_dim,
        "action_channel_ids": list(policy.action_channel_ids),
        "pose_mode": config.action.pose_mode,
        "gripper_range": [0.0, 1.0],
        "observation_wait_timeout_s": config.observations.wait_timeout_s,
        "chunk_end_wait": (
            {"enabled": False}
            if config.execution.settle is None
            else {
                "enabled": True,
                "mode": "fixed"
                if isinstance(config.execution.settle, LingBotFixedWaitConfig)
                else "measured",
                **asdict(config.execution.settle),
            }
        ),
        "gripper_execution": (
            {"enabled": False}
            if config.execution.gripper_binary is None
            else {
                "enabled": True,
                "threshold": config.execution.gripper_binary.threshold,
                "above_threshold": "open",
                "otherwise": "closed",
                "cache_action_source": "executed-binary-target",
            }
        ),
        "normalization": {
            "method": "quantiles",
            "q01_source": list(policy.q01_source),
            "q99_source": list(policy.q99_source),
            "gripper_latent_projection": {
                "quantile_interval": [-1.0, 1.0],
                "reject_limit": policy.gripper_latent_reject_limit,
            },
        },
        "attention_mode": policy.attention_mode,
        "attention_capture": {
            "request_key": "capture_attention",
            "layers": "all",
            "map_kind": "wam_multistage_cache_aware_attention_rollout",
        },
        "enable_offload": policy.enable_offload,
        "text_encoder_device": policy.text_encoder_device,
        "parallelism": {
            "world_size": policy.world_size,
            "fsdp": False,
        },
        "temporal_cache": {
            "observations_per_action_frame": (
                config.execution.kv_observations_per_frame
            ),
            "actions_per_observation": (
                policy.action_per_frame // config.execution.kv_observations_per_frame
            ),
        },
        "inference": {
            "seed": policy.seed,
            "attention_window": policy.attention_window,
            "guidance_scale": policy.guidance_scale,
            "action_guidance_scale": policy.action_guidance_scale,
            "video_inference_steps": policy.video_inference_steps,
            "action_inference_steps": policy.action_inference_steps,
            "snr_shift": policy.snr_shift,
            "action_snr_shift": policy.action_snr_shift,
        },
    }
    if policy.backend.adapter == "diffusion2one":
        assert policy.base_model is not None
        contract["protocol"] = "galaxea_a1_diffusion2one_eef_v4"
        contract["model_subdirectory"] = policy.model_subdirectory
        contract["foundation"] = {
            "repo_id": policy.base_model.source.repo_id,
            "revision": policy.base_model.source.revision,
            "manifest_sha256": policy.base_model.manifest.sha256,
        }
        contract["architecture"] = (
            "mot-euler-video-action-teacher"
            if policy.backend.backend_id == "diffusion2one_teacher"
            else "mot-euler-video-action-student"
        )
        contract["attention_capture"] = {"supported": False}
    return add_contract_digest(contract)


def validate_server_metadata(
    actual: object,
    expected: dict[str, Any],
) -> None:
    validate_exact_metadata(actual, expected, label="LingBot")
