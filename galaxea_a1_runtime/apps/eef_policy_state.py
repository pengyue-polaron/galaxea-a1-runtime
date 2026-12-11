"""Fresh feedback and episode-coordinate state shared by EEF policies."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from galaxea_a1_runtime.console import warning
from galaxea_a1_runtime.hardware.eef_bridge import pose_sample_to_xyz_quat
from galaxea_a1_runtime.policies.eef_actions import (
    EefActionTransformConfig,
    absolute_action_to_relative,
    gripper_norm_from_stroke,
    normalize_condition_action,
    relative_action_to_absolute,
    validate_policy_action,
)
from galaxea_a1_runtime.runtime.telemetry_ipc import (
    TelemetrySnapshot,
    sample_is_fresh,
    vector_values,
)


class EefPolicyState:
    """Own live EEF feedback and the model/world action coordinate transform."""

    def __init__(
        self,
        *,
        snapshot: Callable[[], TelemetrySnapshot | None],
        action_config: EefActionTransformConfig,
        pose_mode: str,
        max_feedback_age_s: float,
    ) -> None:
        self.snapshot = snapshot
        self.action_config = action_config
        self.pose_mode = pose_mode
        self.max_feedback_age_s = max_feedback_age_s
        self.episode_origin: np.ndarray | None = None

    def _pose(
        self, snapshot: TelemetrySnapshot
    ) -> tuple[np.ndarray, np.ndarray] | None:
        sample = snapshot["eef_pose"]
        if not sample_is_fresh(sample, self.max_feedback_age_s):
            return None
        return pose_sample_to_xyz_quat(
            sample, min_quat_norm=self.action_config.min_quat_norm
        )

    def _gripper(self, snapshot: TelemetrySnapshot) -> float | None:
        values = vector_values(
            snapshot["signals"].get("measured_gripper"), 1, self.max_feedback_age_s
        )
        if values is None:
            return None
        try:
            return gripper_norm_from_stroke(values[0], self.action_config)
        except ValueError:
            return None

    def pose_is_fresh(self) -> bool:
        return self.current_xyz_quat() is not None

    def gripper_is_fresh(self) -> bool:
        snapshot = self.snapshot()
        return snapshot is not None and self._gripper(snapshot) is not None

    def current_xyz_quat(self) -> tuple[np.ndarray, np.ndarray] | None:
        snapshot = self.snapshot()
        return None if snapshot is None else self._pose(snapshot)

    def current_xyz(self) -> np.ndarray | None:
        value = self.current_xyz_quat()
        return None if value is None else value[0]

    def current_absolute_action(self) -> np.ndarray | None:
        snapshot = self.snapshot()
        if snapshot is None:
            return None
        pose = self._pose(snapshot)
        gripper = self._gripper(snapshot)
        if pose is None or gripper is None:
            return None
        xyz, quat = pose
        return self._normalize(np.concatenate([xyz, quat, [gripper]]))

    def ensure_episode_origin(self) -> np.ndarray | None:
        if self.episode_origin is None:
            pose = self.current_xyz_quat()
            if pose is not None:
                self.episode_origin = np.concatenate(pose)
        return self.episode_origin

    def absolute_to_model(self, absolute8: Sequence[float]) -> np.ndarray:
        absolute = np.asarray(absolute8, dtype=np.float64).reshape(8)
        if self.pose_mode == "absolute":
            return absolute.copy()
        return absolute_action_to_relative(
            absolute,
            self._require_origin(),
            min_quat_norm=self.action_config.min_quat_norm,
        )

    def model_to_absolute(self, model8: Sequence[float]) -> np.ndarray:
        model = np.asarray(model8, dtype=np.float64).reshape(8)
        if self.pose_mode == "absolute":
            return model.copy()
        return relative_action_to_absolute(
            model,
            self._require_origin(),
            min_quat_norm=self.action_config.min_quat_norm,
        )

    def validate(self, model8: Sequence[float]) -> np.ndarray:
        absolute = self.model_to_absolute(model8)
        validated = validate_policy_action(absolute, self.action_config)
        if not np.array_equal(absolute[:3], validated[:3]):
            warning(
                "EEF workspace cap: "
                f"requested_xyz={absolute[:3].tolist()} "
                f"target_xyz={validated[:3].tolist()}"
            )
        return validated

    def _normalize(self, action8: Sequence[float]) -> np.ndarray:
        return normalize_condition_action(action8, self.action_config)

    def _require_origin(self) -> np.ndarray:
        origin = self.ensure_episode_origin()
        if origin is None:
            raise RuntimeError("Episode EEF origin is unavailable")
        return origin
