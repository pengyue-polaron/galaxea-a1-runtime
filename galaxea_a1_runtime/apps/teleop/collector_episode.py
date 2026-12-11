"""Lifecycle for recording one teleop episode and queueing its export."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from embodied_ops import announce_episode_outcome
from embodied_ops.operator_panel import announce_input, announce_progress

from galaxea_a1_runtime.apps.teleop.bag_retention import (
    announce_removals,
    enforce_raw_retention,
    remove_raw_episode,
)
from galaxea_a1_runtime.apps.teleop.collector_camera import TeleopCameraSession
from galaxea_a1_runtime.apps.teleop.interaction import reset_required_after_recording
from galaxea_a1_runtime.apps.teleop.recording import (
    PreparationMotionError,
    RecordedEpisode,
    record_episode,
)
from galaxea_a1_runtime.collection import EpisodeDecision
from galaxea_a1_runtime.console import failure, success, warning
from galaxea_a1_runtime.lerobot.direct_recording import (
    DirectDatasetIdentity,
)
from galaxea_a1_runtime.teleop.config_schema import TeleopConfig


@dataclass(frozen=True)
class EpisodeCompletion:
    decision: EpisodeDecision
    frame_count: int = 0
    reset_required: bool = False


class TeleopEpisodeSession:
    def __init__(
        self,
        *,
        config: TeleopConfig,
        identity: DirectDatasetIdentity,
        task: str,
        ros_state: Any,
        cameras: TeleopCameraSession,
    ) -> None:
        self.config = config
        self.identity = identity
        self.task = task
        self.ros_state = ros_state
        self.cameras = cameras

    def record(
        self,
        episode_index: int,
        *,
        on_recording_ready: Callable[[], None],
        reset_after_save: bool,
        choose_reset_after_stop: Callable[[], bool] | None = None,
    ) -> EpisodeCompletion:
        try:
            recording = record_episode(
                config=self.config,
                experiment=self.identity.experiment,
                task=self.task,
                cameras=self.cameras,
                ros_state=self.ros_state,
                on_ready=lambda: self._announce_recording_ready(
                    episode_index, on_recording_ready
                ),
                on_stopping=(
                    _announce_stopping if choose_reset_after_stop is not None else None
                ),
            )
            decision = recording.decision
            if decision == EpisodeDecision.SAVE:
                detail = f"Raw saved · {recording.elapsed_s:.1f}s · Export queued"
                success(detail)
                announce_progress(
                    "raw-saved",
                    "Last recording",
                    episode_index + 1,
                    None,
                    phase="saved",
                    detail=detail,
                    force=True,
                )
                if choose_reset_after_stop is not None:
                    return EpisodeCompletion(
                        decision, reset_required=choose_reset_after_stop()
                    )
            else:
                remove_raw_episode(
                    self.config,
                    recording.bag_root,
                    reason="discarded episode",
                )
                announce_episode_outcome(
                    episode_index=episode_index,
                    decision=decision,
                    frame_count=0,
                    dataset_root=None,
                )
            return EpisodeCompletion(
                decision,
                frame_count=0,
                reset_required=self._reset_required(
                    recording, decision, reset_after_save=reset_after_save
                ),
            )
        except PreparationMotionError as error:
            warning(str(error))
            return EpisodeCompletion(
                EpisodeDecision.DISCARD,
                reset_required=self.config.collection.reset_policy.required_after(
                    EpisodeDecision.DISCARD
                ),
            )
        except BaseException:
            failure(
                "Collection stopped; raw bag retained under data/recordings and previous committed dataset preserved"
            )
            raise

    def apply_retention(self) -> None:
        announce_removals(enforce_raw_retention(self.config))

    @staticmethod
    def _announce_recording_ready(
        episode_index: int,
        callback: Callable[[], None],
    ) -> None:
        success(f"Recording started · episode {episode_index} · move now")
        callback()

    def _reset_required(
        self,
        recording: RecordedEpisode,
        decision: EpisodeDecision,
        *,
        reset_after_save: bool,
    ) -> bool:
        return reset_required_after_recording(
            decision,
            policy=self.config.collection.reset_policy,
            override=recording.reset_required_override,
            reset_after_save=reset_after_save,
        )


def _announce_stopping() -> None:
    announce_input((), phase="saving", detail="Finalizing the recording.")
