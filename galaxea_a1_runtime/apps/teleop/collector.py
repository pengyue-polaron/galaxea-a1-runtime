#!/usr/bin/env python3
# ruff: noqa: E402
"""Interactive multi-episode teleoperation recorder implementation."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

ROOT_DIR = Path(__file__).resolve().parents[3]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from galaxea_a1_runtime.runtime.ros1_env import configure_ros1_python

# The tracked Python 3.12 ROS overlay and A1 SDK provide every collector message
# dependency. Do not expose Ubuntu's Python 3.10 site-packages: optional imports
# in Hugging Face datasets can otherwise load ABI-incompatible binary wheels.
configure_ros1_python(ROOT_DIR, include_system_site=False)

import rospy

from embodied_ops import (
    EpisodeDecision,
    announce_collection_session,
)
from embodied_ops.operator_panel import announce_input, announce_progress

from galaxea_a1_runtime.apps.teleop.collector_camera import TeleopCameraSession
from galaxea_a1_runtime.apps.teleop.collector_episode import TeleopEpisodeSession
from galaxea_a1_runtime.apps.teleop.dataset_contract import (
    direct_dataset_identity,
)
from galaxea_a1_runtime.apps.teleop.collection_task import (
    normalize_collection_task,
)
from galaxea_a1_runtime.apps.teleop.interaction import (
    A1_COLLECTION_INTERACTION,
    GUIDED_RECORDING_ACTION_IDS,
    GUIDED_REVIEW_ACTION_IDS,
    CollectionReadyAction,
    collection_ready_action_ids,
    normalize_collection_ready_action,
    normalize_collection_recording_decision,
)
from galaxea_a1_runtime.apps.teleop.bag_capture import require_source_topics_delivered
from galaxea_a1_runtime.apps.teleop.bag_contract import collection_export_lock
from galaxea_a1_runtime.apps.teleop.bag_export import export_provenance
from galaxea_a1_runtime.apps.teleop.bag_retention import (
    announce_removals,
    enforce_raw_retention,
    raw_recordings_usage,
    require_raw_capacity,
)
from galaxea_a1_runtime.apps.teleop.ros_state import RosTeleopState
from galaxea_a1_runtime.apps.teleop.reset_config import require_guided_reset
from galaxea_a1_runtime.configuration.cameras import required_front_roi
from galaxea_a1_runtime.collection import (
    validate_experiment_name,
)
from galaxea_a1_runtime.console import (
    Tone,
    failure,
    info,
    step,
    style,
    success,
)
from galaxea_a1_runtime.lerobot.direct_recording import (
    validate_direct_dataset_provenance,
)
from galaxea_a1_runtime.teleop.config_schema import TeleopConfig


def load_or_prompt_task(
    existing_tasks: tuple[str, ...], *, provided_task: str | None = None
) -> str:
    if provided_task is not None:
        return normalize_collection_task(provided_task)
    if existing_tasks:
        info("Existing experiment prompts:")
        for existing in existing_tasks:
            info(f"  - {existing}")
        info("Enter the exact prompt for the next episode.")
    else:
        info("First run: enter the task prompt.")
    task = input(style("Task > ", Tone.STEP)).strip()
    return normalize_collection_task(task)


def run(
    config: TeleopConfig,
    *,
    experiment: str,
    task: str | None = None,
    guided: bool = False,
) -> int:
    with collection_export_lock(
        config.collection.dataset_root.parent, wait_s=config.collection.ready_timeout_s
    ):
        return _collect(config, experiment=experiment, task=task, guided=guided)


def _collect(
    config: TeleopConfig, *, experiment: str, task: str | None, guided: bool
) -> int:
    if guided:
        require_guided_reset(config)
    experiment = validate_experiment_name(experiment)
    front_crop = required_front_roi(config.system.cameras)
    identity = direct_dataset_identity(config, experiment)
    existing = validate_direct_dataset_provenance(
        identity,
        export_provenance(config, experiment),
    )
    task = load_or_prompt_task(existing.tasks, provided_task=task)
    episode_index = existing.total_episodes
    announce_collection_session(
        experiment=experiment,
        task=task,
        repo_id=identity.repo_id,
        dataset_root=str(identity.target_root),
        next_episode=episode_index,
        configuration=(
            "contract=canonical A1 state and absolute joint action "
            f"· agent_view_roi={'full-frame' if front_crop is None else front_crop.xywh}"
        ),
    )
    if guided:
        announce_progress("destination", "Prompt", 0, None, detail=task, force=True)

    rospy.init_node("a1_teleop_collect", anonymous=False, disable_signals=True)
    ros_state = RosTeleopState(config)
    if not guided:
        _require_collection_feedback(config, ros_state)
    announce_removals(enforce_raw_retention(config))
    usage = raw_recordings_usage(config)
    if usage is not None:
        used, cap = usage
        info(f"Raw recordings: {used / 1e9:.1f} GB / cap {cap / 1e9:.1f} GB")
    discarded = 0
    saved = 0
    interrupted = False
    auto_start = guided
    episodes: TeleopEpisodeSession | None = None
    cameras = TeleopCameraSession(config)
    try:
        step("Starting cameras")
        camera_summary = cameras.start()
        success(f"Cameras ready: {camera_summary}")
        if config.collection.reset_policy.before_collection:
            announce_progress(
                "collection",
                "Collection episode",
                episode_index,
                None,
                phase="resetting",
                detail="Returning both arms to the start position",
                force=True,
            )
            step("Resetting A1 and leader before the first episode")
            reset_for_next_episode(config.path)
            if guided:
                _require_collection_feedback(config, ros_state)
            else:
                ros_state.wait_ready(timeout_s=config.collection.ready_timeout_s)
            success("Pre-collection Reset complete; fresh ROS state ready.")
        episodes = TeleopEpisodeSession(
            config=config,
            identity=identity,
            task=task,
            ros_state=ros_state,
            cameras=cameras,
        )
        reset_after_save = config.collection.reset_policy.after_save
        while not rospy.is_shutdown():
            episodes.apply_retention()
            require_raw_capacity(config)
            status_detail = _collection_status_detail(
                episode_index=episode_index, task=task, saved=saved
            )
            if auto_start:
                auto_start = False
                ready_action = CollectionReadyAction.START
            else:
                ready_action = _wait_for_episode_start(
                    episode_index,
                    status_detail,
                    guided=guided,
                    reset_after_save=reset_after_save,
                )
            if ready_action is CollectionReadyAction.QUIT:
                break
            if ready_action is CollectionReadyAction.ENABLE_RESET_AFTER_SAVE:
                reset_after_save = True
                continue
            if ready_action is CollectionReadyAction.DISABLE_RESET_AFTER_SAVE:
                reset_after_save = False
                continue
            if ready_action is CollectionReadyAction.RESET:
                announce_progress(
                    "collection",
                    "Collection episode",
                    episode_index,
                    None,
                    phase="resetting",
                    detail=status_detail,
                    force=True,
                )
                reset_for_next_episode(config.path)
                ros_state.wait_ready(timeout_s=config.collection.ready_timeout_s)
                continue
            announce_progress(
                "collection",
                "Collection episode",
                episode_index,
                None,
                phase="preparing",
                detail="PREPARING - HOLD STILL (wait for RECORDING)",
                force=True,
            )

            def announce_recording_ready() -> None:
                recording_detail = "RECORDING - MOVE NOW"
                announce_progress(
                    "collection",
                    "Collection episode",
                    episode_index,
                    None,
                    phase="recording",
                    detail=recording_detail,
                    force=True,
                )
                announce_input(
                    GUIDED_RECORDING_ACTION_IDS
                    if guided
                    else A1_COLLECTION_INTERACTION.recording_action_ids,
                    phase="recording",
                    detail=recording_detail,
                )

            completion = episodes.record(
                episode_index,
                on_recording_ready=announce_recording_ready,
                reset_after_save=reset_after_save,
                choose_reset_after_stop=_choose_reset_after_stop if guided else None,
            )
            if completion.decision == EpisodeDecision.QUIT:
                break
            if completion.decision == EpisodeDecision.SAVE:
                episode_index += 1
                saved += 1
            elif completion.decision == EpisodeDecision.DISCARD:
                discarded += 1
            if completion.reset_required:
                announce_progress(
                    "collection",
                    "Collection episode",
                    episode_index,
                    None,
                    phase="resetting",
                    detail=_collection_status_detail(
                        episode_index=episode_index,
                        task=task,
                        saved=saved,
                    ),
                    force=True,
                )
                reset_for_next_episode(config.path)
                ros_state.wait_ready(timeout_s=config.collection.ready_timeout_s)
    except (KeyboardInterrupt, EOFError):
        print()
        interrupted = True
    finally:
        cameras.close()
    if episodes is None:
        return 130 if interrupted or rospy.is_shutdown() else 1
    detail = f"Raw saved: {saved} · Discarded: {discarded}"
    info(detail)
    announce_progress(
        "collection",
        "Collection episode",
        episode_index,
        None,
        phase="completed",
        detail=detail,
        force=True,
    )
    return 0


def _require_collection_feedback(
    config: TeleopConfig, ros_state: RosTeleopState
) -> None:
    step("Waiting for ROS state")
    ros_state.wait_ready(timeout_s=config.collection.ready_timeout_s)
    success("ROS state ready.")
    step("Verifying recording stream delivery")
    require_source_topics_delivered(config.system)
    success("Recording streams are live.")


def _wait_for_episode_start(
    episode_index: int, detail: str, *, guided: bool, reset_after_save: bool
) -> CollectionReadyAction:
    announce_progress(
        "collection",
        "Collection episode",
        episode_index,
        None,
        phase="ready",
        detail=detail,
        force=True,
    )
    actions = ("start", "reset", "quit")
    if guided:
        detail = "Ready for the next episode."
    else:
        actions = collection_ready_action_ids(reset_after_save=reset_after_save)
        detail += f" · Reset after save={'on' if reset_after_save else 'off'}"
    announce_input(actions, phase="ready", detail=detail)
    command = input(
        style(A1_COLLECTION_INTERACTION.start_prompt(episode_index), Tone.STEP)
    )
    return normalize_collection_ready_action(command)


def _choose_reset_after_stop() -> bool:
    announce_input(
        GUIDED_REVIEW_ACTION_IDS,
        phase="review",
        detail="Recording stopped. Reset both arms or keep the current pose.",
    )
    while True:
        command = input(style("Recording stopped. Reset both arms? [y/n] ", Tone.STEP))
        # A Stop sent as the duration limit elapsed may already be in stdin.
        if command.strip():
            response = normalize_collection_recording_decision(command)
            if response.reset_required_override is not None:
                return response.reset_required_override


def _collection_status_detail(*, episode_index: int, task: str, saved: int) -> str:
    return f"Episode {episode_index} · {saved} raw saved · {task}"


def reset_for_next_episode(teleop_config: Path) -> None:
    runtime_script = ROOT_DIR / "scripts/apps/teleop/a1_teleop_runtime.sh"
    try:
        subprocess.run(
            [
                str(runtime_script.resolve()),
                "--config",
                str(teleop_config.resolve()),
                "_reset-live",
            ],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "automatic reset failed; collection stopped before the next episode"
        ) from exc
    print()


def run_safely(
    config: TeleopConfig,
    *,
    experiment: str,
    task: str | None = None,
    guided: bool = False,
) -> int:
    try:
        return run(config, experiment=experiment, task=task, guided=guided)
    except (RuntimeError, ValueError) as exc:
        failure(str(exc))
        return 1
