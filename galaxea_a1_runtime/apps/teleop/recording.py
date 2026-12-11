"""Guarded raw-bag capture; training conversion occurs after finalization."""

from __future__ import annotations

import select
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from embodied_ops.operator_panel import announce_progress
from galaxea_a1_runtime.apps.teleop.bag_capture import RawBagRecorder, movement_sample
from galaxea_a1_runtime.apps.teleop.interaction import (
    normalize_collection_recording_decision,
)
from galaxea_a1_runtime.collection import EpisodeDecision
from galaxea_a1_runtime.console import info

PREPARATION_STILLNESS_WINDOW_S = 0.3
PREPARATION_MAX_JOINT_DRIFT_RAD = 0.15
PREPARATION_MAX_JOINT_SPEED_RAD_S = 0.5


class PreparationMotionError(RuntimeError):
    """The A1 moved after recording was requested but before it began."""


@dataclass(frozen=True)
class RecordedEpisode:
    bag_root: Path
    elapsed_s: float
    decision: EpisodeDecision
    reset_required_override: bool | None = None


def record_episode(*, config, experiment, task, cameras, on_ready, on_stopping=None):
    capture = RawBagRecorder(
        config, experiment=experiment, task=task, readers=cameras.camera_bridge
    )

    def position():
        return movement_sample(capture.telemetry, config.system)

    initial = position()
    decision = normalize_collection_recording_decision("q")
    outcome = "interrupted"
    try:
        capture.start()
        info(f"Raw episode: {capture.root}")
        try:
            _require_stationary_start(position, initial)
        except PreparationMotionError:
            outcome = "discard"
            raise
        capture.begin()
        on_ready()
        start = time.monotonic()
        max_duration = config.collection.max_duration_s
        period = 1.0 / config.collection.fps
        while True:
            capture.check()
            remaining = max_duration - (time.monotonic() - start)
            timeout = min(period, max(0.0, remaining)) if max_duration > 0 else period
            user_input = _poll_stdin_line(timeout)
            elapsed = time.monotonic() - start
            if user_input is not None or (max_duration > 0 and elapsed >= max_duration):
                decision = normalize_collection_recording_decision(user_input)
                outcome = decision.decision
                capture.request_stop(outcome)
                if on_stopping is not None:
                    on_stopping()
                break
            announce_progress(
                "capture",
                "Raw episode capture",
                elapsed,
                max_duration or None,
                phase="recording",
                detail="",
            )
    except BaseException as exc:
        try:
            capture.stop(outcome)
        except RuntimeError as stop_error:
            exc.add_note(str(stop_error))
        raise
    else:
        capture.stop(outcome)
    return RecordedEpisode(
        capture.root,
        (capture.manifest["end_ns"] - capture.manifest["start_ns"]) / 1e9,
        decision.decision,
        decision.reset_required_override,
    )


def _poll_stdin_line(timeout: float) -> str | None:
    try:
        readable, _, _ = select.select([sys.stdin], [], [], timeout)
    except (OSError, ValueError):
        time.sleep(timeout)
        return None
    if not readable:
        return None
    line = sys.stdin.readline()
    if line == "":
        return "q"
    return line.strip().lower()


def _require_stationary_start(position, initial: tuple[float, ...] | None) -> None:
    """Reject a start when the operator already moved the A1 during preparation."""

    if initial is None:
        raise RuntimeError("joint feedback unavailable before recording start")
    before = position()
    time.sleep(PREPARATION_STILLNESS_WINDOW_S)
    current = position()
    if before is None or current is None:
        raise RuntimeError("joint feedback became unavailable before recording start")
    labels = (*[f"joint {index}" for index in range(1, 7)], "gripper")
    drift = [value - origin for value, origin in zip(current, initial, strict=True)]
    speed = [
        (value - previous) / PREPARATION_STILLNESS_WINDOW_S
        for value, previous in zip(current, before, strict=True)
    ]
    worst_drift = max(range(len(drift)), key=lambda index: abs(drift[index]))
    worst_speed = max(range(len(speed)), key=lambda index: abs(speed[index]))
    if (
        abs(drift[worst_drift]) > PREPARATION_MAX_JOINT_DRIFT_RAD
        or abs(speed[worst_speed]) > PREPARATION_MAX_JOINT_SPEED_RAD_S
    ):
        reasons = []
        if abs(drift[worst_drift]) > PREPARATION_MAX_JOINT_DRIFT_RAD:
            reasons.append(f"{labels[worst_drift]} drift {drift[worst_drift]:+.2f}")
        if abs(speed[worst_speed]) > PREPARATION_MAX_JOINT_SPEED_RAD_S:
            reasons.append(f"{labels[worst_speed]} speed {speed[worst_speed]:+.2f}/s")
        raise PreparationMotionError(
            "The A1 moved while recording was preparing "
            f"({', '.join(reasons)}), so the episode was not started. Keep the arm "
            "still until the console shows Recording."
        )
