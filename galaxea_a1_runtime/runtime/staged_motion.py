"""App-agnostic activation of the locked staged-command relay."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from galaxea_a1_runtime.console import success
from galaxea_a1_runtime.runtime.telemetry_ipc import (
    TelemetrySnapshot,
    joint_positions,
    relay_status,
)


@dataclass(frozen=True)
class RelayStatus:
    state: str
    reason: str


class MotionFeedback:
    """Read relay state and staged joints from timestamped telemetry snapshots."""

    def __init__(
        self,
        snapshot: Callable[[], TelemetrySnapshot | None],
        joint_names: tuple[str, ...],
        max_status_age_s: float,
    ) -> None:
        self.snapshot = snapshot
        self.joint_names = joint_names
        self.max_status_age_s = max_status_age_s

    def status(self) -> RelayStatus | None:
        status = relay_status(self.snapshot(), max_age_s=self.max_status_age_s)
        if status is None:
            return None
        return RelayStatus(status["state"], status["reason"])

    def is_active(self) -> bool:
        status = self.status()
        return status is not None and status.state == "ACTIVE"

    def summary(self) -> str:
        status = self.status()
        if status is None:
            return "stale or unavailable"
        return f"{status.state}: {status.reason}"

    def max_error(
        self, target: Sequence[float], dof: int, *, max_age_s: float
    ) -> float | None:
        staged = joint_positions(
            self.snapshot(),
            self.joint_names,
            max_age_s=max_age_s,
            signal="staged_joints",
        )
        if staged is None or len(staged) != dof:
            return None
        return max(
            abs(value - goal) for value, goal in zip(staged, target, strict=True)
        )


def wait_for_staged_joint_alignment(
    monitor: MotionFeedback,
    target: Sequence[float],
    *,
    dof: int,
    timeout_s: float,
    max_age_s: float,
    tolerance_rad: float,
    is_shutdown,
    sleep=time.sleep,
    monotonic=time.monotonic,
    refresh=None,
) -> float:
    """Wait for a fresh staged joint target aligned with the hold."""

    deadline = monotonic() + timeout_s
    last_error: float | None = None
    while not is_shutdown() and monotonic() < deadline:
        if refresh is not None:
            refresh()
        last_error = monitor.max_error(target, dof, max_age_s=max_age_s)
        if last_error is not None and last_error <= tolerance_rad:
            return last_error
        sleep(0.02)
    detail = "no complete fresh staged command"
    if last_error is not None:
        detail = f"last max error={last_error:.6f}rad"
    raise RuntimeError(
        f"A1 runtime did not stage the initial hold within {timeout_s:.1f}s ({detail})"
    )


class StagedMotionGate:
    """Activate motion only after a fresh current-joint hold is staged."""

    def __init__(
        self,
        *,
        relay: Any,
        commander: Any,
        staged_monitor: Any,
        relay_enable_timeout_s: float,
        staged_wait_timeout_s: float,
        staged_max_age_s: float,
        staged_alignment_tolerance_rad: float,
        is_shutdown: Callable[[], bool],
        owner_label: str,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(relay_enable_timeout_s) or relay_enable_timeout_s <= 0:
            raise ValueError("staged motion relay timeout must be finite and positive")
        staged_settings = (
            staged_wait_timeout_s,
            staged_max_age_s,
            staged_alignment_tolerance_rad,
        )
        if not all(math.isfinite(value) for value in staged_settings):
            raise ValueError("staged-hold settings must be finite")
        if (
            staged_wait_timeout_s <= 0
            or staged_max_age_s <= 0
            or staged_alignment_tolerance_rad < 0
        ):
            raise ValueError(
                "staged-hold timeouts must be positive and alignment "
                "tolerance must be non-negative"
            )
        self.relay = relay
        self.commander = commander
        self.staged_monitor = staged_monitor
        self.relay_enable_timeout_s = relay_enable_timeout_s
        self.staged_wait_timeout_s = staged_wait_timeout_s
        self.staged_max_age_s = staged_max_age_s
        self.staged_alignment_tolerance_rad = staged_alignment_tolerance_rad
        self.is_shutdown = is_shutdown
        self.owner_label = owner_label
        self.monotonic = monotonic
        self.sleep = sleep
        self.motion_enabled = False
        self.motion_requested = False

    def publish_active_target(self) -> None:
        """Refresh the current staged target."""

        self.commander.publish_active_target()

    def stage_current_hold(self) -> None:
        """Keep a fresh current-joint hold staged while the relay is locked."""
        if self.motion_enabled:
            return
        hold = self.commander.hold_current_target()
        wait_for_staged_joint_alignment(
            self.staged_monitor,
            hold,
            dof=len(hold),
            timeout_s=self.staged_wait_timeout_s,
            max_age_s=self.staged_max_age_s,
            tolerance_rad=self.staged_alignment_tolerance_rad,
            is_shutdown=self.is_shutdown,
            sleep=self.sleep,
            monotonic=self.monotonic,
            refresh=self.commander.publish_active_target,
        )

    def activate_current_hold(self) -> None:
        """Stage current named joints and activate the relay on that hold."""

        if self.motion_enabled:
            self.enable_motion()
            return
        self.stage_current_hold()
        self.enable_motion()

    def enable_motion(self) -> None:
        """Open the relay only after a fresh ACTIVE acknowledgement."""

        if self.motion_enabled:
            if self.relay.is_active():
                return
            self.motion_enabled = False
            self.commander.publish_motion_enable(False)
            self.motion_requested = False
            raise RuntimeError(
                "A1 relay is no longer confirmed ACTIVE; refusing to publish "
                f"{self.owner_label} commands. Last relay state: {self.relay.summary()}"
            )

        self.motion_requested = True
        deadline = self.monotonic() + self.relay_enable_timeout_s
        last_state = "no status"
        try:
            self.commander.publish_motion_enable(True)
            while not self.is_shutdown() and self.monotonic() < deadline:
                status = self.relay.status()
                if status is not None:
                    last_state = f"{status.state}: {status.reason}"
                if status is not None and status.state == "ACTIVE":
                    self.motion_enabled = True
                    success("Real arm command relay is ACTIVE.")
                    return
                if status is not None and status.state == "FAULT":
                    break
                self.sleep(0.05)
        except BaseException:
            self.commander.publish_motion_enable(False)
            self.motion_requested = False
            raise
        self.commander.publish_motion_enable(False)
        self.motion_requested = False
        raise RuntimeError(f"A1 relay did not become ACTIVE: {last_state}")

    def disable_motion(self) -> None:
        """Lock the relay, including after partial initialization."""

        try:
            self.commander.publish_motion_enable(False)
        finally:
            self.motion_enabled = False
            self.motion_requested = False
