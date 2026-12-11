"""Shared fail-closed EEF policy command execution.

The executor stages a measured hold before arming and keeps the target current
while a policy waits for cameras or inference.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from galaxea_a1_runtime.hardware.eef_ik import IkSolution
from galaxea_a1_runtime.runtime.staged_motion import (
    StagedMotionGate,
    wait_for_staged_joint_alignment,
)
from galaxea_a1_runtime.runtime.telemetry_ipc import (
    TelemetryIpcClient,
    TelemetrySnapshot,
)

_FEEDBACK_PERIOD_S = 0.02
_KEEPALIVE_PERIOD_S = 0.05


class PolicyRuntime:
    """Read feedback and refresh guarded commands while inference is in flight."""

    def __init__(self) -> None:
        self._telemetry = TelemetryIpcClient()
        self._snapshot: TelemetrySnapshot | None = None
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._workers: list[threading.Thread] = []

    def start(
        self,
        keepalive: Callable[[], None],
        *,
        on_snapshot: Callable[[TelemetrySnapshot], None] | None = None,
    ) -> None:
        def poll() -> None:
            snapshot = self._telemetry.poll()
            if snapshot is not None:
                if on_snapshot is not None:
                    on_snapshot(snapshot)
                self._snapshot = snapshot

        for name, tick, period in (
            ("policy-feedback", poll, _FEEDBACK_PERIOD_S),
            ("policy-keepalive", keepalive, _KEEPALIVE_PERIOD_S),
        ):
            worker = threading.Thread(target=self._run, args=(tick, period), name=name)
            worker.start()
            self._workers.append(worker)

    def _run(self, tick: Callable[[], None], period: float) -> None:
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                tick()
                self._stop.wait(max(0.0, period - (time.monotonic() - started)))
        except Exception as exc:
            self._error = exc
            self._stop.set()

    def snapshot(self) -> TelemetrySnapshot | None:
        self.is_shutdown()
        return self._snapshot

    def is_shutdown(self) -> bool:
        if self._error is not None:
            raise RuntimeError("A1 policy socket worker failed") from self._error
        return self._stop.is_set()

    def close(self) -> None:
        self._stop.set()
        for worker in self._workers:
            worker.join()


class EefPolicyExecutor(StagedMotionGate):
    """Publish one validated EEF action through the locked command relay."""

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
        policy_label: str,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            relay=relay,
            commander=commander,
            staged_monitor=staged_monitor,
            relay_enable_timeout_s=relay_enable_timeout_s,
            staged_wait_timeout_s=staged_wait_timeout_s,
            staged_max_age_s=staged_max_age_s,
            staged_alignment_tolerance_rad=staged_alignment_tolerance_rad,
            is_shutdown=is_shutdown,
            owner_label=policy_label,
            monotonic=monotonic,
            sleep=sleep,
        )
        self.policy_label = policy_label

    def publish(self, policy_action: np.ndarray) -> np.ndarray:
        """Publish one validated action after deterministic hold activation."""

        if not self.motion_enabled:
            raise RuntimeError(
                f"{self.policy_label} current-joint hold is not ACTIVE; "
                "refusing to publish a policy action"
            )
        self.enable_motion()

        target = np.asarray(policy_action, dtype=np.float64).reshape(8).copy()
        self.commander.publish_action(target, publish_gripper=True)
        return target

    def hold_for_replan(self) -> None:
        """Replace the prior target with fresh current joints on a healthy relay."""
        if not self.motion_enabled:
            raise RuntimeError("Cannot replan without an ACTIVE policy hold")
        self.enable_motion()
        hold = self.commander.hold_current_target()
        self.commander.publish_active_target()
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
        )
        self.enable_motion()

    def publish_subgoal(
        self,
        policy_action: np.ndarray,
        *,
        max_joint_delta_rad: float,
        validate_solution: Callable[[IkSolution], None],
    ) -> IkSolution:
        """Solve a smaller arm-only target; preserve the existing gripper command."""
        if not self.motion_enabled:
            raise RuntimeError("Cannot execute an IK subgoal without an ACTIVE hold")
        self.enable_motion()
        solution = self.commander.set_active_action(
            policy_action,
            max_joint_delta_rad=max_joint_delta_rad,
            validate_solution=validate_solution,
        )
        self.commander.publish_active_target()
        return solution


def close_policy_resources(
    *,
    policy_label: str,
    executor: EefPolicyExecutor,
    runtime: PolicyRuntime,
    cameras: Any | None,
    client: Any | None,
) -> None:
    """Close bridge-owned resources in the fail-closed shutdown order."""

    operations = [runtime.close, executor.disable_motion]
    if cameras is not None:
        operations.append(cameras.close)
    if client is not None:
        operations.append(client.close)

    errors: list[BaseException] = []
    for operation in operations:
        try:
            operation()
        except BaseException as exc:  # Cleanup must always continue.
            errors.append(exc)
    if errors:
        raise BaseExceptionGroup(f"{policy_label} bridge cleanup failed", errors)
