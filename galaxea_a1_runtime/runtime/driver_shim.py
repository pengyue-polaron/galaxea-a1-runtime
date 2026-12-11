"""Staged ROS-free vendor driver shim contract for isolating Galaxea A1's iarm_node.

Combines A1's fail-closed safety rules with ``embodied_ops.runtime.SessionLeaseManager``
and an ``InMemoryVendorDriver`` for offline verification. Live hardware continues to run
through the existing ``a1-noetic`` container until the C++ ROS1-to-UDS peer is wired and
verified on hardware.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from embodied_ops.inference import JointActionContract
from embodied_ops.runtime import SessionLeaseManager, SessionMode

from galaxea_a1_runtime.configuration.system import SystemConfig
from galaxea_a1_runtime.safety import (
    RelayInputs,
    actuator_error_block_reason,
    gripper_stroke_block_reason,
    relay_block_reason,
    validate_initial_alignment,
)


@dataclass(frozen=True, slots=True)
class VendorFeedback:
    """One vendor state packet delivered across the thin driver shim boundary."""

    joint_positions_rad: tuple[float, ...]
    gripper_stroke_mm: float
    motor_error_codes: tuple[int, ...]
    monotonic_s: float
    seq: int


@dataclass(frozen=True, slots=True)
class VendorCommand:
    """One validated joint + gripper command forwarded to the thin driver shim."""

    joint_positions_rad: tuple[float, ...]
    gripper_stroke_mm: float
    sequence: int
    sent_monotonic_ns: int


class VendorDriverPeer(Protocol):
    """Minimal transport peer implemented by the ROS1-to-UDS shim or a fake driver."""

    def latest_feedback(self) -> VendorFeedback | None: ...

    def send_command(self, command: VendorCommand) -> None: ...

    def hold_current(self) -> None: ...


class InMemoryVendorDriver:
    """Deterministic ROS-free fake vendor driver for offline parity and fault injection."""

    def __init__(
        self,
        initial_q_rad: Sequence[float],
        *,
        initial_gripper_mm: float = 104.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.Lock()
        self._monotonic = monotonic
        self._q = tuple(float(v) for v in initial_q_rad)
        self._grip_mm = float(initial_gripper_mm)
        self._errors: tuple[int, ...] = (0,) * (len(self._q) + 1)
        self._seq = 1
        self._last_fb_s = self._monotonic()
        self.commands_received: list[VendorCommand] = []
        self.hold_count = 0

    def inject_motor_errors(self, codes: Sequence[int]) -> None:
        with self._lock:
            self._errors = tuple(int(c) for c in codes)

    def set_feedback_timestamp(self, monotonic_s: float) -> None:
        with self._lock:
            self._last_fb_s = float(monotonic_s)

    def latest_feedback(self) -> VendorFeedback:
        with self._lock:
            return VendorFeedback(
                joint_positions_rad=self._q,
                gripper_stroke_mm=self._grip_mm,
                motor_error_codes=self._errors,
                monotonic_s=self._last_fb_s,
                seq=self._seq,
            )

    def send_command(self, command: VendorCommand) -> None:
        with self._lock:
            self.commands_received.append(command)
            self._q = command.joint_positions_rad
            self._grip_mm = command.gripper_stroke_mm
            self._seq += 1
            self._last_fb_s = self._monotonic()

    def hold_current(self) -> None:
        with self._lock:
            self.hold_count += 1


class A1VendorShimCoordinator:
    """ROS-free fail-closed actuator arbiter combining A1 safety rules and SessionLeaseManager."""

    def __init__(
        self,
        system: SystemConfig,
        peer: VendorDriverPeer,
        *,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.system = system
        self.peer = peer
        self._monotonic = monotonic
        self._arm_dof = len(system.joint_safety.names)
        self._aligned = False
        self._wd_stop = threading.Event()
        self._wd_thread: threading.Thread | None = None
        self.leases = SessionLeaseManager(
            lease_timeout_s=system.robot_service.lease_timeout_s,
            command_timeout_s=system.robot_service.command_timeout_s,
            monotonic=monotonic,
            on_command_acquired=self._on_acquire,
            on_command_released=self._on_release,
        )

    def start_watchdog(self, *, interval_s: float = 0.05) -> None:
        """Start periodic expiry watcher so silent idle leases trigger hold_current() promptly."""
        if self._wd_thread is not None and self._wd_thread.is_alive():
            return
        self._wd_stop.clear()

        def _loop() -> None:
            while not self._wd_stop.wait(interval_s):
                try:
                    self.leases.expire_stale()
                except Exception:  # noqa: BLE001 - fail-closed state is already latched in leases
                    break

        self._wd_thread = threading.Thread(
            target=_loop, name="a1-shim-watchdog", daemon=True
        )
        self._wd_thread.start()

    def stop_watchdog(self) -> None:
        self._wd_stop.set()
        if self._wd_thread is not None:
            self._wd_thread.join(timeout=2.0)
            self._wd_thread = None

    def _on_acquire(self, _session_id: str) -> None:
        fb = self._require_fresh_feedback()
        block = self._check_motor_health(fb)
        if block is not None:
            raise RuntimeError(f"refusing command lease: {block}")
        self._aligned = False

    def _on_release(self, _session_id: str, _reason: str) -> None:
        self._aligned = False
        self.peer.hold_current()

    def _require_fresh_feedback(self) -> VendorFeedback:
        fb = self.peer.latest_feedback()
        if fb is None:
            raise RuntimeError("no vendor driver feedback available")
        if len(fb.joint_positions_rad) != self._arm_dof:
            raise RuntimeError(
                f"vendor feedback has {len(fb.joint_positions_rad)} joints, expected {self._arm_dof}"
            )
        if not all(math.isfinite(v) for v in fb.joint_positions_rad):
            raise RuntimeError("vendor feedback contains non-finite joint positions")
        if not math.isfinite(fb.gripper_stroke_mm):
            raise RuntimeError("vendor feedback contains non-finite gripper stroke")
        if not math.isfinite(fb.monotonic_s):
            raise RuntimeError("vendor feedback timestamp is non-finite")
        now = self._monotonic()
        age = now - fb.monotonic_s
        if (
            not math.isfinite(age)
            or age < 0.0
            or age > self.system.joint_safety.max_feedback_age_s
        ):
            raise RuntimeError(f"vendor feedback stale or invalid (age={age:.3f}s)")
        return fb

    def _check_motor_health(self, fb: VendorFeedback) -> str | None:
        now = self._monotonic()
        age = now - fb.monotonic_s
        if not math.isfinite(age) or age < 0.0:
            return f"invalid feedback age: {age}"
        arm_block = relay_block_reason(
            RelayInputs(
                enabled=True,
                joint_age=age,
                source_age=0.0,
                status_age=age,
                joint_count=len(fb.joint_positions_rad),
                source_count=self._arm_dof,
                motor_error_codes=fb.motor_error_codes,
            ),
            arm_joints=self._arm_dof,
            max_input_age=self.system.relay.max_input_age_s,
            max_status_age=self.system.relay.max_status_age_s,
        )
        if arm_block is not None:
            return arm_block
        # Require gripper motor status entry (fail closed if truncated).
        return actuator_error_block_reason(
            fb.motor_error_codes,
            index=self._arm_dof,
            label="gripper",
            ignored_mask=self.system.relay.gripper_ignored_error_mask,
        )

    def open_observe(self, client_name: str) -> str:
        return self.leases.open(
            mode=SessionMode.OBSERVE, client_name=client_name
        ).session_id

    def open_command(self, client_name: str) -> str:
        return self.leases.open(
            mode=SessionMode.COMMAND, client_name=client_name
        ).session_id

    def observe(self, session_id: str) -> dict[str, float]:
        self.leases.require_observe(session_id)
        fb = self._require_fresh_feedback()
        grip_norm = JointActionContract.normalize_gripper(
            fb.gripper_stroke_mm,
            min_value=self.system.gripper.stroke_min_mm,
            max_value=self.system.gripper.stroke_max_mm,
            clamp=True,
        )
        out = {
            f"joint_{idx + 1}_rad": val
            for idx, val in enumerate(fb.joint_positions_rad)
        }
        out["gripper_normalized"] = grip_norm
        return out

    def command(
        self,
        session_id: str,
        *,
        joint_positions_rad: Sequence[float],
        gripper_open_fraction: float,
        sequence: int,
        sent_monotonic_ns: int,
    ) -> dict[str, float]:
        if len(joint_positions_rad) != self._arm_dof:
            raise ValueError(
                f"joint_positions_rad must have exact length {self._arm_dof}, "
                f"got {len(joint_positions_rad)}"
            )
        q_target = tuple(float(v) for v in joint_positions_rad)
        if not all(math.isfinite(v) for v in q_target):
            raise ValueError("joint_positions_rad contains non-finite values")
        for idx, (val, lo, hi) in enumerate(
            zip(
                q_target,
                self.system.joint_safety.lower_limits,
                self.system.joint_safety.upper_limits,
                strict=True,
            )
        ):
            if val < lo or val > hi:
                raise ValueError(
                    f"{self.system.joint_safety.names[idx]}={val:.4f} outside [{lo:.4f}, {hi:.4f}]"
                )
        stroke_mm = JointActionContract.denormalize_gripper(
            gripper_open_fraction,
            min_value=self.system.gripper.stroke_min_mm,
            max_value=self.system.gripper.stroke_max_mm,
        )
        grip_block = gripper_stroke_block_reason(
            stroke_mm,
            minimum_mm=self.system.gripper.stroke_min_mm,
            maximum_mm=self.system.gripper.stroke_max_mm,
        )
        if grip_block is not None:
            raise ValueError(grip_block)

        def _dispatch() -> dict[str, float]:
            fb = self._require_fresh_feedback()
            block = self._check_motor_health(fb)
            if block is not None:
                raise RuntimeError(f"command blocked by safety gate: {block}")
            if not self._aligned:
                validate_initial_alignment(
                    fb.joint_positions_rad,
                    q_target,
                    max_abs_error=self.system.joint_safety.initial_alignment_tolerance_rad,
                )
                self._aligned = True
            self.peer.send_command(
                VendorCommand(
                    joint_positions_rad=q_target,
                    gripper_stroke_mm=stroke_mm,
                    sequence=sequence,
                    sent_monotonic_ns=sent_monotonic_ns,
                )
            )
            return self.observe(session_id)

        return self.leases.execute_command(
            session_id,
            sequence=sequence,
            sent_monotonic_ns=sent_monotonic_ns,
            dispatch=_dispatch,
        )

    def close_session(self, session_id: str) -> None:
        self.leases.close_session(session_id)

    def shutdown(self) -> None:
        self.stop_watchdog()
        self.leases.shutdown()
