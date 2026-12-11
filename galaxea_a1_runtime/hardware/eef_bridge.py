"""EEF IK command staging for the A1 runtime."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from galaxea_a1_runtime.console import info
from galaxea_a1_runtime.hardware.eef_ik import (
    A1EefIkTargetRejected,
    IkSolution,
)
from galaxea_a1_runtime.hardware.fast_ik import FastLmIkSolver
from galaxea_a1_runtime.runtime.a1_client import A1Client
from galaxea_a1_runtime.runtime.telemetry_ipc import PoseSample

__all__ = [
    "EefIkCommandPublisher",
    "pose_sample_to_xyz_quat",
]


def pose_sample_to_xyz_quat(
    sample: PoseSample | None, *, min_quat_norm: float = 1e-9
) -> tuple[np.ndarray, np.ndarray] | None:
    if not np.isfinite(min_quat_norm) or min_quat_norm <= 0:
        raise ValueError("min_quat_norm must be finite and positive")
    if not isinstance(sample, dict):
        return None
    try:
        xyz = np.asarray(sample["position"], dtype=np.float64)
        quat = np.asarray(sample["quaternion"], dtype=np.float64)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if (
        xyz.shape != (3,)
        or quat.shape != (4,)
        or not np.isfinite(xyz).all()
        or not np.isfinite(quat).all()
    ):
        return None
    norm = float(np.linalg.norm(quat))
    if not np.isfinite(norm) or norm < min_quat_norm:
        return None
    return xyz, quat / norm


def check_ik_feedback(
    solver: FastLmIkSolver,
    solution: IkSolution,
    latest: Sequence[float] | None,
    *,
    max_joint_delta_rad: float | None = None,
) -> IkSolution:
    """Check an IK solution against the latest measured joints before execution."""
    if latest is None:
        raise RuntimeError("Joint feedback became stale during EEF IK")
    latest = np.asarray(latest, dtype=np.float64)
    if (
        latest.shape != (len(solver.joints),)
        or not np.isfinite(latest).all()
        or np.any(latest < solver.lower_limits)
        or np.any(latest > solver.upper_limits)
    ):
        raise RuntimeError("Invalid joint feedback after EEF IK")
    bound = solver.max_solution_delta_rad
    if max_joint_delta_rad is not None:
        bound = min(bound, max_joint_delta_rad)
    measured_delta = float(np.max(abs(np.asarray(solution.joint_positions) - latest)))
    # Match the solver's interval check without subtractive roundoff at
    # an exactly representable endpoint; still use the latest feedback.
    solved = np.asarray(solution.joint_positions)
    if np.any(solved < latest - bound) or np.any(solved > latest + bound):
        raise A1EefIkTargetRejected(
            "IK solution exceeds displacement from updated feedback"
        )
    return replace(solution, max_joint_delta_rad=measured_delta)


@dataclass
class EefIkCommandPublisher:
    """Solve absolute EEF targets and publish named joint targets."""

    client: A1Client
    joint_names: tuple[str, ...]
    current_joint_positions: Callable[[], Sequence[float] | None]
    solver: FastLmIkSolver
    gripper_to_stroke: Callable[[float], float]
    execute: bool
    log_solutions: bool = True
    event_sink: Callable[[str, dict], None] | None = None
    active_joint_target: tuple[float, ...] | None = field(default=None, init=False)
    _active_gripper_mm: float | None = field(default=None, init=False)
    _arm_requested: bool = field(default=False, init=False)
    active_target_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False
    )

    def publish_motion_enable(self, enabled: bool) -> None:
        if not self.execute:
            return
        with self.active_target_lock:
            if enabled:
                if self.active_joint_target is None:
                    raise RuntimeError("Cannot arm without a staged joint hold")
                # Acquire and refresh the lease before requesting activation.
                self._send_active_target()
                self._arm_requested = True
                self.client.arm(True)
            else:
                self.active_joint_target = None
                self._active_gripper_mm = None
                if self._arm_requested:
                    self.client.arm(False)
                    self._arm_requested = False

    def hold_current_target(self) -> tuple[float, ...]:
        current = self.current_joint_positions()
        if current is None:
            raise RuntimeError("Cannot stage an IK hold without fresh joint feedback")
        return self._set_active_joint_target(current)

    def set_active_action(
        self,
        action8: Sequence[float],
        *,
        max_joint_delta_rad: float | None = None,
        validate_solution: Callable[[IkSolution], None] | None = None,
        gripper_mm: float | None = None,
    ) -> IkSolution:
        action = np.asarray(action8, dtype=np.float64).reshape(8)
        if not np.all(np.isfinite(action)):
            raise ValueError("EEF IK action must contain only finite values")
        current = self.current_joint_positions()
        if current is None:
            raise RuntimeError("Cannot solve EEF IK without fresh joint feedback")
        with self.active_target_lock:
            previous = (
                None
                if self.active_joint_target is None
                else list(self.active_joint_target)
            )
        request = {
            "started_monotonic_ns": time.monotonic_ns(),
            "joint_names": list(self.joint_names),
            "current_joint_positions": list(current),
            "absolute_action": action.tolist(),
            "max_joint_delta_rad": max_joint_delta_rad,
            "previous_joint_target": previous,
        }
        if self.event_sink is not None:
            self.event_sink("ik_request", request)
        try:
            solution = self.solver.solve(
                current,
                action[:3],
                action[3:7],
                max_joint_delta_rad=max_joint_delta_rad,
            )
            # Optimization may take longer than a feedback period. Recheck the
            # displacement against fresh measured joints before staging output.
            latest = self.current_joint_positions()
            solution = check_ik_feedback(
                self.solver, solution, latest, max_joint_delta_rad=max_joint_delta_rad
            )
            latest = np.asarray(latest, dtype=np.float64)
            request["checked_joint_positions"] = latest.tolist()
            if validate_solution is not None:
                validate_solution(solution)
        except Exception as exc:
            if self.event_sink is not None:
                self.event_sink("ik_rejected", request | {"error": str(exc)})
            raise
        if self.event_sink is not None:
            self.event_sink("ik_solution", request | {"solution": asdict(solution)})
        self._set_active_joint_target(solution.joint_positions, gripper_mm=gripper_mm)
        if self.log_solutions:
            info(
                "EEF IK solved: "
                f"backend={solution.backend} "
                f"solve_time_s={solution.solve_time_s:.4f} "
                f"position_error_mm={solution.position_error_m * 1000.0:.3f} "
                f"orientation_error_deg="
                f"{np.degrees(solution.orientation_error_rad):.3f} "
                f"max_joint_delta_rad={solution.max_joint_delta_rad:.4f}"
            )
        return solution

    def publish_active_target(self) -> None:
        if not self.execute:
            return
        with self.active_target_lock:
            self._send_active_target()

    def _send_active_target(self) -> None:
        if self.active_joint_target is not None:
            self.client.command(self.active_joint_target, self._active_gripper_mm)

    def publish_action(
        self, action8: Sequence[float], *, publish_gripper: bool
    ) -> None:
        action = np.asarray(action8, dtype=np.float64).reshape(8)
        stroke = self.gripper_to_stroke(float(action[7])) if publish_gripper else None
        self.set_active_action(action, gripper_mm=stroke)
        self.publish_active_target()

    def _set_active_joint_target(
        self, positions: Sequence[float], *, gripper_mm: float | None = None
    ) -> tuple[float, ...]:
        values = np.asarray(positions, dtype=np.float64).reshape(-1)
        if values.shape != (len(self.joint_names),) or not np.all(np.isfinite(values)):
            raise ValueError("IK joint target has invalid shape or values")
        ordered = tuple(float(value) for value in values)
        with self.active_target_lock:
            self.active_joint_target = ordered
            if gripper_mm is not None:
                self._active_gripper_mm = gripper_mm
        return ordered
