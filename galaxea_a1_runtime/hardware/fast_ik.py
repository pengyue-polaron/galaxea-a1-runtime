"""Fast in-process analytical Trust-Region LM IK solver for Galaxea A1.

Drop-in replacement for TracIkSolver (same A1EefKinematics base class, solve()
signature, IkSolution return type, A1EefIkTargetRejected exception, and
independent URDF FK verification) with zero Docker/RPC overhead.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from galaxea_a1_runtime.configuration.system import SystemConfig
from galaxea_a1_runtime.hardware.eef_ik import (
    A1EefIkTargetRejected,
    A1EefKinematics,
    IkSolution,
    _finite_vector,
    _quat_to_matrix,
    _rotation_vector,
)
from galaxea_a1_runtime.kinematics.dynamics import A1DynamicsModel, rotation_log

_W_POS = 10.0
_W_ROT = 2.0
_W_DIAG = np.array([_W_POS, _W_POS, _W_POS, _W_ROT, _W_ROT, _W_ROT], dtype=np.float64)
_NEUTRAL_POSTURE = np.array([0.0, 1.50, -1.25, -1.20, 0.50, 0.0], dtype=np.float64)


class FastLmIkSolver(A1EefKinematics):
    """Analytical geometric-Jacobian Trust-Region LM IK with multi-seed recovery."""

    def __init__(self, *, system: SystemConfig, **kwargs) -> None:
        super().__init__(**kwargs)
        self._model = A1DynamicsModel.from_urdf(
            system.eef_ik.urdf,
            joint_names=self.joint_names,
            lower_limits=self.lower_limits,
            upper_limits=self.upper_limits,
        )

    def close(self) -> None:
        """No-op for interface parity with subprocess-backed TracIkSolver."""

    def _lm_from_seed(
        self,
        q_init: np.ndarray,
        q_ref: np.ndarray,
        target_xyz: np.ndarray,
        target_rot: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        *,
        max_iters: int = 45,
    ) -> tuple[np.ndarray, float, float]:
        q = np.clip(q_init, lo, hi)
        lam = 1e-4
        eye6 = np.eye(6, dtype=np.float64)
        reg = 1e-4

        T, J = self._model.fk_and_jacobian(q)
        ep = target_xyz - T[:3, 3]
        er = rotation_log(target_rot @ T[:3, :3].T)
        r = np.concatenate((_W_POS * ep, _W_ROT * er))
        cost = float(np.dot(r, r))

        for _ in range(max_iters):
            pos_err = float(np.linalg.norm(ep))
            rot_err = float(np.linalg.norm(er))
            if pos_err <= 1e-4 and rot_err <= 1e-3:
                return q, pos_err, rot_err

            Jw = _W_DIAG[:, None] * J
            H = Jw.T @ Jw + (lam + reg) * eye6
            g = Jw.T @ r + reg * (q_ref - q)
            try:
                dq = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                lam = min(lam * 10.0, 1e2)
                continue

            step_max = float(np.max(np.abs(dq)))
            if step_max > 0.45:
                dq *= 0.45 / step_max

            q_try = np.clip(q + dq, lo, hi)
            if float(np.max(np.abs(q_try - q))) < 1e-10:
                lam = min(lam * 5.0, 1e2)
                if lam >= 10.0:
                    break
                continue

            T_try, J_try = self._model.fk_and_jacobian(q_try)
            ep_try = target_xyz - T_try[:3, 3]
            er_try = rotation_log(target_rot @ T_try[:3, :3].T)
            r_try = np.concatenate((_W_POS * ep_try, _W_ROT * er_try))
            cost_try = float(np.dot(r_try, r_try))

            if cost_try < cost:
                q, T, J = q_try, T_try, J_try
                ep, er, r, cost = ep_try, er_try, r_try, cost_try
                lam = max(lam * 0.35, 1e-7)
            else:
                lam = min(lam * 4.0, 1e2)
                if lam >= 50.0:
                    break

        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er))

    def solve(
        self,
        current_joint_positions: Sequence[float],
        target_xyz: Sequence[float],
        target_quat_xyzw: Sequence[float],
        *,
        max_joint_delta_rad: float | None = None,
    ) -> IkSolution:
        start = _finite_vector(current_joint_positions, len(self.joints), "IK seed")
        xyz = _finite_vector(target_xyz, 3, "target xyz")
        quat = _finite_vector(target_quat_xyzw, 4, "target quaternion")
        rotation = _quat_to_matrix(quat)

        delta = self.max_solution_delta_rad
        if max_joint_delta_rad is not None:
            if not np.isfinite(max_joint_delta_rad) or max_joint_delta_rad <= 0:
                raise ValueError(
                    "IK joint delta restriction must be finite and positive"
                )
            delta = min(delta, float(max_joint_delta_rad))
        if np.any(start < self.lower_limits) or np.any(start > self.upper_limits):
            raise ValueError("current joint positions violate tracked limits")

        lo = np.maximum(self.lower_limits, start - delta)
        hi = np.minimum(self.upper_limits, start + delta)
        began = time.monotonic()

        # Primary fast path from current joints (handles >95% of waypoints in <0.4 ms)
        q_best, p_err, r_err = self._lm_from_seed(start, start, xyz, rotation, lo, hi)
        best: tuple[float, np.ndarray, float, float] | None = None
        if (
            p_err <= self.position_tolerance_m
            and r_err <= self.orientation_tolerance_rad
        ):
            best = (float(np.max(np.abs(q_best - start))), q_best, p_err, r_err)

        # Deterministic local multi-seed recovery when primary seed stalls near singularities
        if best is None:
            yaw_hint = float(np.arctan2(xyz[1], max(xyz[0], 0.05)))
            seeds = [
                np.array([yaw_hint, start[1], start[2], start[3], start[4], start[5]]),
                start + np.array([0.0, 0.25, -0.25, 0.2, 0.15, 0.0]),
                start + np.array([0.0, -0.25, 0.25, -0.2, -0.15, 0.0]),
                start + np.array([0.0, 0.0, 0.0, 0.6, -0.3, 0.6]),
                start + np.array([0.0, 0.0, 0.0, -0.6, 0.3, -0.6]),
                0.5 * (start + _NEUTRAL_POSTURE),
                np.array([yaw_hint, 1.55, -1.30, -1.55, 0.55, 0.0]),
            ]
            for seed in seeds:
                q_try, pe, re = self._lm_from_seed(
                    seed, start, xyz, rotation, lo, hi, max_iters=55
                )
                if (
                    pe <= self.position_tolerance_m
                    and re <= self.orientation_tolerance_rad
                ):
                    d_try = float(np.max(np.abs(q_try - start)))
                    if best is None or d_try < best[0]:
                        best = (d_try, q_try, pe, re)
                        if pe <= 2e-4 and re <= 2e-3 and d_try <= 0.6 * delta:
                            break

        if best is None:
            raise A1EefIkTargetRejected(
                "Fast LM IK did not converge within joint and solution-delta bounds "
                f"(best pos_err={p_err * 1000:.2f}mm rot_err={r_err:.4f}rad)"
            )

        _, q, _, _ = best
        if np.any(q < lo - 1e-12) or np.any(q > hi + 1e-12):
            raise A1EefIkTargetRejected(
                "Fast LM IK solution violates joint or solution-delta limits"
            )
        q = np.clip(q, lo, hi)
        max_delta = float(np.max(np.abs(q - start)))

        # Independent URDF FK verification via A1EefKinematics (same check as TracIkSolver)
        transform = self._kinematics(q)
        position_error = float(np.linalg.norm(xyz - transform[:3, 3]))
        orientation_error = float(
            np.linalg.norm(_rotation_vector(rotation @ transform[:3, :3].T))
        )
        if (
            position_error > self.position_tolerance_m
            or orientation_error > self.orientation_tolerance_rad
        ):
            raise A1EefIkTargetRejected(
                f"Fast LM IK FK verification failed: position={position_error:.5f}m "
                f"orientation={orientation_error:.5f}rad"
            )

        return IkSolution(
            tuple(float(v) for v in q),
            position_error,
            orientation_error,
            max_delta,
            time.monotonic() - began,
            backend="smooth_lm_ik",
        )


def build_fast_ik_solver(system: SystemConfig) -> FastLmIkSolver:
    """Construct an in-process FastLmIkSolver from tracked SystemConfig."""
    config = system.eef_ik
    joints = system.joint_safety
    return FastLmIkSolver(
        system=system,
        urdf_path=config.urdf,
        joint_names=joints.names,
        lower_limits=joints.lower_limits,
        upper_limits=joints.upper_limits,
        position_tolerance_m=config.position_tolerance_m,
        orientation_tolerance_rad=config.orientation_tolerance_rad,
        max_solution_delta_rad=config.max_solution_delta_rad,
    )
