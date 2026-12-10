"""Time-optimal 7-segment S-curve joint motion and SE(3) blended Cartesian planner.

Pure NumPy (no SciPy, no ROS) so it works identically in the host venv and the
ROS1 controller container.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from galaxea_a1_runtime.kinematics.dynamics import (
    A1DynamicsModel,
    rotation_from_quaternion,
    rotation_log,
    slerp_quaternion,
)


from galaxea_a1_runtime.kinematics.control_params import (
    DEFAULT_SMOOTH_LIMITS,
    MotionLimits,
)
from galaxea_a1_runtime.kinematics.control_params import (
    SPEED_PROFILES as SPEED_PROFILES,
)


@dataclass(frozen=True)
class IkResult:
    """Result of one continuous-seed damped least-squares IK solve."""

    q: np.ndarray
    pos_error_m: float
    rot_error_rad: float
    min_singular_value: float
    iterations: int
    converged: bool


class SCurveProfile1D:
    """Exact rest-to-rest 7-segment time-optimal jerk-limited S-curve on [0, D].

    Guarantees C2 continuity (continuous acceleration, bounded jerk), zero
    overshoot, and significantly higher average speed than a quintic polynomial.
    """

    def __init__(
        self, distance: float, v_max: float, a_max: float, j_max: float
    ) -> None:
        self.distance = float(abs(distance))
        if self.distance < 1e-12:
            self.tj = self.ta = self.tv = 0.0
            self.j = self.a_lim = self.v_lim = 0.0
            self.duration = 0.0
            self._segs: list[tuple[float, float, float, float, float]] = []
            return

        v_m = max(float(v_max), 1e-6)
        a_m = max(float(a_max), 1e-6)
        j_m = max(float(j_max), 1e-6)

        # Case 1: Check whether max velocity v_m is reached.
        if v_m * j_m >= a_m * a_m:
            tj = a_m / j_m
            ta = v_m / a_m - tj
            a_lim = a_m
        else:
            tj = float(np.sqrt(v_m / j_m))
            ta = 0.0
            a_lim = j_m * tj

        # Distance covered during accel + decel to reach v_m:
        d_acc_dec = v_m * (2.0 * tj + ta)
        if d_acc_dec <= self.distance:
            tv = (self.distance - d_acc_dec) / v_m
            v_lim = v_m
        else:
            # Cruise velocity not reached (tv = 0): solve for peak acceleration/vel.
            tv = 0.0
            # Threshold distance where a_m is just reached with ta = 0:
            d_a_crit = 2.0 * (a_m**3) / (j_m**2)
            if self.distance >= d_a_crit:
                # Reaches a_m with ta > 0
                tj = a_m / j_m
                # d = a_m * (2*tj + ta) * (tj + ta) -> ta^2 + 3*tj*ta + 2*tj^2 - d/a_m = 0
                disc = max(
                    0.0, 9.0 * tj * tj - 4.0 * (2.0 * tj * tj - self.distance / a_m)
                )
                ta = 0.5 * (-3.0 * tj + float(np.sqrt(disc)))
                a_lim = a_m
                v_lim = a_m * (tj + ta)
            else:
                # Triangular acceleration (ta = 0, tv = 0): d = 2 * j_m * tj^3
                ta = 0.0
                tj = float(np.cbrt(self.distance / (2.0 * j_m)))
                a_lim = j_m * tj
                v_lim = j_m * tj * tj

        self.tj = float(tj)
        self.ta = float(ta)
        self.tv = float(tv)
        self.j = float(j_m)
        self.a_lim = float(a_lim)
        self.v_lim = float(v_lim)
        self.duration = 4.0 * self.tj + 2.0 * self.ta + self.tv

        # Precompute exact 7-segment boundary states: (dt, jerk, p0, v0, a0)
        durs_jerks = [
            (self.tj, +self.j),
            (self.ta, 0.0),
            (self.tj, -self.j),
            (self.tv, 0.0),
            (self.tj, -self.j),
            (self.ta, 0.0),
            (self.tj, +self.j),
        ]
        segs = []
        p, v, a = 0.0, 0.0, 0.0
        for dt, jk in durs_jerks:
            segs.append((dt, jk, p, v, a))
            p = p + v * dt + 0.5 * a * dt * dt + (1.0 / 6.0) * jk * (dt**3)
            v = v + a * dt + 0.5 * jk * dt * dt
            a = a + jk * dt
        self._segs = segs

    def evaluate(self, t: float) -> tuple[float, float, float]:
        if self.duration <= 0.0 or t <= 0.0:
            return 0.0, 0.0, 0.0
        if t >= self.duration:
            return self.distance, 0.0, 0.0
        rem = float(t)
        for dt, jk, p0, v0, a0 in self._segs:
            if rem <= dt:
                p = p0 + v0 * rem + 0.5 * a0 * rem * rem + (1.0 / 6.0) * jk * (rem**3)
                v = v0 + a0 * rem + 0.5 * jk * rem * rem
                a = a0 + jk * rem
                return p, v, a
            rem -= dt
        return self.distance, 0.0, 0.0


class SCurveJointTrajectory:
    """Time-synchronized 6-DOF 7-segment S-curve rest-to-rest trajectory."""

    def __init__(
        self,
        q0: np.ndarray,
        q1: np.ndarray,
        profile: SCurveProfile1D,
        duration_scale: float = 1.0,
    ) -> None:
        self.q0 = np.asarray(q0, dtype=np.float64).copy()
        self.q1 = np.asarray(q1, dtype=np.float64).copy()
        self.delta = self.q1 - self.q0
        self.profile = profile
        self.scale = float(max(duration_scale, 1.0))
        self.duration = float(max(profile.duration * self.scale, 1e-3))

    @classmethod
    def build(
        cls,
        q0: Sequence[float],
        q1: Sequence[float],
        *,
        limits: MotionLimits = DEFAULT_SMOOTH_LIMITS,
        min_duration: float = 0.15,
    ) -> SCurveJointTrajectory:
        q0v = np.asarray(q0, dtype=np.float64)
        q1v = np.asarray(q1, dtype=np.float64)
        dist = np.abs(q1v - q0v)
        # Parameterize s in [0, 1] with exact per-joint scaled limits:
        # |dq_j| = dist_j * s_dot <= max_vel_j  =>  s_dot <= min_j(max_vel_j / dist_j)
        active = dist > 1e-6
        if not np.any(active):
            prof = SCurveProfile1D(0.0, 1.0, 1.0, 1.0)
            return cls(q0v, q1v, prof, duration_scale=1.0)
        s_v = float(np.min(limits.max_vel[active] / dist[active]))
        s_a = float(np.min(limits.max_acc[active] / dist[active]))
        s_j = float(np.min(limits.max_jerk[active] / dist[active]))
        prof = SCurveProfile1D(1.0, s_v, s_a, s_j)
        scale = max(1.0, float(min_duration) / max(prof.duration, 1e-6))
        return cls(q0v, q1v, prof, duration_scale=scale)

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if t <= 0.0:
            return self.q0.copy(), np.zeros_like(self.q0), np.zeros_like(self.q0)
        if t >= self.duration:
            return self.q1.copy(), np.zeros_like(self.q1), np.zeros_like(self.q1)
        s, ds, d2s = self.profile.evaluate(t / self.scale)
        ds /= self.scale
        d2s /= self.scale * self.scale
        return self.q0 + s * self.delta, ds * self.delta, d2s * self.delta


class QuinticJointTrajectory:
    """C2-continuous minimum-jerk 5th-order polynomial trajectory (supports v0, a0 != 0)."""

    def __init__(
        self,
        q0: np.ndarray,
        v0: np.ndarray,
        a0: np.ndarray,
        q1: np.ndarray,
        v1: np.ndarray,
        a1: np.ndarray,
        duration: float,
    ) -> None:
        self.duration = float(max(duration, 1e-3))
        t = self.duration
        t2 = t * t
        t3 = t2 * t
        t4 = t3 * t
        t5 = t4 * t

        self.q0 = np.asarray(q0, dtype=np.float64).copy()
        self.q1 = np.asarray(q1, dtype=np.float64).copy()
        dq = self.q1 - self.q0 - v0 * t - 0.5 * a0 * t2
        dv = v1 - v0 - a0 * t
        da = a1 - a0

        self.c0 = self.q0
        self.c1 = np.asarray(v0, dtype=np.float64).copy()
        self.c2 = 0.5 * np.asarray(a0, dtype=np.float64)
        self.c3 = (10.0 * dq) / t3 - (4.0 * dv) / t2 + da / (2.0 * t)
        self.c4 = (-15.0 * dq) / t4 + (7.0 * dv) / t3 - da / t2
        self.c5 = (6.0 * dq) / t5 - (3.0 * dv) / t4 + da / (2.0 * t3)

    @classmethod
    def build(
        cls,
        q0: Sequence[float],
        q1: Sequence[float],
        *,
        v0: Sequence[float] | None = None,
        a0: Sequence[float] | None = None,
        limits: MotionLimits = DEFAULT_SMOOTH_LIMITS,
        lower_limits: np.ndarray | None = None,
        upper_limits: np.ndarray | None = None,
        min_duration: float = 0.15,
    ) -> QuinticJointTrajectory | SCurveJointTrajectory:
        q0v = np.asarray(q0, dtype=np.float64)
        q1v = np.asarray(q1, dtype=np.float64)
        v0v = np.zeros_like(q0v) if v0 is None else np.asarray(v0, dtype=np.float64)
        a0v = np.zeros_like(q0v) if a0 is None else np.asarray(a0, dtype=np.float64)

        # From rest: use faster time-optimal 7-segment S-curve!
        if float(np.max(np.abs(v0v))) < 0.03 and float(np.max(np.abs(a0v))) < 0.15:
            return SCurveJointTrajectory.build(
                q0v, q1v, limits=limits, min_duration=min_duration
            )

        zeros = np.zeros_like(q0v)
        dist = np.abs(q1v - q0v)
        t_vel = float(np.max(1.875 * dist / np.maximum(limits.max_vel, 1e-6)))
        t_acc = float(
            np.max(np.sqrt(5.7735027 * dist / np.maximum(limits.max_acc, 1e-6)))
        )
        t_jerk = float(np.max(np.cbrt(60.0 * dist / np.maximum(limits.max_jerk, 1e-6))))
        t_stop = float(np.max(1.8 * np.abs(v0v) / np.maximum(limits.max_acc, 1e-6)))
        dur = max(float(min_duration), t_vel, t_acc, t_jerk, t_stop)

        for _ in range(12):
            traj = cls(q0v, v0v, a0v, q1v, zeros, zeros, dur)
            ts = np.linspace(0.0, dur, 65)
            qs, vs, accs, jerks = traj.sample_grid(ts)
            v_ratio = float(np.max(np.abs(vs) / limits.max_vel))
            a_ratio = float(np.max(np.abs(accs) / limits.max_acc))
            j_ratio = float(np.max(np.abs(jerks) / limits.max_jerk))
            limit_violation = False
            if lower_limits is not None and upper_limits is not None:
                margin = 1e-4
                if np.any(qs < lower_limits - margin) or np.any(
                    qs > upper_limits + margin
                ):
                    limit_violation = True
            scale = max(v_ratio, np.sqrt(a_ratio), np.cbrt(j_ratio))
            if scale <= 1.02 and not limit_violation:
                return traj
            dur *= max(scale * 1.05, 1.25 if limit_violation else 1.05)
        return cls(q0v, v0v, a0v, q1v, zeros, zeros, dur)

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = float(np.clip(t, 0.0, self.duration))
        u2 = u * u
        u3 = u2 * u
        u4 = u3 * u
        u5 = u4 * u
        p = (
            self.c0
            + self.c1 * u
            + self.c2 * u2
            + self.c3 * u3
            + self.c4 * u4
            + self.c5 * u5
        )
        v = (
            self.c1
            + 2.0 * self.c2 * u
            + 3.0 * self.c3 * u2
            + 4.0 * self.c4 * u3
            + 5.0 * self.c5 * u4
        )
        a = (
            2.0 * self.c2
            + 6.0 * self.c3 * u
            + 12.0 * self.c4 * u2
            + 20.0 * self.c5 * u3
        )
        if t >= self.duration:
            return self.q1.copy(), np.zeros_like(self.q1), np.zeros_like(self.q1)
        return p, v, a

    def sample_grid(
        self, ts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u = np.clip(ts, 0.0, self.duration)[:, None]
        u2 = u * u
        u3 = u2 * u
        u4 = u3 * u
        u5 = u4 * u
        p = (
            self.c0
            + self.c1 * u
            + self.c2 * u2
            + self.c3 * u3
            + self.c4 * u4
            + self.c5 * u5
        )
        v = (
            self.c1
            + 2.0 * self.c2 * u
            + 3.0 * self.c3 * u2
            + 4.0 * self.c4 * u3
            + 5.0 * self.c5 * u4
        )
        a = (
            2.0 * self.c2
            + 6.0 * self.c3 * u
            + 12.0 * self.c4 * u2
            + 20.0 * self.c5 * u3
        )
        j = 6.0 * self.c3 + 24.0 * self.c4 * u + 60.0 * self.c5 * u2
        return p, v, a, j


class SampledPathTrajectory:
    """C2 TOPP time-optimal jerk-smoothed trajectory through dense joint waypoints Q(s).

    Combines shape-preserving Fritsch-Carlson cubic Hermite path Q(s), s in [0,1]
    with forward-backward Time-Optimal Path Parameterization (TOPP) and two-pass
    triangular jerk smoothing so straight segments cruise at full speed while
    blended corners slow smoothly to exact centripetal limits.
    """

    def __init__(
        self,
        waypoints: np.ndarray,
        t_grid: np.ndarray,
        s_grid: np.ndarray,
        ds_grid: np.ndarray,
        d2s_grid: np.ndarray,
    ) -> None:
        q = np.asarray(waypoints, dtype=np.float64)
        if q.ndim != 2 or len(q) < 2:
            raise ValueError("SampledPathTrajectory needs at least 2 waypoints")
        self.q = q.copy()
        self.n = len(q)
        self.ds = 1.0 / (self.n - 1)
        self.t_grid = np.asarray(t_grid, dtype=np.float64)
        self.s_grid = np.asarray(s_grid, dtype=np.float64)
        self.ds_grid = np.asarray(ds_grid, dtype=np.float64)
        self.d2s_grid = np.asarray(d2s_grid, dtype=np.float64)
        self.duration = float(max(self.t_grid[-1], 1e-3))

        secants = np.diff(self.q, axis=0) / self.ds
        m = np.zeros_like(self.q)
        m[0] = secants[0]
        m[-1] = secants[-1]
        if self.n > 2:
            s_left = secants[:-1]
            s_right = secants[1:]
            same_sign = (s_left * s_right) > 0.0
            denom = s_left + s_right
            harm = np.where(
                same_sign & (np.abs(denom) > 1e-12),
                2.0 * s_left * s_right / np.where(np.abs(denom) > 1e-12, denom, 1.0),
                0.0,
            )
            m[1:-1] = harm
        self.m = m

    def _eval_path(self, s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_clamped = float(np.clip(s, 0.0, 1.0))
        if s_clamped >= 1.0:
            return self.q[-1].copy(), self.m[-1].copy(), np.zeros_like(self.q[-1])
        idx = min(int(s_clamped / self.ds), self.n - 2)
        h = self.ds
        tau = (s_clamped - idx * h) / h
        t2 = tau * tau
        t3 = t2 * tau

        q0, q1 = self.q[idx], self.q[idx + 1]
        m0, m1 = self.m[idx] * h, self.m[idx + 1] * h

        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + tau
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2

        dh00 = (6.0 * t2 - 6.0 * tau) / h
        dh10 = (3.0 * t2 - 4.0 * tau + 1.0) / h
        dh01 = (-6.0 * t2 + 6.0 * tau) / h
        dh11 = (3.0 * t2 - 2.0 * tau) / h

        ddh00 = (12.0 * tau - 6.0) / (h * h)
        ddh10 = (6.0 * tau - 4.0) / (h * h)
        ddh01 = (-12.0 * tau + 6.0) / (h * h)
        ddh11 = (6.0 * tau - 2.0) / (h * h)

        q_val = h00 * q0 + h10 * m0 + h01 * q1 + h11 * m1
        dq_ds = dh00 * q0 + dh10 * m0 + dh01 * q1 + dh11 * m1
        ddq_ds2 = ddh00 * q0 + ddh10 * m0 + ddh01 * q1 + ddh11 * m1
        return q_val, dq_ds, ddq_ds2

    def evaluate(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if t <= 0.0:
            return self.q[0].copy(), np.zeros_like(self.q[0]), np.zeros_like(self.q[0])
        if t >= self.duration:
            return (
                self.q[-1].copy(),
                np.zeros_like(self.q[-1]),
                np.zeros_like(self.q[-1]),
            )
        dt_u = float(self.t_grid[1] - self.t_grid[0])
        idx = min(int(t / dt_u), len(self.t_grid) - 2)
        alpha = float(np.clip((t - self.t_grid[idx]) / dt_u, 0.0, 1.0))
        s = (1.0 - alpha) * self.s_grid[idx] + alpha * self.s_grid[idx + 1]
        ds_dt = (1.0 - alpha) * self.ds_grid[idx] + alpha * self.ds_grid[idx + 1]
        d2s_dt2 = (1.0 - alpha) * self.d2s_grid[idx] + alpha * self.d2s_grid[idx + 1]
        q_val, dq_ds, ddq_ds2 = self._eval_path(float(s))
        v = dq_ds * ds_dt
        a = ddq_ds2 * (ds_dt * ds_dt) + dq_ds * d2s_dt2
        return q_val, v, a

    @classmethod
    def build_timed(
        cls,
        waypoints: np.ndarray,
        *,
        limits: MotionLimits = DEFAULT_SMOOTH_LIMITS,
        cartesian_pos_dist: float = 0.0,
        cartesian_rot_dist: float = 0.0,
        min_duration: float = 0.20,
    ) -> SampledPathTrajectory:
        q = np.asarray(waypoints, dtype=np.float64)
        dummy = cls(
            q,
            np.array([0.0, 1.0]),
            np.array([0.0, 1.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
        )
        m_pts = int(np.clip(len(q) * 3, 120, 400))
        dsu = 1.0 / m_pts
        sd_max = np.empty(m_pts + 1, dtype=np.float64)
        sdd_max = np.empty(m_pts + 1, dtype=np.float64)

        sv_lin = limits.max_lin_vel / max(cartesian_pos_dist, 1e-6)
        sv_rot = limits.max_ang_vel / max(cartesian_rot_dist, 1e-6)
        sa_lin = limits.max_lin_acc / max(cartesian_pos_dist, 1e-6)

        for k in range(m_pts + 1):
            _, dq_ds, ddq_ds2 = dummy._eval_path(k / m_pts)
            adq = np.maximum(np.abs(dq_ds), 1e-6)
            ad2q = np.maximum(np.abs(ddq_ds2), 1e-6)
            sv_j = float(np.min(limits.max_vel / adq))
            sv_c = float(np.min(np.sqrt(0.82 * limits.max_acc / ad2q)))
            sd_max[k] = min(sv_j, sv_c, sv_lin, sv_rot)
            sa_j = float(np.min(0.92 * limits.max_acc / adq))
            sdd_max[k] = min(sa_j, sa_lin)

        sd = np.zeros(m_pts + 1, dtype=np.float64)
        for k in range(m_pts):
            a_loc = min(sdd_max[k], sdd_max[k + 1])
            v_next = np.sqrt(max(0.0, sd[k] * sd[k] + 2.0 * a_loc * dsu))
            sd[k + 1] = min(sd_max[k + 1], v_next)
        sd[m_pts] = 0.0
        for k in range(m_pts, 0, -1):
            a_loc = min(sdd_max[k], sdd_max[k - 1])
            v_prev = np.sqrt(max(0.0, sd[k] * sd[k] + 2.0 * a_loc * dsu))
            sd[k - 1] = min(sd[k - 1], v_prev)

        t_raw = np.zeros(m_pts + 1, dtype=np.float64)
        for k in range(m_pts):
            v_avg = 0.5 * (sd[k] + sd[k + 1])
            dt_seg = (
                (dsu / v_avg)
                if v_avg > 1e-6
                else np.sqrt(2.0 * dsu / max(sdd_max[k], 1e-4))
            )
            t_raw[k + 1] = t_raw[k] + dt_seg
        t_tot = float(max(t_raw[-1], min_duration))
        if t_raw[-1] < min_duration and t_raw[-1] > 1e-6:
            sc = min_duration / t_raw[-1]
            t_raw *= sc
            sd /= sc

        k_t = int(np.clip(np.ceil(t_tot / 0.005), 60, 1200))
        dt_u = t_tot / k_t
        t_u = np.linspace(0.0, t_tot, k_t + 1)
        v_u = np.interp(t_u, t_raw, sd)
        v_u[0] = 0.0
        v_u[-1] = 0.0

        t_jerk_ramp = float(
            np.clip(
                0.75 * limits.max_lin_acc / max(limits.max_lin_jerk, 1.0), 0.035, 0.085
            )
        )
        w_pad = int(np.clip(round(t_jerk_ramp / dt_u), 3, 25))
        cur = np.pad(v_u, (w_pad, w_pad), mode="constant")
        half = w_pad // 2
        kernel = np.ones(2 * half + 1, dtype=np.float64) / (2 * half + 1)
        for _ in range(2):
            cur = np.convolve(cur, kernel, mode="same")
            cur[0] = 0.0
            cur[-1] = 0.0

        n_tot = len(cur)
        t_grid = np.arange(n_tot, dtype=np.float64) * dt_u
        s_grid = np.zeros(n_tot, dtype=np.float64)
        s_grid[1:] = np.cumsum(0.5 * (cur[:-1] + cur[1:]) * dt_u)
        area = float(max(s_grid[-1], 1e-9))
        s_grid /= area
        ds_grid = cur / area
        s_grid[0], s_grid[-1] = 0.0, 1.0
        ds_grid[0], ds_grid[-1] = 0.0, 0.0
        d2s_grid = np.zeros(n_tot, dtype=np.float64)
        d2s_grid[1:-1] = (ds_grid[2:] - ds_grid[:-2]) / (2.0 * dt_u)

        peak_vr = 0.0
        peak_ar = 0.0
        for i in range(n_tot):
            _, dq_ds, ddq_ds2 = dummy._eval_path(float(s_grid[i]))
            v = dq_ds * ds_grid[i]
            a = ddq_ds2 * (ds_grid[i] * ds_grid[i]) + dq_ds * d2s_grid[i]
            peak_vr = max(peak_vr, float(np.max(np.abs(v) / limits.max_vel)))
            peak_ar = max(peak_ar, float(np.max(np.abs(a) / limits.max_acc)))
        sc = max(1.0, peak_vr, float(np.sqrt(peak_ar)))
        if sc > 1.001:
            t_grid *= sc
            ds_grid /= sc
            d2s_grid /= sc * sc
        return cls(q, t_grid, s_grid, ds_grid, d2s_grid)


class CartesianMotionPlanner:
    """Continuous-seed damped least-squares IK and smooth SE(3) path planner."""

    def __init__(
        self,
        model: A1DynamicsModel,
        *,
        limit_margin_rad: float = 0.02,
        min_link_z_m: float = 0.06,
        gripper_tip_offset_z_m: float = 0.06,
    ) -> None:
        self.model = model
        self.lower = model.lower_limits + limit_margin_rad
        self.upper = model.upper_limits - limit_margin_rad
        self.min_link_z_m = float(min_link_z_m)
        self.gripper_tip_offset_z_m = float(gripper_tip_offset_z_m)

    def solve_ik(
        self,
        target_xyz: Sequence[float],
        target_quat_xyzw: Sequence[float],
        seed_q: Sequence[float],
        *,
        pos_tol_m: float = 1.5e-4,
        rot_tol_rad: float = 1e-3,
        max_iters: int = 100,
        position_priority: bool = False,
    ) -> IkResult:
        """Solve 6-DOF pose IK continuously using trust-region Levenberg-Marquardt."""
        p_goal = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        r_goal = rotation_from_quaternion(target_quat_xyzw)
        q_seed = np.clip(
            np.asarray(seed_q, dtype=np.float64).reshape(self.model.dof),
            self.lower,
            self.upper,
        )
        q = q_seed.copy()
        eye6 = np.eye(6, dtype=np.float64)
        w_diag = (
            np.array([10.0, 10.0, 10.0, 0.06, 0.06, 0.06], dtype=np.float64)
            if position_priority
            else np.array([4.0, 4.0, 4.0, 1.0, 1.0, 1.0], dtype=np.float64)
        )
        r_tol = 1.30 if position_priority else rot_tol_rad
        mu = 1e-3
        min_sigma = 0.0
        pos_err = float("inf")
        rot_err = float("inf")

        for it in range(1, max_iters + 1):
            t_ee, jac = self.model.fk_and_jacobian(q)
            e_pos = p_goal - t_ee[:3, 3]
            e_rot = rotation_log(r_goal @ t_ee[:3, :3].T)
            pos_err = float(np.linalg.norm(e_pos))
            rot_err = float(np.linalg.norm(e_rot))
            min_sigma = float(np.linalg.svd(jac, compute_uv=False)[-1])

            if pos_err <= pos_tol_m and rot_err <= r_tol:
                return IkResult(
                    q=q,
                    pos_error_m=pos_err,
                    rot_error_rad=rot_err,
                    min_singular_value=min_sigma,
                    iterations=it,
                    converged=True,
                )

            ew = np.concatenate([e_pos, e_rot]) * w_diag
            cur_cost = float(np.dot(ew, ew))
            jw = jac * w_diag[:, None]
            h_mat = jw.T @ jw
            reg_seed = 1e-5 if pos_err > 0.01 else 0.0
            grad = jw.T @ ew - reg_seed * (q - q_seed)

            improved = False
            for _ in range(8):
                dq = np.linalg.solve(h_mat + (mu + reg_seed) * eye6, grad)
                max_step = float(np.max(np.abs(dq)))
                if max_step > 0.30:
                    dq *= 0.30 / max_step
                q_try = np.clip(q + dq, self.lower, self.upper)
                t_try = self.model.forward_matrix(q_try)
                e_try = (
                    np.concatenate(
                        [p_goal - t_try[:3, 3], rotation_log(r_goal @ t_try[:3, :3].T)]
                    )
                    * w_diag
                )
                if float(np.dot(e_try, e_try)) < cur_cost:
                    q = q_try
                    mu = max(1e-7, mu * 0.35)
                    improved = True
                    break
                mu = min(1e2, mu * 4.5)
            if not improved:
                break

        t_ee, jac = self.model.fk_and_jacobian(q)
        pos_err = float(np.linalg.norm(p_goal - t_ee[:3, 3]))
        rot_err = float(np.linalg.norm(rotation_log(r_goal @ t_ee[:3, :3].T)))
        min_sigma = float(np.linalg.svd(jac, compute_uv=False)[-1])
        return IkResult(
            q=q,
            pos_error_m=pos_err,
            rot_error_rad=rot_err,
            min_singular_value=min_sigma,
            iterations=max_iters,
            converged=(pos_err <= 8e-4 and (position_priority or rot_err <= 5e-3)),
        )

    def check_link_clearance(self, q: Sequence[float]) -> tuple[bool, float]:
        """Verify arm links (elbow..gripper tip) stay above min_link_z_m."""
        transforms = self.model.link_transforms(q)
        zs = [float(t[:3, 3][2]) for t in transforms[1:]]
        t_ee = transforms[-1]
        tip_world = t_ee[:3, 3] + t_ee[:3, :3] @ np.array(
            [0.0, 0.0, self.gripper_tip_offset_z_m]
        )
        zs.append(float(tip_world[2]))
        min_z = min(zs)
        return (min_z >= self.min_link_z_m), min_z

    def plan_cartesian_move(
        self,
        q_start: Sequence[float],
        target_xyz: Sequence[float],
        target_quat_xyzw: Sequence[float] | None = None,
        *,
        limits: MotionLimits = DEFAULT_SMOOTH_LIMITS,
        step_m: float = 0.005,
        step_rad: float = 0.025,
        max_step_joint_rad: float = 0.25,
        min_duration: float = 0.25,
        enforce_clearance: bool = True,
    ) -> tuple[SampledPathTrajectory, dict[str, float]]:
        """Plan a smooth straight-line SE(3) S-curve trajectory."""
        return self.plan_cartesian_waypoints(
            q_start,
            [(target_xyz, target_quat_xyzw)],
            limits=limits,
            blend_radius_m=0.0,
            step_m=step_m,
            step_rad=step_rad,
            max_step_joint_rad=max_step_joint_rad,
            min_duration=min_duration,
            enforce_clearance=enforce_clearance,
        )

    def plan_cartesian_waypoints(
        self,
        q_start: Sequence[float],
        targets: Sequence[tuple[Sequence[float], Sequence[float] | None]],
        *,
        limits: MotionLimits = DEFAULT_SMOOTH_LIMITS,
        blend_radius_m: float = 0.025,
        step_m: float = 0.005,
        step_rad: float = 0.025,
        max_step_joint_rad: float = 0.25,
        min_duration: float = 0.25,
        enforce_clearance: bool = True,
    ) -> tuple[SampledPathTrajectory, dict[str, float]]:
        """Plan one continuous C2 S-curve trajectory through SE(3) waypoints with corner blending."""
        if not targets:
            raise ValueError("At least one Cartesian target is required")

        q0 = np.asarray(q_start, dtype=np.float64).reshape(self.model.dof)
        p0, quat0 = self.model.forward_kinematics(q0)

        # Build full polyline of (xyz, quat) with consistent quaternion hemisphere
        pts = [p0.copy()]
        quats = [quat0.copy()]
        for xyz_raw, quat_raw in targets:
            p_i = np.asarray(xyz_raw, dtype=np.float64).reshape(3)
            if quat_raw is None:
                q_i = quats[-1].copy()
            else:
                q_i = np.asarray(quat_raw, dtype=np.float64).reshape(4)
                q_i = q_i / np.linalg.norm(q_i)
                if float(np.dot(quats[-1], q_i)) < 0.0:
                    q_i = -q_i
            pts.append(p_i)
            quats.append(q_i)

        # Sample polyline with optional quadratic Bezier corner blending at interior corners
        seg_lens = [
            float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)
        ]
        total_pos_dist = sum(seg_lens)
        total_rot_dist = 0.0
        for i in range(len(quats) - 1):
            r_a = rotation_from_quaternion(quats[i])
            r_b = rotation_from_quaternion(quats[i + 1])
            total_rot_dist += float(np.linalg.norm(rotation_log(r_b @ r_a.T)))

        # Compute corner trim lengths for smooth quadratic Bezier blends
        n_pts = len(pts)
        trims = [0.0] * n_pts
        if blend_radius_m > 0.0 and n_pts >= 3:
            for i in range(1, n_pts - 1):
                trims[i] = min(
                    blend_radius_m, 0.42 * seg_lens[i - 1], 0.42 * seg_lens[i]
                )

        pose_samples: list[tuple[np.ndarray, np.ndarray]] = [(pts[0], quats[0])]
        for i in range(n_pts - 1):
            p_a, p_b = pts[i], pts[i + 1]
            q_a, q_b = quats[i], quats[i + 1]
            seg_len = seg_lens[i]
            u_start = trims[i] / seg_len if seg_len > 1e-6 else 0.0
            u_end = 1.0 - (trims[i + 1] / seg_len if seg_len > 1e-6 else 0.0)

            # Linear segment between trims
            lin_len = max(0.0, (u_end - u_start) * seg_len)
            r_a = rotation_from_quaternion(q_a)
            r_b = rotation_from_quaternion(q_b)
            seg_rot = float(np.linalg.norm(rotation_log(r_b @ r_a.T)))
            n_lin = max(
                2 if n_pts > 2 else 12,
                int(np.ceil(lin_len / step_m)),
                int(np.ceil(seg_rot * max(u_end - u_start, 0.1) / step_rad)),
            )
            for k in range(1, n_lin + 1):
                u = u_start + (u_end - u_start) * (k / n_lin)
                pose_samples.append(
                    ((1.0 - u) * p_a + u * p_b, slerp_quaternion(q_a, q_b, u))
                )

            # Quadratic Bezier blend around corner i+1 if interior
            if i + 1 < n_pts - 1 and trims[i + 1] > 1e-5:
                u_in = (pts[i + 1] - pts[i]) / max(seg_lens[i], 1e-6)
                u_out = (pts[i + 2] - pts[i + 1]) / max(seg_lens[i + 1], 1e-6)
                p_a_c = pts[i + 1] - trims[i + 1] * u_in
                p_b_c = pts[i + 1] + trims[i + 1] * u_out
                t_a = (1.75 * trims[i + 1]) * u_in
                t_b = (1.75 * trims[i + 1]) * u_out
                q_prev_c = slerp_quaternion(q_a, q_b, u_end)
                u_next_start = trims[i + 1] / max(seg_lens[i + 1], 1e-6)
                q_next_c = slerp_quaternion(quats[i + 1], quats[i + 2], u_next_start)
                n_blend = max(8, int(np.ceil(2.2 * trims[i + 1] / step_m)))
                for k in range(1, n_blend + 1):
                    b = k / n_blend
                    b2 = b * b
                    b3 = b2 * b
                    b4 = b3 * b
                    b5 = b4 * b
                    h0 = 1.0 - 10.0 * b3 + 15.0 * b4 - 6.0 * b5
                    h1 = b - 6.0 * b3 + 8.0 * b4 - 3.0 * b5
                    h2 = 10.0 * b3 - 15.0 * b4 + 6.0 * b5
                    h3 = -4.0 * b3 + 7.0 * b4 - 3.0 * b5
                    pb = h0 * p_a_c + h1 * t_a + h2 * p_b_c + h3 * t_b
                    qb = slerp_quaternion(q_prev_c, q_next_c, b)
                    pose_samples.append((pb, qb))

        # Solve continuous-seed IK along all sampled SE(3) poses
        waypoints = [q0.copy()]
        q_prev = q0.copy()
        worst_pos_err = 0.0
        worst_rot_err = 0.0
        min_sigma = float("inf")
        min_z_seen = float("inf")

        for k, (p_s, quat_s) in enumerate(pose_samples[1:], start=1):
            any_strict_quat = any(qr is not None for _, qr in targets)
            res = self.solve_ik(p_s, quat_s, q_prev, position_priority=False)
            if not res.converged and not any_strict_quat:
                res = self.solve_ik(p_s, quat_s, q_prev, position_priority=True)
            if not res.converged:
                raise ValueError(
                    f"Cartesian IK failed at step {k}/{len(pose_samples) - 1}: "
                    f"pos_err={res.pos_error_m * 1000:.2f}mm, "
                    f"rot_err={np.degrees(res.rot_error_rad):.2f}deg"
                )
            step_delta = float(np.max(np.abs(res.q - q_prev)))
            if step_delta > max_step_joint_rad:
                raise ValueError(
                    f"Cartesian path branch jump at step {k}/{len(pose_samples) - 1}: "
                    f"delta={step_delta:.3f}rad > {max_step_joint_rad:.3f}rad"
                )
            ok_z, min_z = self.check_link_clearance(res.q)
            min_z_seen = min(min_z_seen, min_z)
            if enforce_clearance and not ok_z:
                raise ValueError(
                    f"Cartesian path dips below clearance at step {k}/{len(pose_samples) - 1}: "
                    f"min_z={min_z:.3f}m < {self.min_link_z_m:.3f}m"
                )
            worst_pos_err = max(worst_pos_err, res.pos_error_m)
            worst_rot_err = max(worst_rot_err, res.rot_error_rad)
            min_sigma = min(min_sigma, res.min_singular_value)
            waypoints.append(res.q.copy())
            q_prev = res.q

        traj = SampledPathTrajectory.build_timed(
            np.asarray(waypoints, dtype=np.float64),
            limits=limits,
            cartesian_pos_dist=total_pos_dist,
            cartesian_rot_dist=total_rot_dist,
            min_duration=min_duration,
        )
        stats = {
            "waypoints": float(len(waypoints)),
            "pos_dist_m": total_pos_dist,
            "rot_dist_rad": total_rot_dist,
            "duration_s": traj.duration,
            "max_ik_pos_err_mm": worst_pos_err * 1000.0,
            "max_ik_rot_err_deg": float(np.degrees(worst_rot_err)),
            "min_singular_value": min_sigma,
            "min_link_z_m": min_z_seen,
        }
        return traj, stats


class OnlineSmoothTracker:
    """Dual-mode C2 jerk-limited tracker for both point-to-point & streaming targets."""

    def __init__(
        self,
        dof: int,
        *,
        lower_limits: np.ndarray,
        upper_limits: np.ndarray,
        limits: MotionLimits = DEFAULT_SMOOTH_LIMITS,
        stream_omega_rad_s: float = 28.0,
        step_threshold_rad: float = 0.09,
    ) -> None:
        self.dof = dof
        self.lower = np.asarray(lower_limits, dtype=np.float64)
        self.upper = np.asarray(upper_limits, dtype=np.float64)
        self.limits = limits
        self.omega = float(stream_omega_rad_s)
        self.step_threshold_rad = float(step_threshold_rad)

        self.initialized = False
        self.p = np.zeros(dof, dtype=np.float64)
        self.v = np.zeros(dof, dtype=np.float64)
        self.a = np.zeros(dof, dtype=np.float64)

        self._active_traj: (
            QuinticJointTrajectory
            | SCurveJointTrajectory
            | SampledPathTrajectory
            | None
        ) = None
        self._traj_t = 0.0

        self._stream_target: np.ndarray | None = None
        self._stream_target_vel = np.zeros(dof, dtype=np.float64)
        self._last_target_time: float | None = None
        self._last_raw_target: np.ndarray | None = None

    def reset(self, q_meas: Sequence[float]) -> None:
        q = np.clip(
            np.asarray(q_meas, dtype=np.float64).reshape(self.dof),
            self.lower,
            self.upper,
        )
        self.p = q.copy()
        self.v = np.zeros(self.dof, dtype=np.float64)
        self.a = np.zeros(self.dof, dtype=np.float64)
        self._active_traj = None
        self._traj_t = 0.0
        self._stream_target = q.copy()
        self._stream_target_vel = np.zeros(self.dof, dtype=np.float64)
        self._last_raw_target = q.copy()
        self._last_target_time = None
        self.initialized = True

    def set_trajectory(
        self,
        traj: QuinticJointTrajectory | SCurveJointTrajectory | SampledPathTrajectory,
    ) -> None:
        self._active_traj = traj
        self._traj_t = 0.0
        q_end, _, _ = traj.evaluate(traj.duration)
        self._stream_target = q_end.copy()
        self._stream_target_vel = np.zeros(self.dof, dtype=np.float64)
        self._last_raw_target = q_end.copy()
        self._last_target_time = None

    def set_joint_target(self, q_goal: Sequence[float], now_s: float) -> str:
        q = np.clip(
            np.asarray(q_goal, dtype=np.float64).reshape(self.dof),
            self.lower,
            self.upper,
        )
        if not self.initialized:
            self.reset(q)
            return "init"

        prev_raw = self._last_raw_target
        prev_t = self._last_target_time
        self._last_raw_target = q.copy()
        self._last_target_time = now_s

        if prev_raw is not None and float(np.max(np.abs(q - prev_raw))) < 1e-4:
            if self._active_traj is not None:
                return "hold_traj"
            self._stream_target = q.copy()
            self._stream_target_vel *= 0.5
            return "hold_stream"

        step_from_prev = (
            float(np.max(np.abs(q - prev_raw)))
            if prev_raw is not None
            else float(np.max(np.abs(q - self.p)))
        )
        step_from_cur = float(np.max(np.abs(q - self.p)))
        dt = (now_s - prev_t) if prev_t is not None else 1.0

        if step_from_prev > self.step_threshold_rad or (
            dt > 0.25 and step_from_cur > 0.06
        ):
            traj = QuinticJointTrajectory.build(
                self.p,
                q,
                v0=self.v,
                a0=self.a,
                limits=self.limits,
                lower_limits=self.lower,
                upper_limits=self.upper,
                min_duration=0.18,
            )
            self._active_traj = traj
            self._traj_t = 0.0
            self._stream_target = q.copy()
            self._stream_target_vel = np.zeros(self.dof, dtype=np.float64)
            return (
                "scurve_step"
                if isinstance(traj, SCurveJointTrajectory)
                else "quintic_step"
            )

        self._active_traj = None
        if prev_raw is not None and 0.001 < dt < 0.2:
            raw_v = np.clip(
                (q - prev_raw) / dt, -self.limits.max_vel, self.limits.max_vel
            )
            alpha_v = min(1.0, dt / 0.035)
            self._stream_target_vel = (
                1.0 - alpha_v
            ) * self._stream_target_vel + alpha_v * raw_v
        else:
            self._stream_target_vel = np.zeros(self.dof, dtype=np.float64)
        self._stream_target = q.copy()
        return "stream"

    def step(
        self, dt: float, now_s: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.initialized:
            raise RuntimeError(
                "OnlineSmoothTracker.reset() must be called before step()"
            )
        dt = float(np.clip(dt, 1e-4, 0.02))

        if self._active_traj is not None:
            self._traj_t += dt
            p, v, a = self._active_traj.evaluate(self._traj_t)
            self.p = np.clip(p, self.lower, self.upper)
            self.v = v
            self.a = a
            if self._traj_t >= self._active_traj.duration:
                self._active_traj = None
            return self.p.copy(), self.v.copy(), self.a.copy()

        target = self.p if self._stream_target is None else self._stream_target
        if (
            self._last_target_time is not None
            and (now_s - self._last_target_time) > 0.04
        ):
            self._stream_target_vel *= np.exp(-dt / 0.03)

        w = self.omega
        e_p = target - self.p
        e_v = self._stream_target_vel - self.v
        j = (w**3) * e_p + (3.0 * w * w) * e_v - (3.0 * w) * self.a
        j = np.clip(j, -self.limits.max_jerk, self.limits.max_jerk)

        a_next = np.clip(self.a + j * dt, -self.limits.max_acc, self.limits.max_acc)
        v_next = np.clip(
            self.v + 0.5 * (self.a + a_next) * dt,
            -self.limits.max_vel,
            self.limits.max_vel,
        )
        p_next = self.p + 0.5 * (self.v + v_next) * dt

        hit_lo = p_next < self.lower
        hit_hi = p_next > self.upper
        if np.any(hit_lo | hit_hi):
            p_next = np.clip(p_next, self.lower, self.upper)
            v_next = np.where(
                (hit_lo & (v_next < 0.0)) | (hit_hi & (v_next > 0.0)), 0.0, v_next
            )
            a_next = np.where(hit_lo | hit_hi, 0.0, a_next)

        self.p, self.v, self.a = p_next, v_next, a_next
        return self.p.copy(), self.v.copy(), self.a.copy()
