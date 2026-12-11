"""Single source of truth for Galaxea A1 kinematic limits and System-ID control gains.

Shared by the Python planner/fallback controller and exported into the native
500 Hz C++ controller model bundle so Python and C++ never drift.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from galaxea_a1_runtime.kinematics.dynamics import A1DynamicsModel


@dataclass(frozen=True)
class MotionLimits:
    """Per-joint and Cartesian kinematic limits for smooth trajectory generation."""

    max_vel: np.ndarray  # (6,) rad/s
    max_acc: np.ndarray  # (6,) rad/s^2
    max_jerk: np.ndarray  # (6,) rad/s^3
    max_lin_vel: float = 0.45  # m/s
    max_lin_acc: float = 1.60  # m/s^2
    max_lin_jerk: float = 10.0  # m/s^3
    max_ang_vel: float = 1.40  # rad/s
    stream_omega: float = 30.0  # rad/s max 2nd-order filter bandwidth for VLA streams

    def scaled(self, scale: float) -> MotionLimits:
        """Return a uniformly speed-scaled copy of these limits."""
        s = float(np.clip(scale, 0.15, 1.3))
        return MotionLimits(
            max_vel=self.max_vel * s,
            max_acc=self.max_acc * s,
            max_jerk=self.max_jerk * s,
            max_lin_vel=self.max_lin_vel * s,
            max_lin_acc=self.max_lin_acc * s,
            max_lin_jerk=self.max_lin_jerk * s,
            max_ang_vel=self.max_ang_vel * s,
            stream_omega=self.stream_omega,
        )


SPEED_PROFILES: dict[str, MotionLimits] = {
    "gentle": MotionLimits(
        max_vel=np.array([1.3, 1.1, 1.1, 1.8, 1.8, 2.2], dtype=np.float64),
        max_acc=np.array([3.0, 2.4, 2.4, 4.5, 4.5, 5.5], dtype=np.float64),
        max_jerk=np.array([20.0, 16.0, 16.0, 30.0, 30.0, 35.0], dtype=np.float64),
        max_lin_vel=0.28,
        max_lin_acc=1.00,
        max_lin_jerk=10.0,
        max_ang_vel=0.90,
        stream_omega=24.0,
    ),
    "normal": MotionLimits(
        max_vel=np.array([2.4, 2.0, 2.0, 3.2, 3.2, 4.0], dtype=np.float64),
        max_acc=np.array([7.0, 5.5, 5.5, 10.0, 10.0, 12.0], dtype=np.float64),
        max_jerk=np.array([50.0, 40.0, 40.0, 75.0, 75.0, 90.0], dtype=np.float64),
        max_lin_vel=0.55,
        max_lin_acc=2.40,
        max_lin_jerk=26.0,
        max_ang_vel=1.60,
        stream_omega=30.0,
    ),
    "fast": MotionLimits(
        max_vel=np.array([3.4, 2.8, 2.8, 4.5, 4.5, 5.5], dtype=np.float64),
        max_acc=np.array([11.0, 8.5, 8.5, 16.0, 16.0, 20.0], dtype=np.float64),
        max_jerk=np.array([85.0, 65.0, 65.0, 120.0, 120.0, 140.0], dtype=np.float64),
        max_lin_vel=0.85,
        max_lin_acc=4.00,
        max_lin_jerk=45.0,
        max_ang_vel=2.40,
        stream_omega=36.0,
    ),
    "teleop": MotionLimits(
        max_vel=np.array([3.2, 2.8, 2.8, 4.2, 4.2, 5.2], dtype=np.float64),
        max_acc=np.array([12.0, 10.5, 10.5, 16.0, 16.0, 20.0], dtype=np.float64),
        max_jerk=np.array([220.0, 200.0, 200.0, 280.0, 280.0, 320.0], dtype=np.float64),
        max_lin_vel=0.80,
        max_lin_acc=3.80,
        max_lin_jerk=40.0,
        max_ang_vel=2.20,
        stream_omega=24.0,
    ),
    "turbo": MotionLimits(
        max_vel=np.array([4.2, 3.4, 3.4, 5.5, 5.5, 6.5], dtype=np.float64),
        max_acc=np.array([14.5, 11.0, 11.0, 20.0, 20.0, 25.0], dtype=np.float64),
        max_jerk=np.array([120.0, 90.0, 90.0, 160.0, 160.0, 180.0], dtype=np.float64),
        max_lin_vel=1.10,
        max_lin_acc=5.50,
        max_lin_jerk=70.0,
        max_ang_vel=3.00,
        stream_omega=40.0,
    ),
}

DEFAULT_SMOOTH_LIMITS = SPEED_PROFILES["normal"]


@dataclass(frozen=True)
class A1ControlParams:
    """System-ID calibrated dynamic feedforward, MIT impedance, and DOB gains."""

    wrist_extra_payload_kg: float = 0.12
    wrist_extra_com_m: tuple[float, float, float] = (0.0, 0.0, 0.05)
    default_g2_tcp_z_m: float = 0.135

    kp_base: tuple[float, ...] = (155.0, 195.0, 155.0, 42.0, 46.0, 36.0)
    kd_base: tuple[float, ...] = (13.5, 24.5, 13.0, 2.3, 2.5, 1.4)

    coulomb_ff_nm: tuple[float, ...] = (0.52, 0.46, 0.94, 0.38, 0.17, 0.08)
    coulomb_vel_scale: float = 0.025
    viscous_ff_nms: tuple[float, ...] = (0.00, 0.13, 0.03, 0.08, 0.10, 0.02)
    rotor_inertia: tuple[float, ...] = (0.06, 0.16, 0.055, 0.004, 0.004, 0.002)

    dob_ki: tuple[float, ...] = (26.0, 38.0, 55.0, 18.0, 26.0, 12.0)
    dob_max_nm: tuple[float, ...] = (1.8, 3.5, 3.2, 0.8, 1.1, 0.6)
    dob_leak_rate: float = 0.04
    dob_deadband_rad: float = 0.0003
    dob_max_track_err_rad: float = 0.15

    max_tff_effort_fraction: float = 0.70
    nominal_posture_rad: tuple[float, ...] = (0.0, 1.50, -1.25, -1.20, 0.50, 0.0)


DEFAULT_A1_CONTROL_PARAMS = A1ControlParams()


def export_native_model_text(
    model: A1DynamicsModel,
    params: A1ControlParams = DEFAULT_A1_CONTROL_PARAMS,
) -> str:
    """Serialize URDF kinematics/inertials + calibrated control parameters for C++."""
    lines = [str(model.dof)]
    for j in model.joints:
        parts = [j.name]
        parts += [f"{v:.12g}" for v in j.origin_xyz]
        parts += [f"{v:.12g}" for v in j.origin_rot.reshape(-1)]
        parts += [f"{v:.12g}" for v in j.axis]
        parts += [
            f"{j.lower:.12g}",
            f"{j.upper:.12g}",
            f"{j.effort_limit:.12g}",
            f"{j.inertial.mass:.12g}",
        ]
        parts += [f"{v:.12g}" for v in j.inertial.com]
        parts += [f"{v:.12g}" for v in j.inertial.inertia_com.reshape(-1)]
        lines.append(" ".join(parts))

    def _vec(key: str, vals: tuple[float, ...] | np.ndarray) -> str:
        return "CTRL " + key + " " + " ".join(f"{float(v):.12g}" for v in vals)

    lines.append(_vec("kp_base", params.kp_base))
    lines.append(_vec("kd_base", params.kd_base))
    lines.append(_vec("coulomb_ff_nm", params.coulomb_ff_nm))
    lines.append(_vec("viscous_ff_nms", params.viscous_ff_nms))
    lines.append(_vec("rotor_inertia", params.rotor_inertia))
    lines.append(_vec("dob_ki", params.dob_ki))
    lines.append(_vec("dob_max_nm", params.dob_max_nm))
    lines.append(_vec("nominal_posture_rad", params.nominal_posture_rad))
    lines.append(
        "CTRL scalars "
        f"{params.coulomb_vel_scale:.12g} {params.dob_leak_rate:.12g} "
        f"{params.dob_deadband_rad:.12g} {params.dob_max_track_err_rad:.12g} "
        f"{params.max_tff_effort_fraction:.12g}"
    )

    for name, lim in SPEED_PROFILES.items():
        p_parts = ["PROFILE", name]
        p_parts += [f"{float(v):.12g}" for v in lim.max_vel]
        p_parts += [f"{float(v):.12g}" for v in lim.max_acc]
        p_parts += [f"{float(v):.12g}" for v in lim.max_jerk]
        p_parts += [
            f"{lim.max_lin_vel:.12g}",
            f"{lim.max_lin_acc:.12g}",
            f"{lim.max_lin_jerk:.12g}",
            f"{lim.max_ang_vel:.12g}",
            f"{lim.stream_omega:.12g}",
        ]
        lines.append(" ".join(p_parts))

    return "\n".join(lines) + "\n"
