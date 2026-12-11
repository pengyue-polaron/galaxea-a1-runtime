"""Real-time open-loop PWM gravity & back-EMF compensation for the 6-DOF SO-101 leader arm.

Uses Feetech STS3215 OperatingMode.PWM (mode 2, Goal_Time signed 10-bit duty)
on the three gravity-bearing pitch joints (joint1, joint2, joint4), leaving base
yaw, forearm roll, wrist roll, and gripper in High-Z zero-torque free spin.

Calibrated via 16-pose wide-workspace bidirectional load ID and per-joint back-EMF
identification:
  - joint1 (shoulder, high-ratio STS3215): K_e = 3.25 PWM/(deg/s), R^2 = 0.972
  - joint2 (elbow):                        K_e = 3.23 PWM/(deg/s), R^2 = 0.883
  - joint4 (wrist pitch):                  K_e = 3.43 PWM/(deg/s), RMSE = 4.45 PWM
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from galaxea_a1_runtime.console import info, warning

ARM_JOINTS: tuple[str, ...] = (
    "joint0",
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
)
GRAVITY_JOINTS: tuple[str, ...] = ("joint1", "joint2", "joint4")
MOTOR_WRITE_RETRIES = 5


@dataclass(frozen=True)
class So101GravityParams:
    """Calibrated wide-workspace PWM gravity model and per-joint back-EMF/friction cancellation."""

    # Shoulder pitch (joint1): Mode-0 fit scaled by 0.68 so static hold sits in the lower-middle
    # of the 1:345 gearbox hover band (zero sag mid-air, dramatically lighter downward EEF pull).
    c1: tuple[float, ...] = (-3.54, -185.91, 29.11, 146.03, -21.99, 11.87)
    # Elbow pitch (joint2): scaled by 0.78 to eliminate upward fighting when pulling EEF downward.
    c2: tuple[float, ...] = (27.11, 136.11, -25.66, -0.57)
    # Wrist pitch (joint4): scaled by 0.85.
    c4: tuple[float, ...] = (-6.74, 23.62, 0.82)

    gravity_scale: float = 1.0
    # Strictly passive back-EMF + dynamic Coulomb friction cancellation:
    # Total slope d(vel_comp)/dv = k_emf + assist_max/assist_vel_scale stays strictly below K_e
    # ([3.16, 3.17, 2.74] < [3.25, 3.23, 3.43]) at every speed -> silky motion, zero bounce.
    k_emf_pwm_per_deg_s: tuple[float, float, float] = (2.52, 2.53, 2.50)
    vel_window_s: float = 0.028
    vel_filter_tau_s: float = 0.008
    max_vel_comp_pwm: float = 360.0

    assist_pwm_max: tuple[float, float, float] = (42.0, 42.0, 16.0)
    assist_scale: float = 1.0
    assist_vel_deadband_deg_s: float = 1.6
    assist_vel_scale_deg_s: float = 66.0
    # Positive angular velocity -> aiding PWM polarity (measured -1 on all STS3215 axes)
    assist_pwm_sign: float = -1.0

    # Hardware torque cap (0.1% per count) and per-joint PWM clamps
    torque_limit_raw: int = 700
    max_pwm: tuple[int, int, int] = (620, 520, 340)

    # Smooth gravity fade-out when parked on the mechanical home rest (keeps motors cool while idle)
    rest_fade_j1_lo_deg: float = 4.0
    rest_fade_j1_hi_deg: float = 14.0
    rest_fade_j2_thresh_deg: float = -12.0


DEFAULT_SO101_GRAVITY_PARAMS = So101GravityParams()


def _canonical_deg(joint: str, deg: float) -> float:
    """Wrap angle into the physical non-crossing 360-deg window for each joint."""
    lo = {
        "joint1": -40.0,
        "joint2": -220.0,
        "joint3": -90.0,
        "joint4": -180.0,
    }.get(joint, -180.0)
    return ((deg - lo) % 360.0) + lo


def encode_sts_pwm(pwm: float) -> int:
    """Encode signed PWM (-1000..+1000) into Feetech STS3215 Goal_Time register format."""
    mag = min(1000, abs(int(round(pwm))))
    if mag == 0:
        return 0
    return (1024 | mag) if pwm < 0 else mag


def leader_gravity_enabled_from_env() -> bool:
    """Return whether SO-101 gravity compensation is enabled for teleop."""
    raw = os.environ.get("A1_LEADER_GRAVITY_COMP", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


class So101GravityCompensator:
    """Manages Mode-2 PWM gravity and back-EMF compensation on a FeetechMotorsBus."""

    def __init__(
        self,
        params: So101GravityParams = DEFAULT_SO101_GRAVITY_PARAMS,
    ) -> None:
        self.params = params
        self._bus: Any | None = None
        self._active = False
        self._q_cal: dict[str, float] = {}
        self._prev_raw: dict[str, float] = {}
        self._vel_ema: dict[str, float] = {m: 0.0 for m in GRAVITY_JOINTS}
        self._hist: dict[str, deque[tuple[float, float]]] = {
            m: deque(maxlen=32) for m in GRAVITY_JOINTS
        }
        self._last_t: float | None = None

    @property
    def active(self) -> bool:
        return self._active

    def enable(self, bus: Any) -> None:
        """Switch gravity-bearing pitch joints to Mode-2 PWM cleanly with zero angle glitch."""
        if self._active:
            return
        self._bus = bus
        # Ensure clean Mode-0 read even immediately after a previous Mode-2 process exited
        bus.disable_torque(list(ARM_JOINTS), num_retry=MOTOR_WRITE_RETRIES)
        for m in GRAVITY_JOINTS:
            bus.write(
                "Operating_Mode", m, 0, normalize=False, num_retry=MOTOR_WRITE_RETRIES
            )
        time.sleep(0.05)
        p_m0 = bus.sync_read(
            "Present_Position", list(ARM_JOINTS), num_retry=MOTOR_WRITE_RETRIES
        )
        self._q_cal = {m: _canonical_deg(m, float(p_m0[m])) for m in ARM_JOINTS}

        for m in GRAVITY_JOINTS:
            bus.write(
                "Operating_Mode", m, 2, normalize=False, num_retry=MOTOR_WRITE_RETRIES
            )
            bus.write(
                "Torque_Limit",
                m,
                self.params.torque_limit_raw,
                normalize=False,
                num_retry=MOTOR_WRITE_RETRIES,
            )
            bus.write("Goal_Time", m, 0, normalize=False, num_retry=MOTOR_WRITE_RETRIES)

        # Wait for Mode-2 register switch to settle so first teleop read has no homing-offset jump
        time.sleep(0.035)
        p_m2 = bus.sync_read(
            "Present_Position", list(ARM_JOINTS), num_retry=MOTOR_WRITE_RETRIES
        )
        self._prev_raw = {m: float(p_m2[m]) for m in ARM_JOINTS}
        now = time.monotonic()
        self._vel_ema = {m: 0.0 for m in GRAVITY_JOINTS}
        for m in GRAVITY_JOINTS:
            self._hist[m].clear()
            self._hist[m].append((now, self._q_cal[m]))
        self._last_t = now

        init_pwms = self._compute_pwm(self._q_cal, self._vel_ema)
        bus.sync_write(
            "Goal_Time",
            {m: encode_sts_pwm(init_pwms[m]) for m in GRAVITY_JOINTS},
            normalize=False,
            num_retry=MOTOR_WRITE_RETRIES,
        )
        bus.enable_torque(list(GRAVITY_JOINTS), num_retry=MOTOR_WRITE_RETRIES)
        self._active = True
        info(
            "SO-101 gravity + back-EMF compensation ACTIVE "
            f"(Mode-2 PWM on joint1/2/4, k_emf={self.params.k_emf_pwm_per_deg_s})"
        )

    def update(self, leader_action: Mapping[str, object]) -> dict[str, float]:
        """Update unwrapped calibrated angles and write 100 Hz gravity + back-EMF + assist PWM."""
        if not self._active or self._bus is None:
            return {}
        now = time.monotonic()
        dt = max(1e-3, now - self._last_t) if self._last_t is not None else 0.01
        self._last_t = now

        alpha_v = min(0.75, dt / (dt + self.params.vel_filter_tau_s))
        for m in ARM_JOINTS:
            key = f"{m}.pos"
            if key not in leader_action:
                continue
            raw_deg = float(leader_action[key])
            dq = math.remainder(raw_deg - self._prev_raw[m], 360.0)
            self._prev_raw[m] = raw_deg
            self._q_cal[m] = _canonical_deg(m, self._q_cal[m] + dq)
            if m in self._vel_ema:
                hist = self._hist[m]
                hist.append((now, self._q_cal[m]))
                # Sliding window velocity (~28 ms) cuts 1-LSB encoder quantization noise 3x
                win_target = now - self.params.vel_window_s
                while len(hist) > 2 and hist[1][0] <= win_target:
                    hist.popleft()
                t_ref, q_ref = hist[0]
                dt_win = now - t_ref
                if 1e-3 <= dt_win < 0.25:
                    v_inst = math.remainder(self._q_cal[m] - q_ref, 360.0) / dt_win
                else:
                    v_inst = 0.0
                self._vel_ema[m] = (1.0 - alpha_v) * self._vel_ema[m] + alpha_v * v_inst

        pwms = self._compute_pwm(self._q_cal, self._vel_ema)
        self._bus.sync_write(
            "Goal_Time",
            {m: encode_sts_pwm(pwms[m]) for m in GRAVITY_JOINTS},
            normalize=False,
        )
        return pwms

    def calibrated_action(
        self, leader_action: Mapping[str, object]
    ) -> dict[str, object]:
        """Return leader_action with Mode-2 gravity joints restored to calibrated Mode-0 angles."""
        calibrated = dict(leader_action)
        for m in GRAVITY_JOINTS:
            key = f"{m}.pos"
            if key in calibrated and m in self._q_cal:
                calibrated[key] = self._q_cal[m]
        return calibrated

    def disable(self) -> None:
        """Zero PWM, disable torque, and restore POSITION mode cleanly."""
        bus = self._bus
        self._active = False
        self._bus = None
        if bus is None:
            return
        for m in GRAVITY_JOINTS:
            try:
                bus.write(
                    "Goal_Time", m, 0, normalize=False, num_retry=MOTOR_WRITE_RETRIES
                )
            except Exception as exc:  # noqa: BLE001
                warning(f"SO-101 gravity cleanup Goal_Time zero failed on {m}: {exc}")
        try:
            bus.disable_torque(list(GRAVITY_JOINTS), num_retry=MOTOR_WRITE_RETRIES)
        except Exception as exc:  # noqa: BLE001
            warning(f"SO-101 gravity cleanup disable_torque failed: {exc}")
        for m in GRAVITY_JOINTS:
            try:
                bus.write(
                    "Operating_Mode",
                    m,
                    0,
                    normalize=False,
                    num_retry=MOTOR_WRITE_RETRIES,
                )
                bus.write(
                    "Torque_Limit",
                    m,
                    1000,
                    normalize=False,
                    num_retry=MOTOR_WRITE_RETRIES,
                )
            except Exception as exc:  # noqa: BLE001
                warning(f"SO-101 gravity cleanup mode restore failed on {m}: {exc}")

    def _compute_pwm(
        self,
        q_deg: Mapping[str, float],
        vel_deg_s: Mapping[str, float],
    ) -> dict[str, float]:
        p = self.params
        q1_deg = q_deg["joint1"]
        q2_deg = q_deg["joint2"]
        r1 = math.radians(q1_deg)
        r2 = math.radians(q2_deg)
        r3 = math.radians(q_deg["joint3"])
        r4 = math.radians(q_deg["joint4"])

        t12 = r1 + r2
        t124 = t12 + r4
        s1, c1 = math.sin(r1), math.cos(r1)
        s12, c12 = math.sin(t12), math.cos(t12)
        s3, c3 = math.sin(r3), math.cos(r3)
        s124, c124 = math.sin(t124), math.cos(t124)

        g1 = (
            p.c1[0] * s1
            + p.c1[1] * c1
            + p.c1[2] * s12
            + p.c1[3] * c12
            + p.c1[4] * (s3 * s124)
            + p.c1[5] * (s3 * c124)
        )
        g2 = (
            p.c2[0] * s12
            + p.c2[1] * c12
            + p.c2[2] * (s3 * s124)
            + p.c2[3] * (s3 * c124)
        )
        g4 = (
            p.c4[0] * (s3 * s124)
            + p.c4[1] * (s3 * c124)
            + p.c4[2] * (c3 * math.sin(r4))
        )

        # Safety guard: match A1 arm_joint2 full reach (-15..185 deg) with smooth fade
        # instead of a hard cliff so reaching low toward the table stays weightless.
        if q1_deg < -15.0 or q1_deg > 192.0:
            return {"joint1": 0.0, "joint2": 0.0, "joint4": 0.0}

        # Smooth rest-stand fade for gravity term only; velocity/back-EMF cancellation stays active
        # so lifting off the mechanical rest stand feels effortless.
        fade = 1.0
        if q2_deg > p.rest_fade_j2_thresh_deg and q1_deg < p.rest_fade_j1_hi_deg:
            span = max(1e-3, p.rest_fade_j1_hi_deg - p.rest_fade_j1_lo_deg)
            u = min(1.0, max(0.0, (q1_deg - p.rest_fade_j1_lo_deg) / span))
            fade = u * u * (3.0 - 2.0 * u)
        elif q1_deg > 180.0:
            u = min(1.0, max(0.0, (192.0 - q1_deg) / 12.0))
            fade = u * u * (3.0 - 2.0 * u)

        def _vel_comp(vel: float, k_emf: float, max_a: float) -> float:
            emf = p.assist_pwm_sign * k_emf * max(-160.0, min(160.0, vel))
            fric = 0.0
            if p.assist_scale > 0.0:
                av = abs(vel)
                if av > p.assist_vel_deadband_deg_s:
                    v_eff = math.copysign(av - p.assist_vel_deadband_deg_s, vel)
                    fric = (
                        p.assist_pwm_sign
                        * p.assist_scale
                        * max_a
                        * math.tanh(v_eff / p.assist_vel_scale_deg_s)
                    )
            total = emf + fric
            return max(-p.max_vel_comp_pwm, min(p.max_vel_comp_pwm, total))

        u1 = fade * p.gravity_scale * g1 + _vel_comp(
            vel_deg_s["joint1"], p.k_emf_pwm_per_deg_s[0], p.assist_pwm_max[0]
        )
        u2 = fade * p.gravity_scale * g2 + _vel_comp(
            vel_deg_s["joint2"], p.k_emf_pwm_per_deg_s[1], p.assist_pwm_max[1]
        )
        u4 = fade * p.gravity_scale * g4 + _vel_comp(
            vel_deg_s["joint4"], p.k_emf_pwm_per_deg_s[2], p.assist_pwm_max[2]
        )

        return {
            "joint1": max(-float(p.max_pwm[0]), min(float(p.max_pwm[0]), u1)),
            "joint2": max(-float(p.max_pwm[1]), min(float(p.max_pwm[1]), u2)),
            "joint4": max(-float(p.max_pwm[2]), min(float(p.max_pwm[2]), u4)),
        }


def main(argv: list[str] | None = None) -> int:
    """Standalone interactive gravity-compensation mode for testing SO-101 feel."""
    parser = argparse.ArgumentParser(
        description="Run standalone SO-101 gravity compensation"
    )
    parser.add_argument(
        "--port",
        default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A7A016967-if00",
    )
    parser.add_argument("--id", default="my_leader")
    parser.add_argument("--hz", type=float, default=200.0)
    parser.add_argument("--gravity-scale", type=float, default=1.0)
    parser.add_argument("--assist-scale", type=float, default=1.0)
    parser.add_argument(
        "--duration", type=float, default=0.0, help="0 = run until Ctrl-C"
    )
    args = parser.parse_args(argv)

    from lerobot.teleoperators.utils import make_teleoperator_from_config
    from lerobot_teleoperator_galaxea_a1_so_leader import GalaxeaA1SOLeaderConfig

    params = So101GravityParams(
        gravity_scale=args.gravity_scale,
        assist_scale=args.assist_scale,
    )
    comp = So101GravityCompensator(params)
    teleop = make_teleoperator_from_config(
        GalaxeaA1SOLeaderConfig(
            id=args.id, port=args.port, motor_write_retries=MOTOR_WRITE_RETRIES
        )
    )

    stop = False

    def _on_sig(_s: int, _f: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    teleop.connect(calibrate=False)
    try:
        comp.enable(teleop.bus)
        period = 1.0 / max(10.0, args.hz)
        t_start = time.monotonic()
        last_log = t_start
        while not stop:
            t0 = time.monotonic()
            if args.duration > 0 and (t0 - t_start) >= args.duration:
                break
            action = teleop.get_action()
            pwms = comp.update(action)
            if t0 - last_log >= 2.0:
                q = comp._q_cal
                j1, j2, j3, j4 = q["joint1"], q["joint2"], q["joint3"], q["joint4"]
                p1, p2, p4 = pwms["joint1"], pwms["joint2"], pwms["joint4"]
                info(
                    f"SO-101 grav comp | q=[j1={j1:5.1f} j2={j2:6.1f} j3={j3:5.1f} j4={j4:+5.1f}] deg | "
                    f"pwm=[j1={p1:+5.0f} j2={p2:+5.0f} j4={p4:+4.0f}]"
                )
                last_log = t0
            rem = period - (time.monotonic() - t0)
            if rem > 0:
                time.sleep(rem)
    finally:
        comp.disable()
        teleop.disconnect()
        info("SO-101 gravity compensation stopped; POSITION mode & torque=0 restored.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
