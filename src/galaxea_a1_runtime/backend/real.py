"""Real backend talking exclusively to A1RuntimeService over UDS gRPC."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from embodied_ops.runtime import ArmSample, ArmSpec, RobotSnapshot
from embodied_ops.skills import CancellationToken

from galaxea_a1_runtime.configuration.system import SystemConfig
from galaxea_a1_runtime.hardware.fast_ik import FastLmIkSolver, build_fast_ik_solver

from .base import (
    A1_ARM_ID,
    A1ExecutionResult,
    a1_arm_spec,
    validate_joint_limits,
    xyzw_to_wxyz,
)

# Exact wire feature keys defined in galaxea_a1_protocol.contracts.A1_CONTROL_FEATURE_NAMES
JOINT_FEATURE_KEYS: tuple[str, ...] = (
    "joint_1_rad",
    "joint_2_rad",
    "joint_3_rad",
    "joint_4_rad",
    "joint_5_rad",
    "joint_6_rad",
)
GRIPPER_FEATURE_KEY = "gripper_normalized"
ALL_REQUIRED_FEATURES: frozenset[str] = frozenset(
    (*JOINT_FEATURE_KEYS, GRIPPER_FEATURE_KEY)
)
# Minimum-jerk quintic s(u)=10u^3-15u^4+6u^5 has peak ds/du = 1.875 at u=0.5.
_QUINTIC_PEAK_VEL_FACTOR = 1.875


class RealA1Backend:
    """Talks to ``A1RuntimeService`` over its Unix socket.

    Acquires an exclusive ``COMMAND`` lease only during motion execution and uses
    ``OBSERVE`` for read-only snapshots, matching the fail-closed ownership boundary
    defined in ``docs/SAFETY.md`` and ``galaxea_a1_protocol.client.A1RuntimeClient``.
    """

    name = "real"

    def __init__(
        self,
        system: SystemConfig,
        *,
        endpoint: str | None = None,
        client_factory: Callable[..., Any] | None = None,
        ik_solver: FastLmIkSolver | None = None,
        control_hz: float = 30.0,
        max_joint_vel_rad_s: float = 0.60,
        goal_tolerance_rad: float = 0.08,
        monotonic: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.system = system
        self.endpoint = endpoint or system.robot_service.endpoint
        self._spec = a1_arm_spec(system)
        self._ik = ik_solver if ik_solver is not None else build_fast_ik_solver(system)
        self._control_hz = float(control_hz)
        self._max_vel = float(max_joint_vel_rad_s)
        self._goal_tol_rad = float(goal_tolerance_rad)
        self._client_factory = client_factory
        self._monotonic = monotonic
        self._sleep = sleeper
        self._obs_seq = 0

    @property
    def ik_solver(self) -> FastLmIkSolver:
        return self._ik

    def arm_specs(self) -> tuple[ArmSpec, ...]:
        return (self._spec,)

    def _validate_client_manifest(self, client: Any) -> None:
        manifest = getattr(client, "manifest", None)
        if manifest is None:
            return
        obs_names = {f.name for f in getattr(manifest, "observation_features", ())}
        act_names = {f.name for f in getattr(manifest, "action_features", ())}
        if obs_names and not ALL_REQUIRED_FEATURES.issubset(obs_names):
            raise RuntimeError(
                f"A1 manifest missing required observation features: {obs_names}"
            )
        if act_names and not ALL_REQUIRED_FEATURES.issubset(act_names):
            raise RuntimeError(
                f"A1 manifest missing required action features: {act_names}"
            )

    def _open_client(self, *, command_mode: bool) -> Any:
        if self._client_factory is not None:
            client = self._client_factory(
                endpoint=self.endpoint, command_mode=command_mode
            )
            self._validate_client_manifest(client)
            return client
        from galaxea_a1_protocol.client import A1RuntimeClient
        from galaxea_a1_protocol.types import SessionMode

        mode = SessionMode.COMMAND if command_mode else SessionMode.OBSERVE
        client = A1RuntimeClient(
            endpoint=self.endpoint,
            mode=mode,
            client_name="a1-skill-backend",
            connect_timeout_s=self.system.robot_service.device_connect_timeout_s,
            rpc_timeout_s=self.system.robot_service.rpc_timeout_s,
        )
        client.connect()
        try:
            self._validate_client_manifest(client)
        except BaseException:
            self._close_client(client)
            raise
        return client

    @staticmethod
    def _close_client(client: Any) -> None:
        disconnect = getattr(client, "disconnect", None)
        if callable(disconnect):
            disconnect()
            return
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()

    @staticmethod
    def _extract_state(
        values: Mapping[str, float],
    ) -> tuple[tuple[float, ...], float | None]:
        q = tuple(float(values[name]) for name in JOINT_FEATURE_KEYS)
        grip = (
            float(values[GRIPPER_FEATURE_KEY])
            if GRIPPER_FEATURE_KEY in values
            else None
        )
        return q, grip

    def snapshot(self) -> RobotSnapshot:
        client = self._open_client(command_mode=False)
        try:
            values = client.observe()
            now = self._monotonic()
            q, grip = self._extract_state(values)
            self._obs_seq += 1
            xyz, quat_xyzw = self._ik.forward(q)
            return RobotSnapshot(
                robot_id="galaxea_a1",
                mode=self.name,
                arms={
                    A1_ARM_ID: ArmSample(
                        arm_id=A1_ARM_ID,
                        q_rad=q,
                        gripper_open_fraction=grip,
                        seq=self._obs_seq,
                        monotonic_s=now,
                        tcp_position_m=(float(xyz[0]), float(xyz[1]), float(xyz[2])),
                        tcp_quat_wxyz=xyzw_to_wxyz(quat_xyzw),
                    )
                },
                live=True,
            )
        finally:
            self._close_client(client)

    def move_joints(
        self,
        target_q_rad: Sequence[float],
        *,
        gripper_open_fraction: float | None = None,
        speed_scale: float = 0.8,
        token: CancellationToken | None = None,
    ) -> A1ExecutionResult:
        if not math.isfinite(speed_scale) or not (0.05 <= speed_scale <= 1.0):
            raise ValueError("speed_scale must be within [0.05, 1.0]")
        goal = validate_joint_limits(target_q_rad, self._spec)
        if gripper_open_fraction is not None and (
            not math.isfinite(gripper_open_fraction)
            or not (0.0 <= gripper_open_fraction <= 1.0)
        ):
            raise ValueError("gripper_open_fraction must be within [0, 1]")

        if token is not None and token.is_cancelled:
            return A1ExecutionResult(
                False, "ABORTED", 0, 1, 0.0, token.reason or "cancelled"
            )

        client = self._open_client(command_mode=True)
        try:
            if token is not None and token.is_cancelled:
                return A1ExecutionResult(
                    False, "ABORTED", 0, 1, 0.0, token.reason or "cancelled before hold"
                )
            obs = client.observe()
            start_q, start_grip = self._extract_state(obs)
            grip_start = 1.0 if start_grip is None else start_grip
            grip_goal = (
                grip_start
                if gripper_open_fraction is None
                else float(gripper_open_fraction)
            )

            # Frame 1: hold measured pose + gripper before moving (docs/SAFETY.md contract).
            hold_cmd = {
                **{k: v for k, v in zip(JOINT_FEATURE_KEYS, start_q, strict=True)},
                GRIPPER_FEATURE_KEY: grip_start,
            }
            client.command(hold_cmd)

            max_delta = max(abs(g - s) for g, s in zip(goal, start_q, strict=True))
            # Respect peak quintic velocity cap (1.875 * max_delta / duration <= max_vel * speed_scale).
            eff_vel = max(self._max_vel * speed_scale, 0.05)
            duration_s = max(0.25, (_QUINTIC_PEAK_VEL_FACTOR * max_delta) / eff_vel)
            total_steps = max(1, int(math.ceil(duration_s * self._control_hz)))
            dt = 1.0 / self._control_hz

            # Anchor motion pacing AFTER connect + initial hold so slow connect never causes a burst.
            t_motion = self._monotonic()
            next_tick = t_motion + dt

            for idx in range(1, total_steps + 1):
                if token is not None and token.is_cancelled:
                    return A1ExecutionResult(
                        ok=False,
                        reason="ABORTED",
                        executed_steps=idx - 1,
                        total_steps=total_steps,
                        duration_s=self._monotonic() - t_motion,
                        detail=token.reason or "cancelled",
                    )
                u = idx / total_steps
                s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
                q_step = tuple(
                    q0 + s * (q1 - q0) for q0, q1 in zip(start_q, goal, strict=True)
                )
                g_step = grip_start + s * (grip_goal - grip_start)
                cmd = {
                    **{k: v for k, v in zip(JOINT_FEATURE_KEYS, q_step, strict=True)},
                    GRIPPER_FEATURE_KEY: g_step,
                }
                client.command(cmd)
                now = self._monotonic()
                rem = next_tick - now
                if rem > 0.0:
                    self._sleep(rem)
                    next_tick += dt
                else:
                    # Never burst to catch up after a slow RPC; re-anchor to monotonic now.
                    next_tick = now + dt

            # Confirm measured feedback reached goal within tolerance before reporting OK.
            final_obs = client.observe()
            final_q, _ = self._extract_state(final_obs)
            final_err = max(abs(g - f) for g, f in zip(goal, final_q, strict=True))
            if final_err > self._goal_tol_rad:
                return A1ExecutionResult(
                    ok=False,
                    reason="GOAL_NOT_REACHED",
                    executed_steps=total_steps,
                    total_steps=total_steps,
                    duration_s=self._monotonic() - t_motion,
                    detail=f"max joint error {final_err:.4f} rad > tolerance {self._goal_tol_rad:.4f} rad",
                )

            return A1ExecutionResult(
                ok=True,
                reason="OK",
                executed_steps=total_steps,
                total_steps=total_steps,
                duration_s=self._monotonic() - t_motion,
                detail="trajectory complete and goal verified",
            )
        finally:
            self._close_client(client)

    def set_gripper(
        self,
        open_fraction: float,
        *,
        token: CancellationToken | None = None,
    ) -> A1ExecutionResult:
        snap = self.snapshot()
        return self.move_joints(
            snap.arm(A1_ARM_ID).q_rad,
            gripper_open_fraction=open_fraction,
            speed_scale=0.5,
            token=token,
        )

    def grasp_motion_client(self, token: CancellationToken):
        """Use the local runtime's staged control socket for continuous pick paths."""
        from galaxea_a1_runtime.kinematics.client import A1MotionClient

        if self.endpoint != self.system.robot_service.endpoint:
            raise ValueError("Grasp execution requires the local System endpoint")
        return A1MotionClient(
            config_path=self.system.path, check_cancelled=token.raise_if_cancelled
        ).connect()

    def close(self) -> None:
        """The in-process IK solver holds no external resources."""
