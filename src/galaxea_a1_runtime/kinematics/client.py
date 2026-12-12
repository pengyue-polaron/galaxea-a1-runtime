"""Motion client for the direct A1 driver and host trajectory planner."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from galaxea_a1_runtime.configuration.base import discover_repo_root
from galaxea_a1_runtime.configuration.system import SYSTEM_CONFIG, load_system_config
from galaxea_a1_runtime.gripper import denormalize_stroke
from galaxea_a1_runtime.kinematics.dynamics import (
    A1DynamicsModel,
    quaternion_from_rotation,
    rotation_from_quaternion,
    rotation_from_rpy,
)
from galaxea_a1_runtime.kinematics.motion import (
    SPEED_PROFILES,
    CartesianMotionPlanner,
    SampledPathTrajectory,
    SCurveJointTrajectory,
)
from galaxea_a1_runtime.runtime.a1_client import A1Client
from galaxea_a1_runtime.runtime.telemetry_ipc import TelemetryIpcClient, joint_positions

# Default G2 fingertip center offset along arm_seg6 +Z axis (meters).
DEFAULT_G2_TCP_Z_M = 0.135


def tcp_to_flange_xyz(
    tcp_xyz: Sequence[float],
    quat_xyzw: Sequence[float],
    tcp_z_m: float = DEFAULT_G2_TCP_Z_M,
) -> np.ndarray:
    """Convert fingertip TCP target xyz to arm_seg6 flange xyz for a given orientation."""
    rot = rotation_from_quaternion(quat_xyzw)
    return np.asarray(tcp_xyz, dtype=np.float64).reshape(3) - rot @ np.array(
        [0.0, 0.0, float(tcp_z_m)], dtype=np.float64
    )


def flange_to_tcp_xyz(
    flange_xyz: Sequence[float],
    quat_xyzw: Sequence[float],
    tcp_z_m: float = DEFAULT_G2_TCP_Z_M,
) -> np.ndarray:
    """Convert arm_seg6 flange xyz to fingertip TCP xyz."""
    rot = rotation_from_quaternion(quat_xyzw)
    return np.asarray(flange_xyz, dtype=np.float64).reshape(3) + rot @ np.array(
        [0.0, 0.0, float(tcp_z_m)], dtype=np.float64
    )


class A1MotionClient:
    """Keep one armed session while streaming joint targets to the 500 Hz runtime."""

    def __init__(
        self,
        *,
        repo_root: Path | None = None,
        config_path: Path | None = None,
        profile: str = "normal",
        tcp_z_m: float = DEFAULT_G2_TCP_Z_M,
        check_cancelled: Callable[[], None] | None = None,
    ) -> None:
        self.repo_root = discover_repo_root(
            (repo_root or config_path or Path.cwd()).expanduser().resolve()
        )
        self.system = load_system_config(
            config_path or self.repo_root / SYSTEM_CONFIG, repo_root=self.repo_root
        )
        if profile not in SPEED_PROFILES:
            raise ValueError(f"Unknown A1 speed profile {profile!r}")
        self.profile = profile
        self._check_cancelled = check_cancelled
        self.tcp_z_m = float(tcp_z_m)
        joints = self.system.joint_safety
        self.model = A1DynamicsModel.from_urdf(
            self.system.eef_ik.urdf,
            joint_names=joints.names,
            lower_limits=joints.lower_limits,
            upper_limits=joints.upper_limits,
        )
        self.telemetry = TelemetryIpcClient()
        self._client = A1Client()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._staged = False
        self._failure: Exception | None = None
        self._target: np.ndarray | None = None
        self._gripper_mm: float | None = None
        self._trajectory: Callable[[float], np.ndarray] | None = None
        self._updated_at = 0.0
        self._period = min(
            0.02,
            self.system.relay.max_input_age_s / 2,
            self.system.robot_service.lease_timeout_s / 2,
        )

    def connect(self) -> A1MotionClient:
        """Wait for fresh measured joint feedback without acquiring a lease."""
        deadline = time.monotonic() + self.system.joint_safety.state_timeout_s
        while time.monotonic() < deadline:
            if self._check_cancelled:
                self._check_cancelled()
            if self.current_joints() is not None:
                return self
            time.sleep(self._period)
        raise RuntimeError("Timed out waiting for fresh A1 joint feedback")

    def arm(self, *, idle_timeout_s: float | None = None) -> None:
        """Stage the measured hold, arm, and maintain the command lease."""
        if self._staged:
            raise RuntimeError("A1 motion session already owns a command lease")
        status = self._client.status()
        if status["relay_state"] != "LOCKED" or status["readonly"]:
            raise RuntimeError("A1 motion requires a writable LOCKED runtime")
        target = self._validate_joints(self._measured_joints())
        if self._check_cancelled:
            self._check_cancelled()
        self._client.command(target.tolist())
        self._staged = True
        try:
            self._client.set_profile(self.profile)
            if self._check_cancelled:
                self._check_cancelled()
            status = self._client.arm(True)
            deadline = time.monotonic() + self.system.relay.enable_timeout_s
            while status["relay_state"] == "ARMING" and time.monotonic() < deadline:
                time.sleep(self._period)
                if self._check_cancelled:
                    self._check_cancelled()
                status = self._client.command(target.tolist())
            self._check_active(status)
            self._stop.clear()
            self._failure = None
            self._target = target
            self._trajectory = None
            self._gripper_mm = None
            self._updated_at = time.monotonic()
            self._thread = threading.Thread(
                target=self._refresh, args=(idle_timeout_s,), name="a1-motion-lease"
            )
            self._thread.start()
        except BaseException:
            self.disarm()
            raise

    def _refresh(self, idle_timeout_s: float | None) -> None:
        try:
            while not self._stop.wait(self._period):
                with self._lock:
                    now = time.monotonic()
                    if (
                        idle_timeout_s is not None
                        and now - self._updated_at > idle_timeout_s
                    ):
                        self._client.arm(False)
                        self._staged = False
                        raise RuntimeError("A1 motion command owner timed out")
                    if self._trajectory is not None:
                        self._target = self._validate_joints(self._trajectory(now))
                    self._send_target()
        except Exception as exc:
            self._failure = exc

    def disarm(self) -> None:
        """Stop target refresh and release this session's relay."""
        self._stop.set()
        if self._thread is not None:
            if self._thread.ident is not None:
                self._thread.join()
            self._thread = None
        if self._staged:
            self._client.arm(False)
            self._staged = False

    def __enter__(self) -> A1MotionClient:
        self.connect()
        self.arm()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.disarm()

    def require_active(self) -> None:
        if self._check_cancelled:
            self._check_cancelled()
        if self._failure is not None:
            raise RuntimeError(
                f"A1 motion session stopped: {self._failure}"
            ) from self._failure
        if not self._staged:
            raise RuntimeError("A1 motion session is not armed")

    @staticmethod
    def _check_active(status: dict[str, Any]) -> None:
        if status["relay_state"] != "ACTIVE":
            raise RuntimeError(f"A1 relay is {status['relay_state']}")

    def _send_target(self) -> None:
        self.require_active()
        assert self._target is not None
        try:
            self._check_active(
                self._client.command(self._target.tolist(), self._gripper_mm)
            )
        except Exception as exc:
            self._failure = exc
            self._stop.set()
            raise

    def _validate_joints(self, values: Sequence[float]) -> np.ndarray:
        joints = np.asarray(values, dtype=np.float64)
        safety = self.system.joint_safety
        if (
            joints.shape != (len(safety.names),)
            or not np.isfinite(joints).all()
            or np.any(joints < safety.lower_limits)
            or np.any(joints > safety.upper_limits)
        ):
            raise ValueError("Invalid or out-of-limit A1 joint target")
        return joints

    def current_joints(self) -> np.ndarray | None:
        values = joint_positions(
            self.telemetry.poll(),
            self.system.joint_safety.names,
            max_age_s=self.system.joint_safety.max_feedback_age_s,
        )
        return None if values is None else np.asarray(values, dtype=np.float64)

    def _measured_joints(self) -> np.ndarray:
        joints = self.current_joints()
        if joints is None:
            raise RuntimeError("No fresh A1 joint feedback")
        return joints

    def current_pose(self, *, tcp: bool = False) -> tuple[np.ndarray, np.ndarray]:
        xyz, quat = self.model.forward_kinematics(self._measured_joints())
        if tcp:
            xyz = flange_to_tcp_xyz(xyz, quat, self.tcp_z_m)
        return xyz, quat

    @property
    def controller_status(self) -> dict[str, Any]:
        return self._client.status()

    def set_profile(self, profile: str) -> None:
        if profile not in SPEED_PROFILES:
            raise ValueError(f"Unknown A1 speed profile {profile!r}")
        self.require_active()
        with self._lock:
            self._check_active(self._client.set_profile(profile))
            self.profile = profile

    def set_gripper(self, norm_0_to_1: float) -> None:
        stroke = self.system.gripper
        gripper_mm = denormalize_stroke(
            norm_0_to_1,
            stroke_min_mm=stroke.stroke_min_mm,
            stroke_max_mm=stroke.stroke_max_mm,
        )
        with self._lock:
            self.require_active()
            self._gripper_mm = gripper_mm
            self._updated_at = time.monotonic()
            self._send_target()

    def stream_joints(self, q_target: Sequence[float]) -> None:
        """Replace the active joint target and maintain it between updates."""
        target = self._validate_joints(q_target).copy()
        with self._lock:
            self.require_active()
            self._trajectory = None
            self._target = target
            self._updated_at = time.monotonic()
            self._send_target()

    def goto_joints(
        self,
        q_goal: Sequence[float],
        *,
        profile: str | None = None,
        wait: bool = True,
        timeout_s: float = 10.0,
    ) -> None:
        """Send a joint goal to the runtime's smooth joint controller."""
        if profile is not None:
            self.set_profile(profile)
        goal = self._validate_joints(q_goal)
        self.stream_joints(goal)
        if wait:
            self.wait_settled(target_q=goal, timeout_s=timeout_s)

    def goto_xyz(
        self,
        x: float,
        y: float,
        z: float,
        *,
        quat: Sequence[float] | None = None,
        rpy: Sequence[float] | None = None,
        profile: str | None = None,
        tcp: bool = False,
        wait: bool = True,
        timeout_s: float = 10.0,
    ) -> None:
        """Plan and stream a straight Cartesian approach from measured joints."""
        if rpy is not None:
            if quat is not None:
                raise ValueError("Specify one Cartesian target orientation")
            quat = quaternion_from_rotation(rotation_from_rpy(rpy))
        self.goto_waypoints(
            [(x, y, z)],
            quat=quat,
            profile=profile,
            tcp=tcp,
            wait=wait,
            timeout_s=timeout_s,
        )

    def goto_waypoints(
        self,
        waypoints_xyz: Sequence[Sequence[float]],
        *,
        quat: Sequence[float] | None = None,
        profile: str | None = None,
        tcp: bool = False,
        wait: bool = True,
        timeout_s: float = 15.0,
    ) -> None:
        """Plan continuous Cartesian waypoints and stream their joint trajectory."""
        self.require_active()
        if profile is not None:
            self.set_profile(profile)
        orientation = None
        if quat is not None:
            orientation = np.asarray(quat, dtype=np.float64).reshape(4)
            norm = float(np.linalg.norm(orientation))
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("Target quaternion must be finite and nonzero")
            orientation = orientation / norm
        start = self._measured_joints()
        self.stream_joints(start)
        _, measured_orientation = self.model.forward_kinematics(start)
        ref = measured_orientation if orientation is None else orientation
        waypoints = [
            np.asarray(point, dtype=np.float64).reshape(3) for point in waypoints_xyz
        ]
        if tcp:
            waypoints = [
                tcp_to_flange_xyz(point, ref, self.tcp_z_m) for point in waypoints
            ]
        if not waypoints or not np.isfinite(waypoints).all():
            raise ValueError("Cartesian waypoints must contain finite positions")
        trajectory, _ = CartesianMotionPlanner(self.model).plan_cartesian_waypoints(
            start,
            [(point, orientation) for point in waypoints],
            limits=SPEED_PROFILES[self.profile],
        )
        self.follow_trajectory(trajectory, wait=wait, timeout_s=timeout_s)

    def follow_trajectory(
        self,
        trajectory: SampledPathTrajectory | SCurveJointTrajectory,
        *,
        wait: bool = True,
        timeout_s: float = 10.0,
    ) -> None:
        """Stream a planned joint trajectory from an aligned measured start."""
        start, _, _ = trajectory.evaluate(0.0)
        goal, _, _ = trajectory.evaluate(trajectory.duration)
        self._validate_joints(goal)
        if (
            np.max(np.abs(self._measured_joints() - start))
            > self.system.joint_safety.initial_alignment_tolerance_rad
        ):
            raise RuntimeError("A1 feedback changed since trajectory planning")
        self._start_trajectory(lambda elapsed: trajectory.evaluate(elapsed)[0])
        if wait:
            self.wait_settled(
                target_q=goal,
                min_wait_s=trajectory.duration,
                timeout_s=trajectory.duration + timeout_s,
            )

    def _start_trajectory(self, evaluate: Callable[[float], np.ndarray]) -> None:
        with self._lock:
            self.require_active()
            began = time.monotonic()
            self._updated_at = began
            self._trajectory = lambda now: evaluate(now - began)

    def execute_joint_chunk(
        self, timestamps_s: Sequence[float], joint_positions: Sequence[Sequence[float]]
    ) -> None:
        """Stream a timestamped joint chunk with timestamps relative to this call."""
        times = np.asarray(timestamps_s, dtype=np.float64)
        points = [self._validate_joints(point) for point in joint_positions]
        if (
            times.shape != (len(points),)
            or len(points) == 0
            or not np.isfinite(times).all()
            or times[0] < 0.0
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError(
                "Joint chunk needs one increasing nonnegative time per target"
            )
        if times[0] > 0:
            points.insert(0, self._measured_joints())
            times = np.r_[0.0, times]
        if len(points) == 1:
            self.stream_joints(points[0])
            return
        channels = np.asarray(points).T
        self._start_trajectory(
            lambda elapsed: np.asarray(
                [np.interp(elapsed, times, channel) for channel in channels]
            )
        )

    def wait_settled(
        self,
        *,
        target_q: np.ndarray | None = None,
        target_xyz: np.ndarray | None = None,
        pos_tol_m: float = 0.004,
        joint_tol_rad: float = 0.015,
        settle_hold_s: float = 0.15,
        min_wait_s: float = 0.0,
        timeout_s: float = 10.0,
    ) -> None:
        """Wait for measured arrival and a continuous settle window."""
        began = time.monotonic()
        settled_since = None
        while time.monotonic() - began < timeout_s:
            self.require_active()
            q = self.current_joints()
            now = time.monotonic()
            settled = q is not None and now - began >= min_wait_s
            if settled and target_q is not None:
                settled = float(np.max(np.abs(q - target_q))) <= joint_tol_rad
            if settled and target_xyz is not None:
                xyz, _ = self.model.forward_kinematics(q)
                settled = float(np.linalg.norm(xyz - target_xyz)) <= pos_tol_m
            if not settled:
                settled_since = None
            elif settled_since is None:
                settled_since = now
            elif now - settled_since >= settle_hold_s:
                return
            time.sleep(self._period)
        raise TimeoutError(f"A1 did not settle at target within {timeout_s:.1f}s")
