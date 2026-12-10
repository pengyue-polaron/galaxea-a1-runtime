"""Clean, fail-closed Python motion & VLA execution client for the 500 Hz A1 controller.

Provides a unified high-level interface for both general manipulation (smooth SE(3)
straight lines, G2 corner-blended waypoints, optional fingertip TCP frame, synced G2
gripper) and VLA policy pipelines (seamless C2 500 Hz action-chunk execution via
/a1_joint_trajectory with zero replan-boundary jerk).

All ROS imports are lazy so this module stays importable in ROS-free environments.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from galaxea_a1_runtime.configuration.system import SYSTEM_CONFIG, load_system_config
from galaxea_a1_runtime.kinematics.dynamics import (
    A1DynamicsModel,
    quaternion_from_rotation,
    rotation_from_quaternion,
    rotation_from_rpy,
)
from galaxea_a1_runtime.kinematics.motion import SPEED_PROFILES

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
    """Context-managed client for 500 Hz smooth A1 manipulation & VLA execution."""

    def __init__(
        self,
        *,
        repo_root: Path,
        config_path: Path | None = None,
        profile: str = "normal",
        tcp_z_m: float = DEFAULT_G2_TCP_Z_M,
        node_name: str = "a1_motion_client",
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.config_path = (
            self.repo_root / SYSTEM_CONFIG if config_path is None else Path(config_path)
        )
        self.system = load_system_config(self.config_path, repo_root=self.repo_root)
        self.profile = profile if profile in SPEED_PROFILES else "normal"
        self.tcp_z_m = float(tcp_z_m)
        self.node_name = node_name
        self.model = A1DynamicsModel.from_urdf(
            self.system.eef_ik.urdf,
            joint_names=self.system.joint_safety.names,
            lower_limits=self.system.joint_safety.lower_limits,
            upper_limits=self.system.joint_safety.upper_limits,
        )
        self._armed = False
        self._rospy: Any = None
        self._joints: Any = None
        self._staged: Any = None
        self._relay_state: list[dict[str, Any] | None] = [None]
        self._ctrl_status: list[dict[str, Any] | None] = [None]
        self._pub_j: Any = None
        self._pub_ee: Any = None
        self._pub_wps: Any = None
        self._pub_chunk: Any = None
        self._pub_grip: Any = None
        self._pub_prof: Any = None
        self._pub_en: Any = None
        self._msgs: dict[str, Any] = {}

    def connect(self) -> A1MotionClient:
        """Attach to the live ROS1 graph (relay remains LOCKED until arm())."""
        from galaxea_a1_runtime.runtime.ros1_env import configure_ros1_python

        configure_ros1_python(self.repo_root)
        import rospy
        from geometry_msgs.msg import Pose, PoseArray, PoseStamped
        from sensor_msgs.msg import JointState
        from signal_arm.msg import arm_control, gripper_position_control
        from std_msgs.msg import Bool, Float64MultiArray, String

        from galaxea_a1_runtime.runtime.ros_feedback import (
            A1JointStateCache,
            StagedCommandMonitor,
        )

        self._rospy = rospy
        self._msgs = {
            "Pose": Pose,
            "PoseArray": PoseArray,
            "PoseStamped": PoseStamped,
            "JointState": JointState,
            "gripper_position_control": gripper_position_control,
            "Bool": Bool,
            "Float64MultiArray": Float64MultiArray,
            "String": String,
        }
        if not rospy.core.is_initialized():
            rospy.init_node(self.node_name, anonymous=True, disable_signals=True)

        topics = self.system.topics
        self._joints = A1JointStateCache(self.system.joint_safety.names)
        self._staged = StagedCommandMonitor()

        def _relay_cb(msg: Any) -> None:
            try:
                self._relay_state[0] = json.loads(msg.data)
            except Exception:
                self._relay_state[0] = None

        def _stat_cb(msg: Any) -> None:
            try:
                self._ctrl_status[0] = json.loads(msg.data)
            except Exception:
                self._ctrl_status[0] = None

        rospy.Subscriber(
            topics.joint_states,
            JointState,
            self._joints.callback,
            queue_size=1,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            topics.staged_command,
            arm_control,
            self._staged.callback,
            queue_size=1,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            topics.relay_status, String, _relay_cb, queue_size=1, tcp_nodelay=True
        )
        rospy.Subscriber(
            "/a1_smooth_controller_status",
            String,
            _stat_cb,
            queue_size=1,
            tcp_nodelay=True,
        )

        self._pub_j = rospy.Publisher(topics.joint_target, JointState, queue_size=5)
        self._pub_ee = rospy.Publisher(topics.eef_target, PoseStamped, queue_size=5)
        self._pub_wps = rospy.Publisher("/a1_ee_waypoints", PoseArray, queue_size=5)
        self._pub_chunk = rospy.Publisher(
            "/a1_joint_chunk", Float64MultiArray, queue_size=5
        )
        self._pub_grip = rospy.Publisher(
            topics.gripper_target, gripper_position_control, queue_size=5
        )
        self._pub_prof = rospy.Publisher(
            "/a1_smooth_profile", String, queue_size=1, latch=True
        )
        self._pub_en = rospy.Publisher(
            topics.motion_enable, Bool, queue_size=1, latch=True
        )

        deadline = time.monotonic() + self.system.joint_safety.state_timeout_s
        while time.monotonic() < deadline:
            if self.current_joints() is not None:
                return self
            time.sleep(0.02)
        raise RuntimeError("Timed out waiting for fresh A1 joint feedback")

    def arm(self) -> None:
        """Stage current-joint hold and safely arm the fail-closed relay."""
        from galaxea_a1_runtime.runtime.ros_feedback import (
            wait_for_staged_joint_alignment,
        )

        q0 = self.current_joints()
        if q0 is None:
            raise RuntimeError("Cannot arm without fresh joint feedback")
        self.set_profile(self.profile)
        wait_for_staged_joint_alignment(
            self._staged,
            q0.tolist(),
            dof=len(self.system.joint_safety.names),
            timeout_s=10.0,
            max_age_s=self.system.relay.max_input_age_s,
            tolerance_rad=self.system.joint_safety.initial_alignment_tolerance_rad,
            is_shutdown=self._rospy.is_shutdown,
            sleep=time.sleep,
            monotonic=time.monotonic,
            refresh=lambda: self._publish_joint(q0),
        )
        self._pub_en.publish(self._msgs["Bool"](data=True))
        deadline = time.monotonic() + self.system.relay.enable_timeout_s
        while time.monotonic() < deadline:
            self._publish_joint(q0)
            if self._relay_state[0] and self._relay_state[0].get("state") == "ACTIVE":
                self._armed = True
                return
            time.sleep(0.02)
        raise RuntimeError(f"Relay did not become ACTIVE: {self._relay_state[0]}")

    def disarm(self) -> None:
        """Lock the fail-closed relay cleanly."""
        if self._pub_en is not None:
            self._pub_en.publish(self._msgs["Bool"](data=False))
            time.sleep(0.1)
        self._armed = False

    def __enter__(self) -> A1MotionClient:
        self.connect()
        self.arm()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.disarm()

    def _require_active(self) -> None:
        if (
            not self._armed
            or not self._relay_state[0]
            or self._relay_state[0].get("state") != "ACTIVE"
        ):
            raise RuntimeError(f"A1 relay is not ACTIVE: {self._relay_state[0]}")

    def _publish_joint(self, q: Sequence[float]) -> None:
        msg = self._msgs["JointState"]()
        msg.header.stamp = self._rospy.Time.now()
        msg.name = list(self.system.joint_safety.names)
        msg.position = [float(x) for x in q]
        self._pub_j.publish(msg)

    def current_joints(self) -> np.ndarray | None:
        vals = self._joints.positions(
            max_age_s=self.system.joint_safety.max_feedback_age_s
        )
        return None if vals is None else np.asarray(vals, dtype=np.float64)

    def current_pose(self, *, tcp: bool = False) -> tuple[np.ndarray, np.ndarray]:
        q = self.current_joints()
        if q is None:
            raise RuntimeError("No fresh joint feedback")
        xyz, quat = self.model.forward_kinematics(q)
        if tcp:
            xyz = flange_to_tcp_xyz(xyz, quat, self.tcp_z_m)
        return xyz, quat

    def set_profile(self, profile: str) -> None:
        if profile not in SPEED_PROFILES:
            raise ValueError(
                f"Unknown profile {profile!r}; expected one of {list(SPEED_PROFILES)}"
            )
        self.profile = profile
        self._pub_prof.publish(self._msgs["String"](data=profile))

    def set_gripper(self, norm_0_to_1: float) -> None:
        """Command G2 gripper in normalized [0=closed, 1=open] range via relay."""
        self._require_active()
        val = float(np.clip(norm_0_to_1, 0.0, 1.0))
        lo = self.system.gripper.stroke_min_mm
        hi = self.system.gripper.stroke_max_mm
        msg = self._msgs["gripper_position_control"]()
        msg.header.stamp = self._rospy.Time.now()
        msg.gripper_stroke = lo + val * (hi - lo)
        self._pub_grip.publish(msg)

    def goto_joints(
        self,
        q_goal: Sequence[float],
        *,
        profile: str | None = None,
        wait: bool = True,
        timeout_s: float = 10.0,
    ) -> None:
        """Smooth 7-segment S-curve joint move on the 500 Hz controller."""
        self._require_active()
        if profile is not None:
            self.set_profile(profile)
            time.sleep(0.02)
        goal = np.asarray(q_goal, dtype=np.float64).reshape(6)
        self._publish_joint(goal)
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
        """Smooth straight-line SE(3) move (with automatic multiseed fallback if needed)."""
        self._require_active()
        if profile is not None:
            self.set_profile(profile)
            time.sleep(0.02)
        q_rot = None
        if quat is not None:
            q_arr = np.asarray(quat, dtype=np.float64).reshape(4)
            q_rot = q_arr / np.linalg.norm(q_arr)
        elif rpy is not None:
            q_rot = quaternion_from_rotation(rotation_from_rpy(rpy))

        target_xyz = np.array([x, y, z], dtype=np.float64)
        if tcp:
            _, cur_quat = self.current_pose(tcp=False)
            ref_quat = cur_quat if q_rot is None else q_rot
            target_xyz = tcp_to_flange_xyz(target_xyz, ref_quat, self.tcp_z_m)

        msg = self._msgs["PoseStamped"]()
        msg.header.stamp = self._rospy.Time.now()
        msg.header.frame_id = "base_link"
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = [
            float(v) for v in target_xyz
        ]
        if q_rot is not None:
            (
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
                msg.pose.orientation.w,
            ) = [float(v) for v in q_rot]
        self._pub_ee.publish(msg)
        if wait:
            self.wait_settled(target_xyz=target_xyz, timeout_s=timeout_s)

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
        """Continuous G2 corner-blended SE(3) multi-point flight on 500 Hz controller."""
        self._require_active()
        if profile is not None:
            self.set_profile(profile)
            time.sleep(0.02)
        q_rot = None
        if quat is not None:
            q_arr = np.asarray(quat, dtype=np.float64).reshape(4)
            q_rot = q_arr / np.linalg.norm(q_arr)
        _, cur_quat = self.current_pose(tcp=False)
        ref_quat = cur_quat if q_rot is None else q_rot

        pa = self._msgs["PoseArray"]()
        pa.header.stamp = self._rospy.Time.now()
        pa.header.frame_id = "base_link"
        last_flange = None
        for pt in waypoints_xyz:
            xyz = np.asarray(pt, dtype=np.float64).reshape(3)
            if tcp:
                xyz = tcp_to_flange_xyz(xyz, ref_quat, self.tcp_z_m)
            last_flange = xyz
            ps = self._msgs["Pose"]()
            ps.position.x, ps.position.y, ps.position.z = [float(v) for v in xyz]
            if q_rot is not None:
                (
                    ps.orientation.x,
                    ps.orientation.y,
                    ps.orientation.z,
                    ps.orientation.w,
                ) = [float(v) for v in q_rot]
            pa.poses.append(ps)
        self._pub_wps.publish(pa)
        if wait and last_flange is not None:
            self.wait_settled(target_xyz=last_flange, timeout_s=timeout_s)

    @property
    def controller_status(self) -> dict[str, Any] | None:
        return self._ctrl_status[0]

    def stream_joints(self, q_target: Sequence[float]) -> None:
        """Stream a single VLA/policy joint target (auto-adapted 5-100 Hz cadence)."""
        self._require_active()
        goal = np.asarray(q_target, dtype=np.float64).reshape(6)
        self._publish_joint(goal)

    def fly_joint_waypoints(
        self,
        waypoints_q: Sequence[Sequence[float]],
        *,
        profile: str | None = None,
        speed_scale: float = 1.0,
        min_seg_s: float = 0.28,
        min_seg_durations_s: Sequence[float] | None = None,
        wait: bool = True,
        joint_tol_rad: float = 0.025,
        settle_hold_s: float = 0.06,
        timeout_s: float = 15.0,
    ) -> float:
        """Fly continuously through joint waypoints with zero intermediate stops.

        Uses shape-preserving PCHIP timing (respecting per-joint vel/acc limits)
        and executes the full curve on the 500 Hz C++ controller via /a1_joint_chunk
        with C2 quintic residual blending from the current motion state.
        """
        from scipy.interpolate import PchipInterpolator

        self._require_active()
        if profile is not None:
            self.set_profile(profile)
        lim = SPEED_PROFILES[self.profile].scaled(speed_scale)
        q_cur = self.current_joints()
        if q_cur is None:
            raise RuntimeError("No fresh joint feedback")

        pts = [np.asarray(w, dtype=np.float64).reshape(6) for w in waypoints_q]
        if not pts:
            return 0.0
        if float(np.max(np.abs(pts[0] - q_cur))) > 1e-3:
            pts.insert(0, q_cur.copy())
        if len(pts) < 2:
            return 0.0

        arr = np.asarray(pts, dtype=np.float64)
        seg_dts = []
        for i in range(len(arr) - 1):
            dq = np.abs(arr[i + 1] - arr[i])
            dt_v = float(np.max(1.35 * dq / np.maximum(lim.max_vel, 1e-3)))
            dt_a = float(np.max(np.sqrt(3.2 * dq / np.maximum(lim.max_acc, 1e-3))))
            floor_s = (
                float(min_seg_durations_s[i])
                if min_seg_durations_s is not None and i < len(min_seg_durations_s)
                else min_seg_s
            )
            seg_dts.append(max(floor_s, dt_v, dt_a))
        t_knots = np.r_[0.0, np.cumsum(seg_dts)]
        total_dur = float(t_knots[-1])

        spline = PchipInterpolator(t_knots, arr, axis=0)
        n_samples = max(6, int(np.ceil(total_dur / 0.025)))
        t_grid = np.linspace(0.0, total_dur, n_samples + 1)[1:]
        q_grid = spline(t_grid)
        self.execute_joint_chunk(q_grid, times_s=t_grid)

        if wait:
            # Wait cleanly until the trajectory finishes and settles at final waypoint
            time.sleep(max(0.0, total_dur - 0.10))
            self.wait_settled(
                target_q=arr[-1],
                joint_tol_rad=joint_tol_rad,
                settle_hold_s=settle_hold_s,
                timeout_s=timeout_s,
            )
        return total_dur

    def execute_joint_chunk(
        self,
        chunk_q: Sequence[Sequence[float]],
        *,
        dt: float = 1.0 / 30.0,
        times_s: Sequence[float] | None = None,
    ) -> None:
        """Send an entire VLA joint action chunk for seamless C2 500 Hz execution."""
        self._require_active()
        arr = np.asarray(chunk_q, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 6 or len(arr) == 0:
            raise ValueError(f"chunk_q must have shape (H, 6), got {arr.shape}")
        packed: list[float] = []
        for idx, row in enumerate(arr):
            t_sec = (
                float(times_s[idx]) if times_s is not None else float((idx + 1) * dt)
            )
            packed.append(max(t_sec, 0.005))
            packed.extend(float(x) for x in row)
        deadline = time.monotonic() + 0.5
        while (
            self._pub_chunk.get_num_connections() == 0 and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        msg = self._msgs["Float64MultiArray"]()
        msg.data = packed
        self._pub_chunk.publish(msg)

    def wait_settled(
        self,
        *,
        target_q: np.ndarray | None = None,
        target_xyz: np.ndarray | None = None,
        pos_tol_m: float = 0.004,
        joint_tol_rad: float = 0.015,
        settle_hold_s: float = 0.15,
        timeout_s: float = 10.0,
    ) -> None:
        """Wait until the arm reaches and settles cleanly at the target."""
        t0 = time.monotonic()
        settled_since: float | None = None
        time.sleep(0.08)
        while time.monotonic() - t0 < timeout_s:
            self._require_active()
            q = self.current_joints()
            if q is None:
                time.sleep(0.02)
                continue
            ok = False
            if target_q is not None:
                ok = float(np.max(np.abs(q - target_q))) <= joint_tol_rad
            elif target_xyz is not None:
                p, _ = self.model.forward_kinematics(q)
                ok = float(np.linalg.norm(p - target_xyz)) <= pos_tol_m
            else:
                ok = True
            if ok:
                if settled_since is None:
                    settled_since = time.monotonic()
                elif time.monotonic() - settled_since >= settle_hold_s:
                    return
            else:
                settled_since = None
            time.sleep(0.02)
        raise TimeoutError(
            f"A1 did not settle at target within {timeout_s:.1f}s (aborting next phase safely)"
        )
