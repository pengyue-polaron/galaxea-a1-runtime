#!/usr/bin/env python3.12
# ruff: noqa: E402
"""Open-source Python fallback for the smooth C2 S-curve/TOPP MIT + SE(3) controller.

Synced with the 500 Hz C++ controller (scripts/runtime/native/a1_smooth_controller.cpp)
and System-ID calibrated dynamics/friction parameters. Publishes ONLY to the staged
topic consumed by safe_arm_command_relay.py.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from galaxea_a1_runtime.runtime.ros1_env import configure_ros1_python

configure_ros1_python(ROOT)

import rospy
from geometry_msgs.msg import PoseArray, PoseStamped
from sensor_msgs.msg import JointState
from signal_arm.msg import arm_control
from std_msgs.msg import String

from galaxea_a1_runtime.configuration.system import SYSTEM_CONFIG, load_system_config
from galaxea_a1_runtime.console import ArgumentParser
from galaxea_a1_runtime.constants import ARM_JOINT_COUNT, JOINT_TRACKER_NODE_NAME
from galaxea_a1_runtime.kinematics.control_params import (
    DEFAULT_A1_CONTROL_PARAMS as _CTRL,
    SPEED_PROFILES,
)
from galaxea_a1_runtime.kinematics.dynamics import A1DynamicsModel
from galaxea_a1_runtime.kinematics.motion import (
    CartesianMotionPlanner,
    OnlineSmoothTracker,
)
from galaxea_a1_runtime.runtime.ros_feedback import ordered_joint_positions

CONTROL_RATE_HZ = 250.0
EE_POSE_RATE_HZ = 100.0
STATUS_RATE_HZ = 5.0

MIT_KP_BASE = np.asarray(_CTRL.kp_base, dtype=np.float64)
MIT_KD_BASE = np.asarray(_CTRL.kd_base, dtype=np.float64)
COULOMB_FF_NM = np.asarray(_CTRL.coulomb_ff_nm, dtype=np.float64)
COULOMB_VEL_SCALE = _CTRL.coulomb_vel_scale
VISCOUS_FF_NMS = np.asarray(_CTRL.viscous_ff_nms, dtype=np.float64)
ROTOR_INERTIA = np.asarray(_CTRL.rotor_inertia, dtype=np.float64)
DOB_KI = np.asarray(_CTRL.dob_ki, dtype=np.float64)
DOB_MAX_NM = np.asarray(_CTRL.dob_max_nm, dtype=np.float64)
DOB_LEAK_RATE = _CTRL.dob_leak_rate
DOB_DEADBAND_RAD = _CTRL.dob_deadband_rad
DOB_MAX_TRACK_ERR_RAD = _CTRL.dob_max_track_err_rad
WRIST_EXTRA_PAYLOAD_KG = _CTRL.wrist_extra_payload_kg
WRIST_EXTRA_COM_M = _CTRL.wrist_extra_com_m
MAX_TFF_EFFORT_FRACTION = _CTRL.max_tff_effort_fraction


class SmoothJointController:
    """250 Hz Python fallback C2 S-curve/TOPP MIT + SE(3) controller."""

    def __init__(
        self,
        *,
        urdf_path: Path,
        joint_names: tuple[str, ...],
        lower_limits: tuple[float, ...],
        upper_limits: tuple[float, ...],
        joint_states_topic: str,
        joint_target_topic: str,
        ee_target_topic: str,
        staged_command_topic: str,
        ee_pose_topic: str,
        relay_status_topic: str,
        profile: str = "normal",
        min_link_z_m: float = 0.06,
    ) -> None:
        self.joint_names = joint_names
        self.dof = len(joint_names)
        if self.dof != ARM_JOINT_COUNT:
            raise ValueError(f"Expected {ARM_JOINT_COUNT} arm joints, got {self.dof}")

        self.model = A1DynamicsModel.from_urdf(
            urdf_path,
            joint_names=joint_names,
            lower_limits=lower_limits,
            upper_limits=upper_limits,
            extra_tip_payload_kg=WRIST_EXTRA_PAYLOAD_KG,
            extra_tip_com_m=WRIST_EXTRA_COM_M,
        )
        self.planner = CartesianMotionPlanner(
            self.model,
            limit_margin_rad=0.02,
            min_link_z_m=min_link_z_m,
        )
        self.profile = profile if profile in SPEED_PROFILES else "normal"
        self.limits = SPEED_PROFILES[self.profile]
        self.kp_base = MIT_KP_BASE.copy()
        self.kd_base = MIT_KD_BASE.copy()
        self.kp_cur = self.kp_base.copy()
        self.kd_cur = self.kd_base.copy()
        self.max_tff = MAX_TFF_EFFORT_FRACTION * self.model.effort_limits

        q_nom = np.array([0.0, 1.50, -1.25, -1.20, 0.50, 0.0], dtype=np.float64)
        self.m_diag_nom = np.maximum(self._mass_diag(q_nom) + ROTOR_INERTIA, 1e-3)

        self.tracker = OnlineSmoothTracker(
            self.dof,
            lower_limits=self.model.lower_limits,
            upper_limits=self.model.upper_limits,
            limits=self.limits,
            stream_omega_rad_s=28.0 if self.profile != "gentle" else 22.0,
        )

        self.lock = threading.Lock()
        self.q_meas: np.ndarray | None = None
        self.meas_time = 0.0
        self.relay_active = False
        self.has_target_ever = False
        self.tau_dob = np.zeros(self.dof, dtype=np.float64)
        self.last_mode = "idle"
        self.last_ee_event = ""

        self.cmd_pub = rospy.Publisher(staged_command_topic, arm_control, queue_size=1)
        self.ee_pub = rospy.Publisher(ee_pose_topic, PoseStamped, queue_size=1)
        self.status_pub = rospy.Publisher(
            "/a1_smooth_controller_status", String, queue_size=1, latch=True
        )

        rospy.Subscriber(
            joint_states_topic,
            JointState,
            self._joint_cb,
            queue_size=1,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            joint_target_topic,
            JointState,
            self._target_cb,
            queue_size=5,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            ee_target_topic,
            PoseStamped,
            self._ee_target_cb,
            queue_size=5,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            "/a1_ee_waypoints",
            PoseArray,
            self._ee_waypoints_cb,
            queue_size=5,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            relay_status_topic, String, self._relay_cb, queue_size=1, tcp_nodelay=True
        )
        rospy.Subscriber(
            "/a1_smooth_profile",
            String,
            self._profile_cb,
            queue_size=1,
            tcp_nodelay=True,
        )

    def _mass_diag(self, q: np.ndarray) -> np.ndarray:
        g0 = self.model.rnea(q, None, None)
        diag = np.zeros(self.dof, dtype=np.float64)
        zeros = np.zeros(self.dof, dtype=np.float64)
        for i in range(self.dof):
            ei = np.zeros(self.dof, dtype=np.float64)
            ei[i] = 1.0
            diag[i] = (self.model.rnea(q, zeros, ei) - g0)[i]
        return diag

    def _profile_cb(self, msg: String) -> None:
        if msg.data in SPEED_PROFILES:
            with self.lock:
                self.profile = msg.data
                self.limits = SPEED_PROFILES[msg.data]
                self.tracker.limits = self.limits
            rospy.loginfo("Switched smooth speed profile to: %s", msg.data)

    def _relay_cb(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
            active = payload.get("state") == "ACTIVE"
        except Exception:
            active = False
        with self.lock:
            was_active = self.relay_active
            self.relay_active = active
            if was_active and not active and self.q_meas is not None:
                self.tau_dob[:] = 0.0
                self.tracker.reset(self.q_meas)
                self.last_mode = "reanchored_on_lock"

    def _joint_cb(self, msg: JointState) -> None:
        try:
            q = np.asarray(
                ordered_joint_positions(
                    msg, self.joint_names, label="smooth controller joint feedback"
                ),
                dtype=np.float64,
            )
        except Exception as exc:
            rospy.logwarn_throttle(2.0, "Invalid joint feedback: %s", exc)
            return
        now = time.monotonic()
        with self.lock:
            self.q_meas = q
            self.meas_time = now
            if not self.tracker.initialized:
                self.tracker.reset(q)

    def _target_cb(self, msg: JointState) -> None:
        try:
            q_goal = np.asarray(
                ordered_joint_positions(
                    msg, self.joint_names, label="joint target", allow_unnamed=True
                ),
                dtype=np.float64,
            )
        except Exception as exc:
            rospy.logwarn_throttle(1.0, "Rejected joint target: %s", exc)
            return
        if not np.all(np.isfinite(q_goal)):
            return
        now = time.monotonic()
        with self.lock:
            if self.q_meas is None:
                return
            self.has_target_ever = True
            if not self.relay_active:
                if float(np.max(np.abs(q_goal - self.q_meas))) <= 0.10:
                    self.tracker.reset(q_goal)
                    self.last_mode = "staged_hold"
                else:
                    self.tracker.reset(self.q_meas)
                    self.last_mode = "locked_hold_current"
                return
            self.last_mode = self.tracker.set_joint_target(q_goal, now)

    def _plan_cartesian(
        self,
        targets: list[tuple[np.ndarray, np.ndarray | None]],
        blend_r: float,
        mode_label: str,
    ) -> None:
        with self.lock:
            if (
                self.q_meas is None
                or not self.tracker.initialized
                or not self.relay_active
            ):
                self.last_ee_event = "ignored_while_locked"
                return
            q_start = self.tracker.p.copy()
            limits = self.limits
        try:
            traj, stats = self.planner.plan_cartesian_waypoints(
                q_start, targets, limits=limits, blend_radius_m=blend_r
            )
        except Exception as exc:
            with self.lock:
                self.last_ee_event = f"rejected: {exc}"
            rospy.logerr("Smooth Cartesian plan rejected: %s", exc)
            return
        with self.lock:
            self.has_target_ever = True
            self.tracker.set_trajectory(traj)
            self.last_mode = mode_label
            self.last_ee_event = (
                f"ok wps={len(targets)} dist={stats['pos_dist_m'] * 1000:.1f}mm "
                f"dur={stats['duration_s']:.2f}s "
                f"ik_err={stats['max_ik_pos_err_mm']:.2f}mm "
                f"min_z={stats['min_link_z_m']:.3f}m"
            )
        rospy.loginfo("Planned smooth SE(3) (%s): %s", mode_label, self.last_ee_event)

    def _ee_target_cb(self, msg: PoseStamped) -> None:
        p, o = msg.pose.position, msg.pose.orientation
        xyz = np.array([p.x, p.y, p.z], dtype=np.float64)
        quat = np.array([o.x, o.y, o.z, o.w], dtype=np.float64)
        if not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(quat)):
            return
        q_norm = float(np.linalg.norm(quat))
        self._plan_cartesian(
            [(xyz, None if q_norm < 1e-3 else quat / q_norm)], 0.0, "cartesian_se3"
        )

    def _ee_waypoints_cb(self, msg: PoseArray) -> None:
        if not msg.poses:
            return
        targets: list[tuple[np.ndarray, np.ndarray | None]] = []
        for pose in msg.poses:
            p, o = pose.position, pose.orientation
            xyz = np.array([p.x, p.y, p.z], dtype=np.float64)
            quat = np.array([o.x, o.y, o.z, o.w], dtype=np.float64)
            if not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(quat)):
                return
            q_norm = float(np.linalg.norm(quat))
            targets.append((xyz, None if q_norm < 1e-3 else quat / q_norm))
        self._plan_cartesian(targets, 0.025, "cartesian_blend")

    def run(self) -> None:
        ee_period = 1.0 / EE_POSE_RATE_HZ
        status_period = 1.0 / STATUS_RATE_HZ
        last_tick = time.monotonic()
        last_ee_pub = 0.0
        last_status_pub = 0.0
        tick_count = 0
        rate = rospy.Rate(CONTROL_RATE_HZ)

        rospy.loginfo(
            "A1 Python fallback smooth controller started (profile=%s, rate=%.0fHz)",
            self.profile,
            CONTROL_RATE_HZ,
        )

        while not rospy.is_shutdown():
            now = time.monotonic()
            dt = float(np.clip(now - last_tick, 1e-4, 0.02))
            last_tick = now

            with self.lock:
                q_meas = None if self.q_meas is None else self.q_meas.copy()
                meas_age = now - self.meas_time
                relay_active = self.relay_active
                has_target = self.has_target_ever
                prof_str = self.profile

                if q_meas is None or meas_age > 0.25:
                    self.tau_dob[:] = 0.0
                    p_des = None
                else:
                    if not relay_active:
                        self.tau_dob[:] = 0.0
                        if not has_target:
                            self.tracker.reset(q_meas)
                        p_des = self.tracker.p.copy()
                        v_des = np.zeros(self.dof, dtype=np.float64)
                        a_des = np.zeros(self.dof, dtype=np.float64)
                    else:
                        p_des, v_des, a_des = self.tracker.step(dt, now)
                        err = p_des - q_meas
                        if float(np.max(np.abs(err))) < DOB_MAX_TRACK_ERR_RAD:
                            err_db = np.where(
                                np.abs(err) > DOB_DEADBAND_RAD,
                                err - np.sign(err) * DOB_DEADBAND_RAD,
                                0.0,
                            )
                            self.tau_dob += (
                                DOB_KI * err_db - DOB_LEAK_RATE * self.tau_dob
                            ) * dt
                            self.tau_dob = np.clip(
                                self.tau_dob, -DOB_MAX_NM, DOB_MAX_NM
                            )
                        else:
                            self.tau_dob *= np.exp(-dt / 0.15)
                    tau_dob = self.tau_dob.copy()
                    mode_str = self.last_mode
                    ee_event = self.last_ee_event

            if q_meas is not None and p_des is not None:
                if now - last_ee_pub >= ee_period:
                    xyz, quat = self.model.forward_kinematics(q_meas)
                    ee_msg = PoseStamped()
                    ee_msg.header.stamp = rospy.Time.now()
                    ee_msg.header.frame_id = self.model.base_link
                    ee_msg.pose.position.x = float(xyz[0])
                    ee_msg.pose.position.y = float(xyz[1])
                    ee_msg.pose.position.z = float(xyz[2])
                    ee_msg.pose.orientation.x = float(quat[0])
                    ee_msg.pose.orientation.y = float(quat[1])
                    ee_msg.pose.orientation.z = float(quat[2])
                    ee_msg.pose.orientation.w = float(quat[3])
                    self.ee_pub.publish(ee_msg)
                    last_ee_pub = now

                if has_target:
                    tau_rnea = self.model.rnea(p_des, v_des, a_des)
                    tau_fric = (
                        COULOMB_FF_NM * np.tanh(v_des / COULOMB_VEL_SCALE)
                        + VISCOUS_FF_NMS * v_des
                        + ROTOR_INERTIA * a_des
                    )
                    t_ff = np.clip(
                        tau_rnea + tau_fric + tau_dob,
                        -self.max_tff,
                        self.max_tff,
                    )
                    if (tick_count % 10) == 0:
                        m_diag = np.maximum(
                            self._mass_diag(p_des) + ROTOR_INERTIA, 1e-3
                        )
                        ratio = np.clip(m_diag / self.m_diag_nom, 0.72, 1.35)
                        self.kp_cur = self.kp_base * ratio
                        self.kd_cur = self.kd_base * np.sqrt(ratio)
                    tick_count += 1

                    cmd = arm_control()
                    cmd.header.stamp = rospy.Time.now()
                    cmd.p_des = [float(x) for x in p_des]
                    cmd.v_des = [float(x) for x in v_des]
                    cmd.kp = [float(x) for x in self.kp_cur]
                    cmd.kd = [float(x) for x in self.kd_cur]
                    cmd.t_ff = [float(x) for x in t_ff]
                    cmd.mode = 0
                    self.cmd_pub.publish(cmd)

                if now - last_status_pub >= status_period:
                    payload = {
                        "backend": "smooth_py_250hz",
                        "profile": prof_str,
                        "mode": mode_str,
                        "relay_active": relay_active,
                        "track_err_rad": [round(float(x), 5) for x in (p_des - q_meas)],
                        "dob_nm": [round(float(x), 3) for x in tau_dob],
                        "last_ee_event": ee_event,
                    }
                    self.status_pub.publish(
                        String(data=json.dumps(payload, sort_keys=True))
                    )
                    last_status_pub = now

            rate.sleep()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / SYSTEM_CONFIG)
    parser.add_argument("--node-name", default=JOINT_TRACKER_NODE_NAME)
    parser.add_argument("--staged-command-topic", default="")
    parser.add_argument("--joint-states-topic", default="")
    parser.add_argument("--target-topic", default="")
    parser.add_argument("--ee-target-topic", default="")
    parser.add_argument("--ee-pose-topic", default="")
    parser.add_argument(
        "--tracking-mode", default="standard", choices=("standard", "high")
    )
    parser.add_argument(
        "--profile", default="normal", choices=("gentle", "normal", "fast", "turbo")
    )
    parser.add_argument("--min-link-z", type=float, default=0.06)
    args, _unknown = parser.parse_known_args()

    system = load_system_config(args.config, repo_root=ROOT)
    topics = system.topics
    rospy.init_node(args.node_name, anonymous=False)
    profile = (
        "fast"
        if args.tracking_mode == "high" and args.profile == "normal"
        else args.profile
    )
    controller = SmoothJointController(
        urdf_path=system.eef_ik.urdf,
        joint_names=system.joint_safety.names,
        lower_limits=system.joint_safety.lower_limits,
        upper_limits=system.joint_safety.upper_limits,
        joint_states_topic=args.joint_states_topic or topics.joint_states,
        joint_target_topic=args.target_topic or topics.joint_target,
        ee_target_topic=args.ee_target_topic or topics.eef_target,
        staged_command_topic=args.staged_command_topic or topics.staged_command,
        ee_pose_topic=args.ee_pose_topic or topics.eef_pose,
        relay_status_topic=topics.relay_status,
        profile=profile,
        min_link_z_m=args.min_link_z,
    )
    controller.run()


if __name__ == "__main__":
    main()
