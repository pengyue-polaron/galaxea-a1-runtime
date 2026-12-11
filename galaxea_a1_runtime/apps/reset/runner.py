"""A1 reset trajectories for the native and ROS relay paths."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from typing import Any

from galaxea_a1_protocol.client import A1RuntimeClient
from galaxea_a1_protocol.contracts import A1_CONTROL_FEATURE_NAMES

from galaxea_a1_runtime.apps.reset.config import A1HomePose
from galaxea_a1_runtime.apps.reset.progress import ResetProgress
from galaxea_a1_runtime.configuration.base import discover_repo_root
from galaxea_a1_runtime.configuration.system import SystemConfig
from galaxea_a1_runtime.gripper import normalize_stroke
from galaxea_a1_runtime.runtime.native_client import uses_native_a1_driver


class A1HomeRunner:
    def __init__(self, pose: A1HomePose, progress: ResetProgress):
        import rospy
        from sensor_msgs.msg import JointState
        from signal_arm.msg import arm_control, gripper_position_control
        from std_msgs.msg import Bool, String

        from galaxea_a1_runtime.runtime.relay import RelayMonitor
        from galaxea_a1_runtime.runtime.ros_feedback import (
            A1JointStateCache,
            StagedCommandMonitor,
        )

        self._ros = rospy
        self._joint_state = JointState
        self._gripper_msg = gripper_position_control
        self._bool = Bool
        self.pose = pose
        self.progress = progress
        self.joints = A1JointStateCache(pose.names)
        self.staged = StagedCommandMonitor()
        self.relay = RelayMonitor(pose.motion.max_relay_status_age_s)
        rospy.init_node("a1_return_home", anonymous=False, disable_signals=True)
        self.target_pub = rospy.Publisher(pose.topics.target, JointState, queue_size=1)
        self.gripper_pub = rospy.Publisher(
            pose.topics.gripper_target,
            gripper_position_control,
            queue_size=1,
        )
        self.enable_pub = rospy.Publisher(
            pose.topics.relay_enable, Bool, queue_size=1, latch=True
        )
        rospy.Subscriber(
            pose.topics.joint_states, JointState, self.joints.callback, queue_size=1
        )
        rospy.Subscriber(
            pose.topics.staged_command,
            arm_control,
            self.staged.callback,
            queue_size=1,
        )
        rospy.Subscriber(
            pose.topics.relay_status, String, self.relay.callback, queue_size=1
        )

    def run(self) -> None:
        motion = self.pose.motion
        rate = self._ros.Rate(motion.hz)
        self.enable_pub.publish(self._bool(data=False))
        started = time.monotonic()
        try:
            current = self.wait_for_joints(timeout_s=motion.tracker_alignment_timeout_s)
            self.progress.update("A1", 0)
            self.wait_for_staged_alignment(
                current,
                timeout_s=motion.tracker_alignment_timeout_s,
                tolerance_rad=motion.tracker_alignment_tolerance_rad,
                rate=rate,
            )
            self.enable_pub.publish(self._bool(data=True))
            self.wait_for_relay_active(timeout_s=motion.relay_enable_timeout_s)
            aligned = time.monotonic()
            self.close_gripper()
            gripper_closed = time.monotonic()
            self.move_smooth(current, rate)
            moved = time.monotonic()
            final = self.hold_target(rate)
            held = time.monotonic()
            self.close_gripper()
            print(
                f"[INFO] Reset timing: alignment={aligned - started:.2f}s "
                f"gripper_before={gripper_closed - aligned:.2f}s "
                f"motion={moved - gripper_closed:.2f}s "
                f"hold={held - moved:.2f}s "
                f"gripper_after={time.monotonic() - held:.2f}s",
                flush=True,
            )
            error = max_vector_error(final, self.pose.positions)
            if error > motion.goal_tolerance_rad:
                raise RuntimeError(
                    f"Reset pose error {error:.4f} rad exceeds tolerance "
                    f"{motion.goal_tolerance_rad:.4f} rad"
                )
            self.progress.update("A1", 100)
        finally:
            self.enable_pub.publish(self._bool(data=False))
            time.sleep(0.2)

    def wait_for_joints(self, *, timeout_s: float) -> tuple[float, ...]:
        deadline = time.monotonic() + timeout_s
        while not self._ros.is_shutdown() and time.monotonic() < deadline:
            positions = self.joints.positions()
            if positions is not None and all(
                math.isfinite(value) for value in positions
            ):
                return positions
            time.sleep(0.05)
        raise RuntimeError(
            f"Reset has no usable joint feedback on {self.pose.topics.joint_states}"
        )

    def wait_for_staged_alignment(
        self,
        target: tuple[float, ...],
        *,
        timeout_s: float,
        tolerance_rad: float,
        rate: Any,
    ) -> None:
        deadline = time.monotonic() + timeout_s
        last_error: float | None = None
        while not self._ros.is_shutdown() and time.monotonic() < deadline:
            self.publish_target(target)
            last_error = self.staged.max_error(target, len(target))
            if last_error is not None and last_error <= tolerance_rad:
                return
            rate.sleep()
        detail = (
            "no staged command"
            if last_error is None
            else f"last error {last_error:.4f} rad"
        )
        raise RuntimeError(
            f"Tracker did not align within {timeout_s:.1f}s "
            f"({detail}, tolerance {tolerance_rad:.4f} rad)"
        )

    def wait_for_relay_active(self, *, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while not self._ros.is_shutdown() and time.monotonic() < deadline:
            if self.relay.is_active():
                return
            status, _ = self.relay.status()
            if status is not None and status.state == "FAULT":
                break
            time.sleep(0.05)
        raise RuntimeError(f"Relay did not reach ACTIVE: {self.relay.summary()}")

    def move_smooth(self, start: tuple[float, ...], rate: Any) -> None:
        for alpha, command in _trajectory(self.pose, start):
            self.publish_target(command)
            self.progress.update("A1", alpha * 100.0)
            if not self.relay.is_active():
                raise RuntimeError(
                    f"Relay left ACTIVE while homing: {self.relay.summary()}"
                )
            rate.sleep()

    def hold_target(self, rate: Any) -> tuple[float, ...]:
        deadline = time.monotonic() + self.pose.motion.hold_s
        final = self.wait_for_joints(timeout_s=1.0)
        while not self._ros.is_shutdown() and time.monotonic() < deadline:
            self.publish_target(self.pose.positions)
            final = self.wait_for_joints(timeout_s=0.5)
            if (
                max_vector_error(final, self.pose.positions)
                <= self.pose.motion.goal_tolerance_rad
            ):
                return final
            rate.sleep()
        return final

    def publish_target(self, target: tuple[float, ...]) -> None:
        msg = self._joint_state()
        msg.header.stamp = self._ros.Time.now()
        msg.name = list(self.pose.names)
        msg.position = list(target)
        self.target_pub.publish(msg)

    def close_gripper(self) -> None:
        gripper = self.pose.gripper
        if not gripper.enabled:
            return
        rate = self._ros.Rate(gripper.publish_hz)
        deadline = time.monotonic() + gripper.publish_s
        while not self._ros.is_shutdown() and time.monotonic() < deadline:
            msg = self._gripper_msg()
            msg.header.stamp = self._ros.Time.now()
            msg.gripper_stroke = float(gripper.closed_stroke_mm)
            self.gripper_pub.publish(msg)
            rate.sleep()


def run_a1_home(
    pose: A1HomePose,
    progress: ResetProgress,
    system: SystemConfig,
    *,
    include_system_site: bool = True,
) -> None:
    if uses_native_a1_driver():
        _run_native_home(pose, progress, system)
        return

    from galaxea_a1_runtime.runtime.ros1_env import configure_ros1_python

    configure_ros1_python(
        discover_repo_root(system.path), include_system_site=include_system_site
    )
    A1HomeRunner(pose, progress).run()


def _run_native_home(
    pose: A1HomePose, progress: ResetProgress, system: SystemConfig
) -> None:
    motion = pose.motion
    joint_features = A1_CONTROL_FEATURE_NAMES[:-1]
    gripper_feature = A1_CONTROL_FEATURE_NAMES[-1]
    client = A1RuntimeClient(
        endpoint=system.robot_service.endpoint,
        client_name="galaxea-a1-reset",
        connect_timeout_s=motion.tracker_alignment_timeout_s
        + motion.relay_enable_timeout_s,
        rpc_timeout_s=system.robot_service.rpc_timeout_s,
    )
    progress.update("A1", 0)
    try:
        client.connect()
        observation = client.observe()
        start = tuple(observation[name] for name in joint_features)
        gripper = observation[gripper_feature]

        def command(joints: tuple[float, ...]) -> None:
            client.command(
                {
                    **dict(zip(joint_features, joints, strict=True)),
                    gripper_feature: gripper,
                }
            )

        def close_gripper(joints: tuple[float, ...]) -> None:
            nonlocal gripper
            if not pose.gripper.enabled:
                return
            gripper = normalize_stroke(
                pose.gripper.closed_stroke_mm,
                stroke_min_mm=system.gripper.stroke_min_mm,
                stroke_max_mm=system.gripper.stroke_max_mm,
            )
            deadline = time.monotonic() + pose.gripper.publish_s
            while time.monotonic() < deadline:
                command(joints)
                time.sleep(1 / pose.gripper.publish_hz)

        close_gripper(start)
        for alpha, joints in _trajectory(pose, start):
            command(joints)
            progress.update("A1", alpha * 100.0)
            time.sleep(1 / motion.hz)

        deadline = time.monotonic() + motion.hold_s
        while True:
            command(pose.positions)
            observation = client.observe()
            final = tuple(observation[name] for name in joint_features)
            error = max_vector_error(final, pose.positions)
            if error <= motion.goal_tolerance_rad or time.monotonic() >= deadline:
                break
            time.sleep(1 / motion.hz)
        close_gripper(pose.positions)
        if error > motion.goal_tolerance_rad:
            raise RuntimeError(
                f"Reset pose error {error:.4f} rad exceeds tolerance "
                f"{motion.goal_tolerance_rad:.4f} rad"
            )
        progress.update("A1", 100)
    finally:
        client.disconnect()


def _trajectory(
    pose: A1HomePose, start: tuple[float, ...]
) -> Iterator[tuple[float, tuple[float, ...]]]:
    motion = pose.motion
    duration_s = max(
        motion.min_duration_s,
        max_vector_error(start, pose.positions) / motion.max_velocity_rad_s,
    )
    steps = max(1, int(duration_s * motion.hz))
    for step in range(steps + 1):
        alpha = step / steps
        smooth = alpha * alpha * (3.0 - 2.0 * alpha)
        yield (
            alpha,
            tuple(
                current + (target - current) * smooth
                for current, target in zip(start, pose.positions, strict=True)
            ),
        )


def max_vector_error(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        raise ValueError(f"length mismatch: {len(left)} != {len(right)}")
    return max(abs(a - b) for a, b in zip(left, right, strict=True))
