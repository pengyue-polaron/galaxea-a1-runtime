"""Guarded live motion adapter for the pick application; never host commands."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from galaxea_a1_runtime.apps.reset.config import load_a1_home_pose
from galaxea_a1_runtime.runtime.ros_feedback import ordered_joint_positions
from .pick_geometry import matrix, solve_best


class PickMotion:
    def __init__(self, config, system, solver):
        from galaxea_a1_runtime.runtime.ros1_env import configure_ros1_python

        configure_ros1_python(config.root)
        import rospy
        from sensor_msgs.msg import JointState
        from galaxea_a1_runtime.apps.reset.runner import A1HomeRunner
        from galaxea_a1_runtime.apps.reset.progress import ResetProgress
        from galaxea_a1_runtime.runtime.ros_feedback import GripperFeedbackCache

        self._session = False
        self._session_error = None
        self.config, self.system, self.solver = config, system, solver
        self.pose = load_a1_home_pose(config.paths["reset_pose"], system=system)
        self.runner = A1HomeRunner(self.pose, ResetProgress(("A1",)))
        self.grip = GripperFeedbackCache()
        self.subscription = rospy.Subscriber(
            system.topics.gripper_feedback, JointState, self.grip.callback, queue_size=1
        )
        original_publish = self.runner.publish_target

        def checked_publish(q):
            self.current()
            self.check_joints(q)
            original_publish(q)

        self.runner.publish_target = checked_publish

        def settled_hold(rate):
            # Honor the configured hold, rather than returning immediately at
            # the reset runner's coarse joint tolerance before Cartesian settling.
            deadline = time.monotonic() + self.runner.pose.motion.hold_s
            while time.monotonic() < deadline:
                self.runner.publish_target(self.runner.pose.positions)
                if not self.runner.relay.is_active():
                    raise RuntimeError("Relay left ACTIVE during pick settling")
                rate.sleep()
            return self.current()

        self.runner.hold_target = settled_hold
        self.runner.wait_for_joints = lambda **kwargs: self.current_wait(
            kwargs["timeout_s"]
        )
        self.current_wait(self.pose.motion.tracker_alignment_timeout_s)

    def check_joints(self, q):
        q = np.asarray(q)
        if (
            q.shape != (len(self.system.joint_safety.names),)
            or not np.isfinite(q).all()
            or np.any(q < self.system.joint_safety.lower_limits)
            or np.any(q > self.system.joint_safety.upper_limits)
        ):
            raise ValueError("Invalid or out-of-limit joint vector")

    def current(self):
        msg = self.runner.joints.cache.get(
            max_age_s=self.system.joint_safety.max_feedback_age_s
        )
        if msg is None:
            raise RuntimeError("Joint feedback is stale")
        q = ordered_joint_positions(
            msg,
            self.system.joint_safety.names,
            label="pick feedback",
            allow_unnamed=False,
        )
        self.check_joints(q)
        return q

    def current_wait(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if (
                self.runner.joints.cache.get(
                    max_age_s=self.system.joint_safety.max_feedback_age_s
                )
                is not None
            ):
                return self.current()
            time.sleep(0.02)
        raise RuntimeError("No fresh pick joint feedback")

    def stroke(self):
        value = self.grip.normalized(
            max_age_s=self.system.joint_safety.max_feedback_age_s,
            stroke_min_mm=self.system.gripper.stroke_min_mm,
            stroke_max_mm=self.system.gripper.stroke_max_mm,
        )
        if value is None:
            raise RuntimeError("Gripper feedback is stale")
        return (
            self.system.gripper.stroke_min_mm
            + value
            * (self.system.gripper.stroke_max_mm - self.system.gripper.stroke_min_mm)
        ) / 1000

    @contextmanager
    def execution_session(self):
        """One staged-control lease for motion; keep holds fresh during bounded IK."""
        import rospy
        from std_msgs.msg import Bool, String

        if self._session:
            raise RuntimeError("Nested pick control session")
        original_publish = self.runner.publish_target
        profile_pub = rospy.Publisher(
            "/a1_smooth_profile", String, queue_size=1, latch=True
        )
        profile_pub.publish(String(data="normal"))
        stop = threading.Event()
        lock = threading.Lock()
        now0 = time.monotonic()
        state = [
            tuple(self.current()),
            now0,
            now0,
        ]  # [q, updated_at, last_published_at]
        period = 1.0 / self.pose.motion.hz
        thread = None
        self._session_error = None

        def update(q):
            if self._session_error is not None:
                raise RuntimeError("Pick session stopped") from self._session_error
            self.current()
            self.check_joints(q)
            q_tuple = tuple(q)
            with lock:
                now = time.monotonic()
                state[:] = [q_tuple, now, now]
                original_publish(q_tuple)

        def publish_loop():
            try:
                while not stop.is_set():
                    if rospy.is_shutdown():
                        raise RuntimeError("ROS shutdown during pick session")
                    with lock:
                        q, updated, last_pub = state
                        now = time.monotonic()
                        if now - updated > self.config["session_idle_timeout_s"]:
                            raise RuntimeError("Pick session command owner timed out")
                        if not self.runner.relay.is_active():
                            raise RuntimeError("Pick session relay is not fresh ACTIVE")
                        if now - last_pub >= period:
                            original_publish(q)
                            state[2] = now
                    stop.wait(period * 0.5)
            except BaseException as exc:
                self._session_error = exc
                self.runner.enable_pub.publish(Bool(data=False))

        try:
            relay, received = self.runner.relay.status()
            if (
                relay is None
                or received is None
                or relay.state != "LOCKED"
                or time.monotonic() - received > self.system.relay.max_status_age_s
            ):
                raise RuntimeError("Pick session requires fresh LOCKED relay")
            self.runner.wait_for_staged_alignment(
                state[0],
                timeout_s=self.pose.motion.tracker_alignment_timeout_s,
                tolerance_rad=self.pose.motion.tracker_alignment_tolerance_rad,
                rate=rospy.Rate(self.pose.motion.hz),
            )
            self.runner.enable_pub.publish(Bool(data=True))
            self.runner.wait_for_relay_active(
                timeout_s=self.pose.motion.relay_enable_timeout_s
            )
            state[1] = time.monotonic()
            self.runner.publish_target = update
            self._session = True
            thread = threading.Thread(
                target=publish_loop, name="pick-staged-publisher", daemon=True
            )
            thread.start()
            yield
            if self._session_error is not None:
                raise RuntimeError("Pick session failed") from self._session_error
        finally:
            stop.set()
            if thread is not None:
                thread.join(timeout=self.system.relay.enable_timeout_s)
            self.runner.enable_pub.publish(Bool(data=False))
            self.runner.publish_target = original_publish
            self._session = False
            if thread is not None and thread.is_alive():
                raise RuntimeError("Pick publisher did not stop")
            self._wait_locked()

    def _session_move(self, before, grip, *, settle):
        import rospy

        rate = rospy.Rate(self.pose.motion.hz)
        # Gripper-only actions hold the arm; do not run a duplicate zero-length trajectory.
        if not np.array_equal(before, self.runner.pose.positions):
            self.runner.move_smooth(before, rate)
        if grip is not None:
            self.runner.close_gripper()
        if settle:
            final = self.runner.hold_target(rate)
        else:
            final = self.current()
        if self._session_error is not None or not self.runner.relay.is_active():
            raise RuntimeError("Pick session interrupted") from self._session_error
        if (
            settle
            and np.max(np.abs(np.asarray(final) - self.runner.pose.positions))
            > self.pose.motion.goal_tolerance_rad
        ):
            raise RuntimeError("Pick session endpoint joint error exceeds tolerance")
        return final

    def move(
        self, q, *, grip=None, geometry=None, held_object=None, reset=False, settle=True
    ):
        before = self.current()
        self.check_joints(q)
        if geometry is not None:
            geometry.path(before, q, held_object=held_object)
        relay, received = self.runner.relay.status()
        if (
            relay is None
            or received is None
            or time.monotonic() - received > self.system.relay.max_status_age_s
            or relay.state != ("ACTIVE" if self._session else "LOCKED")
        ):
            raise RuntimeError(
                f"Pick phase requires fresh LOCKED relay: {self.runner.relay.summary()}"
            )
        # Cubic interpolation has a peak derivative of 1.5; bound actual speed.
        duration = max(
            self.config["min_move_s"],
            1.5
            * float(np.max(np.abs(np.asarray(q) - before)))
            / self.pose.motion.max_velocity_rad_s,
        )
        motion = replace(
            self.pose.motion,
            min_duration_s=max(duration, self.pose.motion.min_duration_s)
            if reset
            else duration,
            max_velocity_rad_s=self.pose.motion.max_velocity_rad_s,
        )
        stroke = self.pose.gripper.closed_stroke_mm
        if grip is not None:
            if not 0 <= grip <= 1:
                raise ValueError("Gripper must be normalized")
            stroke = self.system.gripper.stroke_min_mm + grip * (
                self.system.gripper.stroke_max_mm - self.system.gripper.stroke_min_mm
            )
        self.runner.pose = replace(
            self.pose,
            positions=tuple(q),
            motion=motion,
            gripper=replace(
                self.pose.gripper, enabled=grip is not None, closed_stroke_mm=stroke
            ),
        )
        if self._session:
            return self._session_move(before, grip, settle=settle)
        self.runner.run()
        return self._wait_locked()

    def _wait_locked(self):
        deadline = time.monotonic() + self.system.relay.enable_timeout_s
        while time.monotonic() < deadline:
            relay, received = self.runner.relay.status()
            fresh = (
                received is not None
                and time.monotonic() - received <= self.system.relay.max_status_age_s
            )
            if fresh and relay is not None:
                if relay.state == "FAULT":
                    raise RuntimeError(
                        f"Relay fault after pick phase: {self.runner.relay.summary()}"
                    )
                if relay.state == "LOCKED":
                    return self.current()
            time.sleep(0.01)
        raise RuntimeError(
            f"Relay did not acknowledge phase completion: {self.runner.relay.summary()}"
        )

    def trajectory(self, waypoints, geometry):
        from .pick_trajectory import JointTrajectory

        trajectory = JointTrajectory.build(
            waypoints,
            max_velocity=self.pose.motion.max_velocity_rad_s,
            min_duration=self.config["min_move_s"],
        )
        # Screen the curved route itself, including every emitted time sample.
        times = np.unique(
            np.r_[
                np.linspace(
                    0,
                    trajectory.duration,
                    int(np.ceil(trajectory.duration * self.pose.motion.hz)) + 1,
                ),
                np.concatenate(
                    [
                        np.linspace(a, b, self.config["path_samples"])
                        for a, b in zip(trajectory.times[:-1], trajectory.times[1:])
                    ]
                ),
            ]
        )
        points = trajectory.spline(times)
        for q in points:
            self.check_joints(q)
        geometry.trajectory(points)
        return trajectory

    def follow(self, trajectory, geometry, *, on_waypoint=None):
        import rospy

        if not self._session:
            raise RuntimeError("Continuous trajectory requires an execution session")
        start = np.asarray(self.current())
        if (
            np.max(np.abs(start - trajectory.spline(0)))
            > self.pose.motion.tracker_alignment_tolerance_rad
        ):
            raise RuntimeError("Robot moved since trajectory screening")
        geometry.path(start, trajectory.spline(0))
        rate = rospy.Rate(self.pose.motion.hz)
        steps = max(1, int(np.ceil(trajectory.duration * self.pose.motion.hz)))
        waypoint = 1
        for step in range(steps + 1):
            t = trajectory.duration * step / steps
            self.runner.publish_target(trajectory.spline(t))
            if not self.runner.relay.is_active():
                raise RuntimeError("Relay left ACTIVE during continuous trajectory")
            if waypoint < len(trajectory.times) - 1 and t >= trajectory.times[waypoint]:
                if on_waypoint is not None:
                    on_waypoint(waypoint, self.current())
                waypoint += 1
            rate.sleep()
        self.runner.pose = replace(
            self.runner.pose, positions=tuple(trajectory.spline(trajectory.duration))
        )
        final = self.runner.hold_target(rate)
        if (
            np.max(np.abs(np.asarray(final) - self.runner.pose.positions))
            > self.pose.motion.goal_tolerance_rad
        ):
            raise RuntimeError("Continuous endpoint joint error exceeds tolerance")
        return final

    def arrival(self, target, *, grasp=False):
        position_tolerance = (
            self.config["grasp_arrival_position_tolerance_m"]
            if grasp
            else self.system.eef_ik.position_tolerance_m
        )
        reached = self.current()
        actual = matrix(self.solver, reached)
        position = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
        angle = float(
            Rotation.from_matrix(actual[:3, :3].T @ target[:3, :3]).magnitude()
        )
        if (
            position > position_tolerance
            or angle > self.system.eef_ik.orientation_tolerance_rad
        ):
            raise RuntimeError(
                f"Continuous arrival failed: {position * 1000:.1f} mm / {angle:.4f} rad; next action blocked"
            )
        return {
            "joint_positions": list(reached),
            "position_error_m": position,
            "orientation_error_rad": angle,
        }

    def park(self, geometry=None):
        """Return first, then close the empty jaws at the initial pose."""
        self.move(self.pose.positions, geometry=geometry, reset=True)
        self.move(self.current(), grip=0.0)

    def transit(self, plan, geometry):
        """Move along this target's reviewed joint path, then solve from feedback.

        The offline seed pose is never issued as a command. Long transits use
        bounded joint subgoals on the candidate's actual path, not a fixed detour.
        """
        goal = np.asarray(plan["pregrasp_ik"]["joint_positions"])
        limit = self.system.eef_ik.max_solution_delta_rad
        joint_span = (
            np.asarray(self.system.joint_safety.upper_limits)
            - self.system.joint_safety.lower_limits
        )
        max_steps = int(np.ceil(np.max(joint_span) / limit)) + 1
        for _ in range(max_steps):
            current = np.asarray(self.current())
            delta = float(np.max(np.abs(goal - current)))
            if delta < limit:
                self.reach(np.asarray(plan["pregrasp"]), geometry, strict=False)
                return
            divisions = int(np.ceil(delta / limit)) + 1
            subgoal = current + (goal - current) / divisions
            self.move(subgoal, geometry=geometry, settle=False)
        raise RuntimeError("No bounded transit to this target's pregrasp")

    def reach(self, target, geometry, *, strict=True, held_object=None, grasp=False):
        position_tolerance = (
            self.config["grasp_arrival_position_tolerance_m"]
            if grasp
            else self.system.eef_ik.position_tolerance_m
        )
        failure = "No arrival attempt completed"
        for _ in range(self.config["arrival_attempts"]):
            current = self.current()
            solution = solve_best(
                self.solver,
                self.system,
                self.config,
                current,
                target,
                feasibility_only=not strict,
            )
            # Recheck displacement after solving; a stale seed cannot authorize motion.
            fresh = self.current()
            if (
                np.max(np.abs(np.asarray(solution.joint_positions) - fresh))
                > self.system.eef_ik.max_solution_delta_rad
            ):
                failure = "Feedback changed at the IK search boundary"
                continue
            reached = self.move(
                solution.joint_positions, geometry=geometry, held_object=held_object
            )
            actual = matrix(self.solver, reached)
            position = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
            angle = float(
                Rotation.from_matrix(actual[:3, :3].T @ target[:3, :3]).magnitude()
            )
            failure = f"{position * 1000:.1f} mm / {angle:.4f} rad"
            if not strict or (
                position <= position_tolerance
                and angle <= self.system.eef_ik.orientation_tolerance_rad
            ):
                return {
                    "joint_positions": list(reached),
                    "position_error_m": position,
                    "orientation_error_rad": angle,
                }
        raise RuntimeError(f"Arrival failed: {failure}; next phase was not executed")
