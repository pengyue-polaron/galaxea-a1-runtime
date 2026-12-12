"""Guarded A1 motion and measured arrival checks for GraspGenX."""

from __future__ import annotations

from contextlib import contextmanager
import time

import numpy as np
from scipy.spatial.transform import Rotation

from galaxea_a1_runtime.apps.reset.config import load_a1_home_pose
from galaxea_a1_runtime.kinematics.client import A1MotionClient
from galaxea_a1_runtime.runtime.telemetry_ipc import vector_values

from .pick_geometry import matrix, solve_best


class PickRoutes:
    """Screen joint trajectories without opening a control or telemetry client."""

    def __init__(self, config, system, solver):
        self.config, self.system, self.solver = config, system, solver
        self.pose = load_a1_home_pose(config.paths["reset_pose"], system=system)

    def check_joints(self, q):
        q = np.asarray(q)
        safety = self.system.joint_safety
        if (
            q.shape != (len(safety.names),)
            or not np.isfinite(q).all()
            or np.any(q < safety.lower_limits)
            or np.any(q > safety.upper_limits)
        ):
            raise ValueError("Invalid or out-of-limit joint vector")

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


class PickMotion(PickRoutes):
    def __init__(self, config, system, solver, *, arm=None, token=None):
        super().__init__(config, system, solver)
        self._session = False
        self.token = token
        self.arm = (
            arm
            if arm is not None
            else A1MotionClient(
                repo_root=config.root, config_path=system.path
            ).connect()
        )

    def check_cancelled(self):
        if self.token is not None:
            self.token.raise_if_cancelled()

    def _wait(self, seconds):
        if self.token is None:
            time.sleep(seconds)
        elif self.token.event.wait(seconds):
            self.token.raise_if_cancelled()

    def current(self):
        self.check_cancelled()
        joints = self.arm.current_joints()
        if joints is None:
            raise RuntimeError("Joint feedback is stale")
        self.check_joints(joints)
        return tuple(joints.tolist())

    def stroke(self):
        snapshot = self.arm.telemetry.poll()
        values = vector_values(
            snapshot["signals"].get("measured_gripper") if snapshot else None,
            1,
            self.system.joint_safety.max_feedback_age_s,
        )
        if values is None:
            raise RuntimeError("Gripper feedback is stale")
        return values[0] / 1000.0

    @contextmanager
    def execution_session(self):
        """Retain one guarded lease across the screened pick phases."""
        if self._session:
            raise RuntimeError("Nested pick control session")
        self.check_cancelled()
        self.arm.arm(idle_timeout_s=self.config["session_idle_timeout_s"])
        self._session = True
        try:
            yield
            self.check_cancelled()
            self.arm.require_active()
        finally:
            self._session = False
            self.arm.disarm()

    def _settle(self, target):
        motion = self.pose.motion
        self.arm.wait_settled(
            target_q=np.asarray(target),
            joint_tol_rad=motion.goal_tolerance_rad,
            settle_hold_s=motion.hold_s,
            timeout_s=motion.hold_s + motion.tracker_alignment_timeout_s,
        )
        return self.current()

    def _move(self, before, goal, grip, *, reset, settle):
        motion = self.pose.motion
        delta = goal - before
        max_delta = float(np.max(np.abs(delta)))
        if max_delta > 0:
            duration = max(
                self.config["min_move_s"],
                1.5 * max_delta / motion.max_velocity_rad_s,
                motion.min_duration_s if reset else 0.0,
            )
            steps = max(1, int(np.ceil(duration * motion.hz)))
            for step in range(steps + 1):
                alpha = step / steps
                smooth = alpha * alpha * (3.0 - 2.0 * alpha)
                self.check_cancelled()
                self.arm.stream_joints(before + delta * smooth)
                if step < steps:
                    self._wait(duration / steps)
        else:
            self.check_cancelled()
            self.arm.stream_joints(goal)
        if grip is not None:
            self.check_cancelled()
            self.arm.set_gripper(grip)
            self._wait(self.pose.gripper.publish_s)
        return self._settle(goal) if settle else self.current()

    def move(
        self, q, *, grip=None, geometry=None, held_object=None, reset=False, settle=True
    ):
        before = np.asarray(self.current())
        goal = np.asarray(q)
        self.check_joints(goal)
        if geometry is not None:
            geometry.path(before, goal, held_object=held_object)
        if grip is not None and not 0 <= grip <= 1:
            raise ValueError("Gripper must be normalized")
        if self._session:
            return self._move(before, goal, grip, reset=reset, settle=settle)
        with self.execution_session():
            fresh = np.asarray(self.current())
            if geometry is not None:
                geometry.path(fresh, goal, held_object=held_object)
            return self._move(fresh, goal, grip, reset=reset, settle=settle)

    def check_alignment(self, trajectory):
        start = np.asarray(self.current())
        if (
            np.max(np.abs(start - trajectory.spline(0)))
            > self.pose.motion.tracker_alignment_tolerance_rad
        ):
            raise RuntimeError("Robot moved since trajectory screening")
        return start

    def follow(self, trajectory, geometry, *, on_waypoint=None):
        if not self._session:
            raise RuntimeError("Continuous trajectory requires an execution session")
        start = self.check_alignment(trajectory)
        geometry.path(start, trajectory.spline(0))
        period = 1.0 / self.pose.motion.hz
        steps = max(1, int(np.ceil(trajectory.duration * self.pose.motion.hz)))
        waypoint = 1
        for step in range(steps + 1):
            t = trajectory.duration * step / steps
            self.check_cancelled()
            self.arm.stream_joints(trajectory.spline(t))
            if waypoint < len(trajectory.times) - 1 and t >= trajectory.times[waypoint]:
                if on_waypoint is not None:
                    on_waypoint(waypoint, self.current())
                waypoint += 1
            self._wait(period)
        return self._settle(trajectory.spline(trajectory.duration))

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
