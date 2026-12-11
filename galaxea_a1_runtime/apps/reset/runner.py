"""A1 reset trajectories through the A1 Robot service."""

from __future__ import annotations

import time
from collections.abc import Iterator

from galaxea_a1_protocol.client import A1RuntimeClient
from galaxea_a1_protocol.contracts import A1_CONTROL_FEATURE_NAMES

from galaxea_a1_runtime.apps.reset.config import A1HomePose
from galaxea_a1_runtime.apps.reset.progress import ResetProgress
from galaxea_a1_runtime.configuration.system import SystemConfig
from galaxea_a1_runtime.gripper import normalize_stroke


def run_a1_home(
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
