"""SO leader implementation of the tracked collection reset."""

from __future__ import annotations

from collections.abc import Callable
from math import ceil, isfinite, remainder
import time

from galaxea_a1_runtime.apps.teleop.reset_config import (
    HomePose,
    LEADER_MAX_TORQUE_LIMIT_RAW,
    LeaderMotion,
)
from galaxea_a1_runtime.apps.reset.progress import ResetProgress
from galaxea_a1_runtime.console import warning
from galaxea_a1_runtime.teleop.config_schema import (
    DEFAULT_GRIPPER_INPUT_KEY,
    LEADER_DEGREE_PERIOD,
)
from lerobot_teleoperator_galaxea_a1_so_leader import (
    GalaxeaA1SOLeader,
    GalaxeaA1SOLeaderConfig,
)


ResetTrace = Callable[[str, dict[str, object]], None]


def reset_leader_home(
    home: HomePose,
    progress: ResetProgress,
    *,
    check_stop: Callable[[], None] = lambda: None,
    trace: ResetTrace = lambda _event, _data: None,
) -> None:
    if not home.leader.enabled:
        progress.update("Leader", 100)
        return
    leader_home = home.leader
    motion = home.leader_motion
    leader_config = leader_home.config
    target = {
        key: value
        for key, value in leader_home.action.items()
        if key not in leader_home.passive_joint_keys
    }
    motors = [key.removesuffix(".pos") for key in target]
    leader = GalaxeaA1SOLeader(
        GalaxeaA1SOLeaderConfig(
            id=leader_config.id,
            port=leader_config.port,
            motor_write_retries=leader_config.motor_write_retries,
        )
    )
    reset_error: BaseException | None = None
    prior_limits: dict[str, int] = {}
    try:
        check_stop()
        leader.connect(calibrate=False)

        def read_positions() -> dict[str, float]:
            positions = leader.bus.sync_read("Present_Position", motors)
            if set(positions) != set(motors) or not all(
                isfinite(value) for value in positions.values()
            ):
                raise RuntimeError("Leader reset feedback is incomplete or invalid")
            return {f"{motor}.pos": float(positions[motor]) for motor in motors}

        start = read_positions()
        seam_held = seam_held_joints(start, target, motion)
        trace(
            "reset_plan",
            {
                "positions": start,
                "targets": target,
                "passive_joint_keys": leader_home.passive_joint_keys,
                "seam_held_joint_keys": seam_held,
            },
        )
        if seam_held:
            warning(
                "Leader reset leaves joints untorqued at the encoder seam: "
                + ", ".join(
                    f"{key} {start[key]:.2f}° ~ {target[key]:.2f}° "
                    f"(wrapped error {seam_held[key]:.2f}°)"
                    for key in sorted(seam_held)
                )
            )
            # The single-turn servo cannot cross the seam. These joints are
            # already within the path tolerance of the target, so hold them
            # untorqued and drop them from every later read, goal, and check.
            target = {
                key: value for key, value in target.items() if key not in seam_held
            }
            motors = [key.removesuffix(".pos") for key in target]
            start = {key: start[key] for key in target}
        require_unambiguous_reset_path(start, target)
        check_stop()
        torque_flags = leader.bus.sync_read("Torque_Enable", normalize=False)
        if set(torque_flags) != set(leader.bus.motors) or any(torque_flags.values()):
            raise RuntimeError("Leader torque must be off before applying reset limits")
        limits = leader.bus.sync_read("Torque_Limit", motors, normalize=False)
        if set(limits) != set(motors) or any(
            type(value) is not int or not 0 <= value <= LEADER_MAX_TORQUE_LIMIT_RAW
            for value in limits.values()
        ):
            raise RuntimeError("Leader torque limit readback is incomplete or invalid")
        prior_limits = {
            motor: value
            for motor, value in limits.items()
            if value > motion.torque_limit_raw
        }
        applied_limits = dict.fromkeys(prior_limits, motion.torque_limit_raw)
        write_torque_limits(
            leader, applied_limits, retries=leader_config.motor_write_retries
        )
        trace("reset_torque_limits", {"limits": limits | applied_limits})
        progress.update("Leader", 0)
        # Replace any previous goal while torque is still disabled.
        leader.send_feedback(start)
        held_goal = {
            f"{name}.pos": float(value)
            for name, value in leader.bus.sync_read("Goal_Position", motors).items()
        }
        if set(held_goal) != set(start) or not all(
            isfinite(value) for value in held_goal.values()
        ):
            raise RuntimeError("Leader hold goal readback is incomplete or invalid")
        failures = goal_failures(mapping_errors(held_goal, start), motion)
        if failures:
            raise RuntimeError(
                f"Leader hold goal readback differs from its current pose "
                f"({format_goal_failures(failures)})"
            )
        torque_feedback = start
        trace("hold_verified", {"goals": held_goal})
        for motor in motors:
            device = leader.bus.motors[motor]
            check_stop()
            trace(
                "enable_torque",
                {"motor": motor, "id": device.id, "positions": torque_feedback},
            )
            leader.bus.enable_torque(
                motors=motor, num_retry=leader_config.motor_write_retries
            )
            check_stop()
            torque_feedback = read_positions()
            trace(
                "torque_enabled",
                {"motor": motor, "id": device.id, "positions": torque_feedback},
            )
            require_reset_envelope(torque_feedback, start, start, motion)
        move_leader_to_goal(
            leader,
            start,
            target,
            motion,
            progress,
            read_positions=read_positions,
            check_stop=check_stop,
            trace=trace,
        )
    except BaseException as exc:
        reset_error = exc
        raise
    finally:
        if leader.is_connected:
            try:
                shut_down_leader(
                    leader,
                    retries=leader_config.motor_write_retries,
                    prior_limits=prior_limits,
                )
            except RuntimeError as exc:
                if reset_error is None:
                    raise
                raise RuntimeError(f"{reset_error}; {exc}") from reset_error
    progress.update("Leader", 100)


def write_torque_limits(
    leader: GalaxeaA1SOLeader, limits: dict[str, int], *, retries: int
) -> None:
    bus = leader.bus
    for motor, limit in limits.items():
        bus.write("Torque_Limit", motor, limit, normalize=False, num_retry=retries)
        applied = bus.read("Torque_Limit", motor, normalize=False, num_retry=retries)
        if applied != limit:
            raise RuntimeError(f"Leader torque limit readback failed for {motor}")


def shut_down_leader(
    leader: GalaxeaA1SOLeader, *, retries: int, prior_limits: dict[str, int]
) -> None:
    bus = leader.bus
    failed_writes = []
    problems = []
    try:
        for motor in bus.motors:
            try:
                bus.disable_torque(motors=motor)
            except (OSError, RuntimeError, ValueError):
                failed_writes.append(motor)
        for motor in failed_writes:
            try:
                bus.disable_torque(motors=motor, num_retry=retries)
            except (OSError, RuntimeError, ValueError):
                pass  # Verify the torque flag even if the write was not acknowledged.
        for motor in bus.motors:
            try:
                if bus.read("Torque_Enable", motor, normalize=False) != 0:
                    problems.append(f"{motor}: torque still enabled")
            except (OSError, RuntimeError, ValueError) as exc:
                problems.append(f"{motor}: torque state unreadable ({exc})")
        if not problems:
            for motor, limit in prior_limits.items():
                try:
                    write_torque_limits(leader, {motor: limit}, retries=retries)
                except (OSError, RuntimeError, ValueError) as exc:
                    problems.append(f"{motor}: could not restore torque limit ({exc})")
    finally:
        try:
            bus.disconnect(disable_torque=False)
        except (OSError, RuntimeError, ValueError) as exc:
            problems.append(f"serial disconnect failed ({exc})")
    if problems:
        raise RuntimeError(
            "Leader shutdown could not be verified: " + "; ".join(problems)
        )


def move_leader_to_goal(
    leader: GalaxeaA1SOLeader,
    start: dict[str, float],
    target: dict[str, float],
    motion: LeaderMotion,
    progress: ResetProgress,
    *,
    read_positions: Callable[[], dict[str, float]],
    check_stop: Callable[[], None],
    trace: ResetTrace,
) -> None:
    current = start
    failures: dict[str, tuple[float, float]] = {}
    for attempt in range(1, motion.max_goal_attempts + 1):
        move_leader_smooth(
            leader,
            current,
            target,
            motion,
            progress,
            read_positions=read_positions,
            check_stop=check_stop,
            trace=trace,
        )
        final = read_positions()
        trace("final_positions", {"attempt": attempt, "positions": final})
        require_reset_envelope(final, current, target, motion)
        errors = mapping_errors(final, target)
        failures = goal_failures(errors, motion)
        if not failures:
            return
        if attempt < motion.max_goal_attempts:
            warning(
                f"Leader reset attempt {attempt}/{motion.max_goal_attempts} "
                f"needs correction ({format_goal_failures(failures)})"
            )
            current = final

    raise RuntimeError(
        f"Leader reset did not converge after {motion.max_goal_attempts} attempts "
        f"({format_goal_failures(failures)})"
    )


def goal_failures(
    errors: dict[str, float],
    motion: LeaderMotion,
    *,
    joint_tolerance_units: float | None = None,
) -> dict[str, tuple[float, float]]:
    joint_tolerance = (
        motion.goal_tolerance_units
        if joint_tolerance_units is None
        else joint_tolerance_units
    )
    failures = {}
    for key, error in errors.items():
        tolerance = (
            motion.gripper_goal_tolerance_units
            if key == "gripper.pos"
            else joint_tolerance
        )
        if error > tolerance:
            failures[key] = (error, tolerance)
    return failures


def format_goal_failures(failures: dict[str, tuple[float, float]]) -> str:
    return ", ".join(
        f"{key} error {error:.3f} > {tolerance:.3f}"
        for key, (error, tolerance) in sorted(failures.items())
    )


def move_leader_smooth(
    leader: GalaxeaA1SOLeader,
    start: dict[str, float],
    target: dict[str, float],
    motion: LeaderMotion,
    progress: ResetProgress,
    *,
    read_positions: Callable[[], dict[str, float]],
    check_stop: Callable[[], None],
    trace: ResetTrace,
) -> None:
    require_unambiguous_reset_path(start, target)
    max_delta = max(abs(target[key] - start[key]) for key in target)
    # The derivative of smoothstep peaks at 1.5 times the average speed.
    duration_s = max(
        motion.min_duration_s, 1.5 * max_delta / motion.max_velocity_units_s
    )
    steps = max(1, ceil(duration_s * motion.hz))
    previous = start

    def send_checked(command: dict[str, float]) -> None:
        nonlocal previous
        check_stop()
        feedback = read_positions()
        trace("position_step", {"positions": feedback, "next_goals": command})
        require_reset_envelope(feedback, start, target, motion)
        require_unambiguous_reset_path(previous, feedback)
        previous = feedback
        check_stop()
        leader.send_feedback(command)

    for step in range(steps + 1):
        alpha = step / steps
        smooth = alpha * alpha * (3.0 - 2.0 * alpha)
        command = {
            key: start[key] + (target[key] - start[key]) * smooth for key in target
        }
        send_checked(command)
        progress.update("Leader", alpha * 99.0)
        time.sleep(1.0 / motion.hz)
    deadline = time.monotonic() + motion.hold_s
    while time.monotonic() < deadline:
        send_checked(target)
        time.sleep(1.0 / motion.hz)


def seam_held_joints(
    start: dict[str, float], target: dict[str, float], motion: LeaderMotion
) -> dict[str, float]:
    """Return arm joints whose linear path wraps the encoder but whose wrapped
    error is within the path tolerance, mapped to that wrapped error."""
    held = {}
    for joint, goal in target.items():
        if joint == DEFAULT_GRIPPER_INPUT_KEY:
            continue
        delta = goal - start[joint]
        wrapped = abs(remainder(delta, LEADER_DEGREE_PERIOD))
        if (
            abs(delta) >= LEADER_DEGREE_PERIOD / 2
            and wrapped <= motion.path_tolerance_units
        ):
            held[joint] = wrapped
    return held


def require_unambiguous_reset_path(
    start: dict[str, float], target: dict[str, float]
) -> None:
    for joint, goal in target.items():
        if joint == DEFAULT_GRIPPER_INPUT_KEY:
            continue
        delta = abs(goal - start[joint])
        if delta >= LEADER_DEGREE_PERIOD / 2:
            raise RuntimeError(
                f"Leader reset path is ambiguous for {joint}: "
                f"{start[joint]:.2f}° to {target[joint]:.2f}° "
                f"would command {delta:.2f}°"
            )


def require_reset_envelope(
    positions: dict[str, float],
    start: dict[str, float],
    target: dict[str, float],
    motion: LeaderMotion,
) -> None:
    deviations = {}
    for key, goal in target.items():
        position = positions.get(key)
        if position is None or not isfinite(position):
            raise RuntimeError(f"Leader feedback unavailable for {key}")
        low, high = sorted((start[key], goal))
        deviations[key] = max(low - position, position - high, 0.0)
    failures = goal_failures(
        deviations, motion, joint_tolerance_units=motion.path_tolerance_units
    )
    if failures:
        raise RuntimeError(
            f"Leader moved outside the reset path ({format_goal_failures(failures)})"
        )


def mapping_errors(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    missing = sorted(key for key in right if key not in left)
    if missing:
        raise ValueError(f"missing keys: {missing}")
    return {key: abs(left[key] - right[key]) for key in right}
