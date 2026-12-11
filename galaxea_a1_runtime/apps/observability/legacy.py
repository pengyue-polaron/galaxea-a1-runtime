"""Subscribe to Noetic telemetry and serve read-only local snapshots."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
from pathlib import Path
from threading import Lock
from time import monotonic

from galaxea_a1_runtime.apps.observability.ipc import (
    TELEMETRY_PROTOCOL_VERSION,
    PoseSample,
    TelemetryIpcServer,
    TelemetrySnapshot,
    Transform,
    VectorSample,
)
from galaxea_a1_runtime.configuration.system import (
    SYSTEM_CONFIG,
    SystemConfig,
    load_system_config,
)
from galaxea_a1_runtime.console import ArgumentParser
from galaxea_a1_runtime.observability import (
    DIAGNOSTIC_ERROR,
    DIAGNOSTIC_OK,
    DiagnosticFinding,
    freshness_age_s,
    motor_diagnostic,
    relay_diagnostic,
)
from galaxea_a1_runtime.runtime.ros1_env import configure_ros1_python
from galaxea_a1_runtime.runtime.ros_feedback import ordered_joint_positions
from galaxea_a1_runtime.safety import (
    gripper_stroke_block_reason,
    require_finite_vector,
    validate_arm_control_command,
)

ROOT = Path(__file__).resolve().parents[3]
_MAX_TF_PER_KIND = 128
_MAX_FRAME_ID_LENGTH = 128
_MAX_RELAY_PAYLOAD_BYTES = 4096
_MAX_ERROR_LENGTH = 256
_INVALID_MESSAGE = (AttributeError, OverflowError, TypeError, ValueError)


class LegacyTelemetryNode:
    def __init__(self, system: SystemConfig) -> None:
        self.system = system
        self._lock = Lock()
        self._signals: dict[str, VectorSample] = {}
        self._eef: PoseSample | None = None
        self._relay: dict | None = None
        self._motors: dict | None = None
        self._dynamic_tf: dict[str, Transform] = {}
        self._static_tf: dict[str, Transform] = {}
        self._errors: dict[str, str] = {}

    def subscribe(self, rospy) -> None:
        from geometry_msgs.msg import PoseStamped
        from sensor_msgs.msg import JointState
        from signal_arm.msg import arm_control, gripper_position_control, status_stamped
        from std_msgs.msg import String
        from tf2_msgs.msg import TFMessage

        topics = self.system.topics
        self._subscriptions = [
            rospy.Subscriber(topic, message_type, callback, queue_size=queue_size)
            for topic, message_type, callback, queue_size in (
                (
                    topics.joint_states,
                    JointState,
                    partial(self._joint, "measured_joints"),
                    1,
                ),
                (
                    topics.joint_target,
                    JointState,
                    partial(self._joint, "requested_joints"),
                    1,
                ),
                (
                    topics.staged_command,
                    arm_control,
                    partial(self._arm, "staged_joints"),
                    1,
                ),
                (
                    topics.host_command,
                    arm_control,
                    partial(self._arm, "forwarded_joints"),
                    1,
                ),
                (
                    topics.gripper_feedback,
                    JointState,
                    partial(self._gripper, "measured_gripper"),
                    1,
                ),
                (
                    topics.gripper_target,
                    gripper_position_control,
                    partial(self._gripper, "requested_gripper"),
                    1,
                ),
                (
                    topics.gripper_command,
                    gripper_position_control,
                    partial(self._gripper, "forwarded_gripper"),
                    1,
                ),
                (topics.eef_pose, PoseStamped, self._pose, 1),
                (topics.relay_status, String, self._relay_cb, 1),
                (topics.motor_status, status_stamped, self._motor_cb, 1),
                ("/tf", TFMessage, partial(self._tf, False), 10),
                ("/tf_static", TFMessage, partial(self._tf, True), 10),
            )
        ]

    def _joint(self, key, message) -> None:
        self._update_vector(
            key,
            message,
            lambda: ordered_joint_positions(
                message, self.system.joint_safety.names, label=key, allow_unnamed=False
            ),
        )

    def _arm(self, key, message) -> None:
        def positions():
            validate_arm_control_command(
                p_des=message.p_des,
                v_des=message.v_des,
                kp=message.kp,
                kd=message.kd,
                t_ff=message.t_ff,
                mode=message.mode,
                arm_joints=len(self.system.joint_safety.names),
                allowed_modes=self.system.relay.allowed_control_modes,
            )
            return tuple(float(value) for value in message.p_des)

        self._update_vector(key, message, positions)

    def _gripper(self, key, message) -> None:
        def stroke_mm():
            raw = (
                message.position
                if key == "measured_gripper"
                else [message.gripper_stroke]
            )
            (stroke,) = require_finite_vector(raw, count=1, label=key)
            gripper = self.system.gripper
            reason = gripper_stroke_block_reason(
                stroke,
                minimum_mm=gripper.stroke_min_mm,
                maximum_mm=gripper.stroke_max_mm,
            )
            if reason is not None:
                raise ValueError(reason)
            return (stroke,)

        self._update_vector(key, message, stroke_mm)

    def _update_vector(self, key, message, values) -> None:
        with self._lock:
            try:
                self._signals[key] = {
                    "received_at_s": monotonic(),
                    "source_stamp_ns": _source_stamp_ns(message),
                    "values": values(),
                }
            except _INVALID_MESSAGE as exc:
                self._signals.pop(key, None)
                self._errors[key] = str(exc)[:_MAX_ERROR_LENGTH]
            else:
                self._errors.pop(key, None)

    def _pose(self, message) -> None:
        with self._lock:
            try:
                position, quaternion = _pose_components(
                    message.pose.position, message.pose.orientation
                )
                self._eef = {
                    "received_at_s": monotonic(),
                    "source_stamp_ns": _source_stamp_ns(message),
                    "frame_id": _frame_id(message.header.frame_id, allow_empty=True),
                    "position": position,
                    "quaternion": quaternion,
                }
            except _INVALID_MESSAGE as exc:
                self._eef = None
                self._errors["eef_pose"] = str(exc)[:_MAX_ERROR_LENGTH]
            else:
                self._errors.pop("eef_pose", None)

    def _relay_cb(self, message) -> None:
        payload = str(message.data)
        if len(payload.encode("utf-8")) > _MAX_RELAY_PAYLOAD_BYTES:
            payload = ""
        with self._lock:
            self._relay = {"received_at_s": monotonic(), "payload": payload}

    def _motor_cb(self, message) -> None:
        try:
            count = len(self.system.joint_safety.names) + 1
            errors = tuple(
                int(item.error_code) for item in message.data.motor_errors[:count]
            )
            source_stamp_ns = _source_stamp_ns(message)
        except _INVALID_MESSAGE:
            errors, source_stamp_ns = (), 0
        with self._lock:
            self._motors = {
                "received_at_s": monotonic(),
                "source_stamp_ns": source_stamp_ns,
                "error_codes": errors,
            }

    def _tf(self, static: bool, message) -> None:
        with self._lock:
            now = monotonic()
            if not static:
                self._expire_dynamic_tf(now)
            transforms = self._static_tf if static else self._dynamic_tf
            for item in message.transforms[:_MAX_TF_PER_KIND]:
                try:
                    parent = _frame_id(item.header.frame_id)
                    child = _frame_id(item.child_frame_id)
                    stamp = _source_stamp_ns(item)
                    position, quaternion = _pose_components(
                        item.transform.translation, item.transform.rotation
                    )
                except _INVALID_MESSAGE:
                    continue
                if child in transforms or len(transforms) < _MAX_TF_PER_KIND:
                    transforms[child] = {
                        "received_at_s": now,
                        "source_stamp_ns": stamp,
                        "parent": parent,
                        "child": child,
                        "static": static,
                        "position": position,
                        "quaternion": quaternion,
                    }

    def _expire_dynamic_tf(self, now: float) -> None:
        self._dynamic_tf = {
            child: transform
            for child, transform in self._dynamic_tf.items()
            if now - transform["received_at_s"]
            <= self.system.joint_safety.max_feedback_age_s
        }

    def snapshot(self) -> TelemetrySnapshot:
        with self._lock:
            now = monotonic()
            self._expire_dynamic_tf(now)
            relay, motors = self._relay, self._motors
            snapshot: TelemetrySnapshot = {
                "schema_version": TELEMETRY_PROTOCOL_VERSION,
                "captured_at_s": now,
                "joint_names": tuple(self.system.joint_safety.names),
                "signals": dict(self._signals),
                "eef_pose": self._eef,
                "transforms": [*self._static_tf.values(), *self._dynamic_tf.values()],
                "relay_status": relay,
                "motor_status": motors,
                "diagnostics": [],
            }
            errors = dict(self._errors)
        snapshot["diagnostics"] = [
            {**asdict(finding), "values": dict(finding.values)}
            for finding in self._diagnostics(now, relay, motors, errors)
        ]
        return snapshot

    def _diagnostics(self, now, relay, motors, errors) -> tuple[DiagnosticFinding, ...]:
        max_age_s = self.system.relay.max_status_age_s
        relay_finding = (
            relay_diagnostic(
                relay["payload"],
                age_s=freshness_age_s(relay["received_at_s"], now_s=now),
                max_age_s=max_age_s,
            )
            if relay is not None
            else DiagnosticFinding(
                "A1/Relay", DIAGNOSTIC_ERROR, "relay status unavailable"
            )
        )
        if (
            motors is None
            or freshness_age_s(motors["received_at_s"], now_s=now) > max_age_s
        ):
            motor_finding = DiagnosticFinding(
                "A1/Motors", DIAGNOSTIC_ERROR, "motor status unavailable or stale"
            )
        else:
            motor_finding = motor_diagnostic(
                motors["error_codes"],
                arm_joints=len(self.system.joint_safety.names),
                gripper_ignored_error_mask=self.system.relay.gripper_ignored_error_mask,
            )
        telemetry = DiagnosticFinding(
            name="A1/Telemetry",
            level=DIAGNOSTIC_ERROR if errors else DIAGNOSTIC_OK,
            message=(
                "; ".join(f"{key}: {value}" for key, value in sorted(errors.items()))
                if errors
                else "read-only telemetry healthy"
            ),
        )
        return relay_finding, motor_finding, telemetry


def _source_stamp_ns(message) -> int:
    stamp = getattr(getattr(message, "header", None), "stamp", None)
    if stamp is None:
        return 0
    return int(stamp.to_nsec())


def _frame_id(value: str, *, allow_empty: bool = False) -> str:
    if (
        not isinstance(value, str)
        or len(value.encode("utf-8")) > _MAX_FRAME_ID_LENGTH
        or (not value and not allow_empty)
    ):
        raise ValueError("invalid ROS frame ID")
    return value


def _pose_components(position, quaternion):
    return (
        require_finite_vector(
            (position.x, position.y, position.z), count=3, label="position"
        ),
        require_finite_vector(
            (quaternion.x, quaternion.y, quaternion.z, quaternion.w),
            count=4,
            label="quaternion",
        ),
    )


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / SYSTEM_CONFIG)
    args = parser.parse_args()
    system = load_system_config(args.config, repo_root=ROOT)
    if not system.observability.enabled:
        return 0

    configure_ros1_python(ROOT)
    import rospy

    rospy.init_node("a1_legacy_telemetry", anonymous=False, disable_rosout=True)
    node = LegacyTelemetryNode(system)
    node.subscribe(rospy)
    with TelemetryIpcServer(node.snapshot) as server:
        while not rospy.is_shutdown():
            server.handle_request()
    return 0
