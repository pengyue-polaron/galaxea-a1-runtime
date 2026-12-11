"""Subscribe to A1 display telemetry and serve the unified Web Workspace."""

from __future__ import annotations

import argparse
from collections import deque
from functools import partial
import json
from math import isfinite
import os
from pathlib import Path
from threading import Lock, Thread
from time import monotonic, time_ns
import urllib.request

from embodied_ops.operator_panel import sanitize_workflow_status

from galaxea_a1_runtime.apps.teleop.leader_feedback import LeaderFeedback
from galaxea_a1_runtime.apps.teleop.twin import A1TwinManager
from galaxea_a1_runtime.configuration.system import SystemConfig, load_system_config
from galaxea_a1_runtime.runtime.operator_session import (
    OperatorSessionClient,
    OperatorSessionUnavailable,
)
from galaxea_a1_runtime.runtime.ros_feedback import ordered_joint_positions
from galaxea_a1_runtime.runtime.ros2 import camera_info_topic

_PLOT_SAMPLES = 300
_GRIPPER_NAME = ("gripper_stroke_mm",)
_DEFAULT_SKILL_URL = os.environ.get("A1_SKILL_SERVER_URL", "http://127.0.0.1:8780")


class _SkillProbe:
    def __init__(self, url: str) -> None:
        self._url = url.rstrip("/")
        self._lock = Lock()
        self._at = 0.0
        self._cached: dict = {"online": False, "backend": None, "url": self._url}

    def snapshot(self) -> dict:
        now = monotonic()
        with self._lock:
            if now - self._at < 1.5:
                return dict(self._cached)
        result: dict = {"online": False, "backend": None, "url": self._url}
        try:
            with urllib.request.urlopen(f"{self._url}/health", timeout=0.6) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    result = {
                        "online": bool(payload.get("ok", True)),
                        "backend": payload.get("backend"),
                        "url": self._url,
                    }
        except Exception:
            pass
        with self._lock:
            self._at = now
            self._cached = result
            return dict(result)


class TeleopTelemetry:
    def __init__(self, node, system: SystemConfig) -> None:
        from diagnostic_msgs.msg import DiagnosticArray
        from rcl_interfaces.msg import Log
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
        from tf2_msgs.msg import TFMessage

        self.system = system
        self.twin = A1TwinManager(system)
        self._skill_probe = _SkillProbe(_DEFAULT_SKILL_URL)
        self._session_client = OperatorSessionClient(
            timeout_s=system.observability.operator_session_timeout_s
        )
        self.control_enabled = bool(system.operator_panel.control_enabled)
        self.clock_start = monotonic()
        self.lock = Lock()
        self.frames = {}
        self.frame_times: dict[str, deque[float]] = {
            "front": deque(maxlen=60),
            "wrist": deque(maxlen=60),
        }
        self.camera_stamps = {}
        self.leader_feedback = LeaderFeedback()
        self.signals = {}
        self.events = deque(maxlen=80)
        self.transforms = {}
        self.samples = deque(maxlen=_PLOT_SAMPLES)
        self.sequence = 0
        self.diagnostic_at = 0.0
        self.diagnostics = []
        self.workflow = sanitize_workflow_status(None)
        self.workflow_at = 0.0
        self.joint_names = system.joint_safety.names

        topics = system.observability.topics
        self.arm_topics = (
            system.topics.joint_states,
            topics.staged_joint_state,
            topics.host_joint_state,
        )
        self.gripper_topics = (
            topics.gripper_feedback_state,
            topics.gripper_target_state,
            topics.gripper_command_state,
        )

        for camera, topic in (
            ("front", topics.front_image),
            ("wrist", topics.wrist_image),
        ):
            node.create_subscription(
                CompressedImage, topic, partial(self._image, camera), 1
            )
            node.create_subscription(
                CameraInfo,
                camera_info_topic(camera),
                partial(self._camera_info, camera),
                qos_profile_sensor_data,
            )
        for topic in (*self.arm_topics, *self.gripper_topics):
            names = self.joint_names if topic in self.arm_topics else _GRIPPER_NAME
            node.create_subscription(
                JointState, topic, partial(self._joint, topic, names), 1
            )
        node.create_subscription(
            DiagnosticArray, topics.diagnostics, self._diagnostics, 1
        )
        node.create_subscription(Log, "/rosout", self._log, 10)
        node.create_subscription(TFMessage, "/tf", partial(self._tf, False), 10)
        retained = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(
            TFMessage, "/tf_static", partial(self._tf, True), retained
        )

        observation = system.observability
        node.create_timer(1 / observation.diagnostics_rate_hz, self._sample)
        node.create_timer(
            1 / observation.operator_panel_poll_rate_hz, self._poll_workflow
        )

    def current_frame(self, camera: str, now: float):
        with self.lock:
            return self._fresh_frame(camera, now)

    def _fresh_frame(self, camera: str, now: float):
        frame = self.frames.get(camera)
        if frame is not None and now - frame[0] <= self.system.cameras.max_age_s:
            return frame
        return None

    def status(self) -> dict:
        now = monotonic()
        wall_ns = time_ns()
        leader_positions = self.leader_feedback.sample(
            max_age_s=self.system.joint_safety.max_feedback_age_s
        )
        skill_info = self._skill_probe.snapshot()
        observation = self.system.observability
        lifetime = 2 / observation.diagnostics_rate_hz
        with self.lock:
            measured = self._signal(self.arm_topics[0], now)
            workflow = self.workflow
            if now - self.workflow_at > 2 / observation.operator_panel_poll_rate_hz:
                workflow = sanitize_workflow_status(
                    None, error="Collection status unavailable"
                )
            leader_live = leader_positions is not None
            follower_live = measured is not None
            status_groups = [
                {
                    "label": "SO Leader",
                    "badges": [
                        {
                            "text": "Live feedback" if leader_live else "No feedback",
                            "tone": "ok" if leader_live else "neutral",
                        }
                    ],
                },
                {
                    "label": "A1 Follower",
                    "badges": [
                        {
                            "text": "Live feedback" if follower_live else "No feedback",
                            "tone": "ok" if follower_live else "neutral",
                        }
                    ],
                },
                {
                    "label": "Skill Server",
                    "badges": [
                        {
                            "text": (
                                f"Online ({skill_info.get('backend') or 'ready'})"
                                if skill_info["online"]
                                else "Offline"
                            ),
                            "tone": "ok" if skill_info["online"] else "neutral",
                        }
                    ],
                },
            ]
            return {
                "status_groups": status_groups,
                "workflow": workflow,
                "control_enabled": self.control_enabled,
                "cameras": {
                    name: self._camera_state(name, now, wall_ns)
                    for name in ("front", "wrist")
                },
                "devices": {
                    "front": self._camera_online("front", wall_ns),
                    "wrist": self._camera_online("wrist", wall_ns),
                    "leader": leader_live,
                    "follower": follower_live,
                },
                "robot_live": follower_live,
                "leader_positions": leader_positions,
                "skill_server": skill_info,
                "twin": self.twin.evaluate(),
                "diagnostics": self.diagnostics
                if now - self.diagnostic_at <= lifetime
                else [],
                "logs": list(self.events),
                "transforms": [
                    {
                        "parent": parent,
                        "child": child,
                        "static": static,
                        "position": position,
                        "quaternion": quaternion,
                    }
                    for child, (
                        parent,
                        static,
                        received,
                        position,
                        quaternion,
                    ) in sorted(self.transforms.items())
                    if static
                    or now - received <= self.system.joint_safety.max_feedback_age_s
                ],
            }

    def signal_samples(self, after: int) -> dict:
        with self.lock:
            return {
                "joints": self.joint_names,
                "latest": self.sequence,
                "oldest": self.samples[0][0] if self.samples else 0,
                "samples": [
                    sample
                    for sample in self.samples
                    if after < sample[0] or after > self.sequence
                ],
            }

    def _camera_info(self, camera, message) -> None:
        stamp = message.header.stamp
        source_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if (
            message.width > 0
            and message.height > 0
            and 0 <= time_ns() - source_ns <= self.system.cameras.max_age_s * 1e9
        ):
            with self.lock:
                if source_ns > self.camera_stamps.get(camera, 0):
                    self.camera_stamps[camera] = source_ns

    def _camera_online(self, camera: str, now_ns: int) -> bool:
        source_ns = self.camera_stamps.get(camera)
        return source_ns is not None and (
            0 <= now_ns - source_ns <= self.system.cameras.max_age_s * 1e9
        )

    def _camera_state(self, camera: str, now: float, now_ns: int) -> dict:
        entry = self.frames.get(camera)
        max_age = self.system.cameras.max_age_s
        age_s = round(max(0.0, now - entry[0]), 3) if entry is not None else None
        live = entry is not None and (now - entry[0]) <= max_age
        online = self._camera_online(camera, now_ns)
        preview_fps: float | None = None
        if live:
            times = self.frame_times.get(camera)
            if times:
                cutoff = now - 2.0
                while times and times[0] < cutoff:
                    times.popleft()
                if len(times) >= 2:
                    span = times[-1] - times[0]
                    if span > 0.05:
                        preview_fps = round((len(times) - 1) / span, 2)
        return {
            "live": live,
            "online": online,
            "preview_fps": preview_fps,
            "age_s": age_s,
        }

    def _image(self, camera, message) -> None:
        data = bytes(message.data)
        if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
            now = monotonic()
            with self.lock:
                self.frames[camera] = (now, data)
                times = self.frame_times.get(camera)
                if times is not None:
                    times.append(now)

    def _joint(self, topic, names, message) -> None:
        try:
            positions = ordered_joint_positions(
                message, names, label=topic, allow_unnamed=False
            )
        except ValueError:
            with self.lock:
                self.signals.pop(topic, None)
            return
        with self.lock:
            self.signals[topic] = (monotonic(), positions)

    def _signal(self, topic, now):
        sample = self.signals.get(topic)
        if (
            sample is not None
            and now - sample[0] <= self.system.joint_safety.max_feedback_age_s
        ):
            return sample[1]
        return None

    def _sample(self) -> None:
        now = monotonic()
        with self.lock:
            arms = tuple(self._signal(topic, now) for topic in self.arm_topics)
            grippers = tuple(self._signal(topic, now) for topic in self.gripper_topics)
            self.sequence += 1
            self.samples.append((self.sequence, now - self.clock_start, arms, grippers))
        self.twin.update_live_joints(arms[0])

    def _diagnostics(self, message) -> None:
        statuses = [
            {
                "name": entry.name,
                "level": int(entry.level)
                if isinstance(entry.level, int)
                else entry.level[0],
                "message": entry.message,
                "hardware_id": entry.hardware_id,
                "values": {pair.key: pair.value for pair in entry.values},
            }
            for entry in message.status
        ]
        with self.lock:
            self.diagnostics = statuses
            self.diagnostic_at = monotonic()

    def _log(self, message) -> None:
        entry = {
            "name": message.name,
            "level": message.level,
            "message": message.msg,
            "seconds": message.stamp.sec + message.stamp.nanosec / 1e9,
        }
        with self.lock:
            self.events.append(entry)

    def _tf(self, static, message) -> None:
        received = monotonic()
        with self.lock:
            for transform in message.transforms:
                translation = transform.transform.translation
                rotation = transform.transform.rotation
                position = (translation.x, translation.y, translation.z)
                quaternion = (rotation.x, rotation.y, rotation.z, rotation.w)
                if all(isfinite(value) for value in (*position, *quaternion)):
                    self.transforms[transform.child_frame_id] = (
                        transform.header.frame_id,
                        static,
                        received,
                        position,
                        quaternion,
                    )

    def _poll_workflow(self) -> None:
        try:
            snapshot = self._session_client.status()
            workflow = sanitize_workflow_status(snapshot)
        except (OperatorSessionUnavailable, RuntimeError, ValueError):
            workflow = sanitize_workflow_status(
                None, error="Collection session unavailable"
            )
        with self.lock:
            self.workflow = workflow
            self.workflow_at = monotonic()


def main() -> int:
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.signals import SignalHandlerOptions

    from galaxea_a1_runtime.apps.teleop.viser_workspace import serve_workspace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    system = load_system_config(parser.parse_args().config)
    if not system.observability.enabled:
        parser.error("System observability is disabled")

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node(
        "a1_teleop_viser", enable_rosout=False, start_parameter_services=False
    )
    worker = None

    def spin() -> None:
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass

    try:
        telemetry = TeleopTelemetry(node, system)
        worker = Thread(target=spin, name="a1-teleop-telemetry")
        worker.start()
        serve_workspace(system, telemetry)
    finally:
        rclpy.shutdown()
        if worker is not None:
            worker.join()
        node.destroy_node()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
