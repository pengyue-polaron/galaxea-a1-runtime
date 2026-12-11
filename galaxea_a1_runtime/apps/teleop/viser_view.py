"""Subscribe to Teleop display telemetry and serve the Viser workspace."""

from __future__ import annotations

import argparse
from collections import deque
from functools import partial
from math import isfinite
from pathlib import Path
from threading import Lock, Thread
from time import monotonic, time_ns

from embodied_ops.foxglove import (
    foxglove_workflow_status,
    prepare_collection_action,
    prepare_collection_stop,
)

from galaxea_a1_runtime.apps.teleop.interaction import (
    A1_COLLECTION_INTERACTION,
    GUIDED_RECORDING_ACTION_IDS,
    GUIDED_REVIEW_ACTION_IDS,
)
from galaxea_a1_runtime.apps.teleop.leader_feedback import LeaderFeedback
from galaxea_a1_runtime.configuration.system import SystemConfig, load_system_config
from galaxea_a1_runtime.observability import observation_asset_uris
from galaxea_a1_runtime.runtime.operator_session import (
    OperatorSessionClient,
    OperatorSessionUnavailable,
)
from galaxea_a1_runtime.runtime.ros_feedback import ordered_joint_positions
from galaxea_a1_runtime.runtime.ros2 import camera_info_topic

_PLOT_SAMPLES = 300
# Operator Session stop waits up to 12 s for the collector to exit before replying.
_STOP_TIMEOUT_S = 15.0
_GRIPPER_NAME = ("gripper_stroke_mm",)
_PHASE_ACTIONS = {
    "ready": A1_COLLECTION_INTERACTION.start_action_ids,
    "recording": A1_COLLECTION_INTERACTION.recording_action_ids
    + GUIDED_RECORDING_ACTION_IDS,
    "review": GUIDED_REVIEW_ACTION_IDS,
}


class CollectionSession:
    def __init__(self, system: SystemConfig) -> None:
        timeout_s = system.observability.operator_session_timeout_s
        self.client = OperatorSessionClient(timeout_s=timeout_s)
        self.stop_client = OperatorSessionClient(
            timeout_s=max(timeout_s, _STOP_TIMEOUT_S)
        )
        self.enabled = system.operator_panel.control_enabled

    def status(self) -> dict:
        try:
            snapshot = self.client.status()
            return foxglove_workflow_status(snapshot)
        except (OperatorSessionUnavailable, RuntimeError, ValueError):
            return foxglove_workflow_status(
                None, error="Collection session unavailable"
            )

    def perform(self, action: str, run_id: str, revision: int) -> None:
        if not self.enabled:
            raise ValueError("Collection controls are disabled")
        snapshot = self.client.status()
        if (
            snapshot.get("run_id") != run_id
            or snapshot.get("input_revision") != revision
        ):
            raise ValueError("The collection gate changed. Review the current session.")
        if action == "stop":
            self.stop_client.stop(run_id=prepare_collection_stop(snapshot))
            return

        phase = snapshot.get("input_phase")
        if action not in _PHASE_ACTIONS.get(phase, ()):
            raise ValueError("Action is unavailable in this collection phase")
        request = prepare_collection_action(
            snapshot, action_id=action, expected_phase=phase
        )
        self.client.input(
            request.action_id,
            run_id=request.run_id,
            input_revision=request.input_revision,
        )


class TeleopTelemetry:
    def __init__(
        self, server, node, system: SystemConfig, session: CollectionSession
    ) -> None:
        from diagnostic_msgs.msg import DiagnosticArray
        from rcl_interfaces.msg import Log
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
        from tf2_msgs.msg import TFMessage

        self.system = system
        self.session = session
        self.clock_start = monotonic()
        self.lock = Lock()
        self.frames = {}
        self.camera_stamps = {}
        self.leader_feedback = LeaderFeedback()
        self.signals = {}
        self.events = deque(maxlen=80)
        self.transforms = {}
        self.samples = deque(maxlen=_PLOT_SAMPLES)
        self.sequence = 0
        self.diagnostic_at = 0.0
        self.diagnostics = []
        self.workflow = foxglove_workflow_status(None)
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
        self.robot_frame, self.robot = _robot(server, system)
        self.urdf_joints = tuple(
            self.joint_names.index(name)
            for name in self.robot.get_actuated_joint_names()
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
        observation = self.system.observability
        lifetime = 2 / observation.diagnostics_rate_hz
        with self.lock:
            measured = self._signal(self.arm_topics[0], now)
            workflow = self.workflow
            if now - self.workflow_at > 2 / observation.operator_panel_poll_rate_hz:
                workflow = foxglove_workflow_status(
                    None, error="Collection status unavailable"
                )
            return {
                "workflow": workflow,
                "control_enabled": self.session.enabled,
                "cameras": {
                    name: self._fresh_frame(name, now) is not None
                    for name in ("front", "wrist")
                },
                "devices": {
                    "front": self._camera_online("front", wall_ns),
                    "wrist": self._camera_online("wrist", wall_ns),
                    "leader": leader_positions is not None,
                    "follower": measured is not None,
                },
                "robot_live": measured is not None,
                "leader_positions": leader_positions,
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

    def _image(self, camera, message) -> None:
        data = bytes(message.data)
        if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
            with self.lock:
                self.frames[camera] = (monotonic(), data)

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
        import numpy as np

        now = monotonic()
        with self.lock:
            arms = tuple(self._signal(topic, now) for topic in self.arm_topics)
            grippers = tuple(self._signal(topic, now) for topic in self.gripper_topics)
            self.sequence += 1
            self.samples.append((self.sequence, now - self.clock_start, arms, grippers))
        measured = arms[0]
        self.robot_frame.visible = measured is not None
        if measured is not None:
            self.robot.update_cfg(
                np.array([measured[index] for index in self.urdf_joints])
            )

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
        workflow = self.session.status()
        with self.lock:
            self.workflow = workflow
            self.workflow_at = monotonic()


def _robot(server, system: SystemConfig):
    from viser.extras import ViserUrdf
    from yourdfpy import URDF

    urdf_path = system.eef_ik.urdf.resolve()
    allowed = set(observation_asset_uris(system))
    share = next(parent for parent in urdf_path.parents if parent.name == "share")

    def resolve_mesh(fname: str) -> str:
        if fname not in allowed:
            raise ValueError("URDF mesh is outside the configured asset set")
        mesh = (share / fname.removeprefix("package://")).resolve(strict=True)
        if not mesh.is_relative_to(share):
            raise ValueError("URDF mesh escapes its share directory")
        return str(mesh)

    server.scene.set_up_direction("+z")
    server.scene.add_grid("/floor", width=2, height=2, plane="xy")
    server.initial_camera.position = (1.1, 0.9, 0.65)
    server.initial_camera.look_at = (0, 0, 0.25)
    frame = server.scene.add_frame("/a1", show_axes=False, visible=False)
    robot = ViserUrdf(
        server,
        URDF.load(urdf_path, filename_handler=resolve_mesh),
        root_node_name="/a1",
    )
    if sorted(robot.get_actuated_joint_names()) != sorted(system.joint_safety.names):
        raise ValueError(
            "Viser URDF actuated joints differ from the System joint names"
        )
    return frame, robot


def main() -> int:
    import rclpy
    import viser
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
    server = None
    worker = None

    def spin() -> None:
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass

    try:
        server = viser.ViserServer(
            host="127.0.0.1", port=0, label="A1 model", verbose=False
        )
        server.gui.configure_theme(show_logo=False, show_share_button=False)
        session = CollectionSession(system)
        telemetry = TeleopTelemetry(server, node, system, session)
        worker = Thread(target=spin, name="a1-teleop-telemetry")
        worker.start()
        serve_workspace(system, telemetry, session, server.get_port())
    finally:
        rclpy.shutdown()
        if worker is not None:
            worker.join()
        node.destroy_node()
        if server is not None:
            server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
