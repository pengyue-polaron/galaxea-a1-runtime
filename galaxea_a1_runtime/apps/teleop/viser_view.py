"""Viser browser view of ROS 2 telemetry and the guarded collection session."""

from __future__ import annotations

import argparse
from collections import deque
from functools import partial
from html import escape
from io import BytesIO
from pathlib import Path
import signal
from threading import Lock
from time import monotonic

from embodied_ops.foxglove import (
    foxglove_workflow_status,
    prepare_collection_action,
    prepare_collection_stop,
)

from galaxea_a1_runtime.apps.teleop.interaction import A1_COLLECTION_INTERACTION
from galaxea_a1_runtime.configuration.system import SystemConfig, load_system_config
from galaxea_a1_runtime.observability import observation_asset_uris
from galaxea_a1_runtime.runtime.operator_session import (
    OperatorSessionClient,
    OperatorSessionUnavailable,
)
from galaxea_a1_runtime.runtime.ros_feedback import ordered_joint_positions

_PLOT_SAMPLES = 300
_COLORS = ("#509be8", "#eab544", "#ec725b")
_GRIPPER_NAME = ("gripper_stroke_mm",)


class CollectionControls:
    def __init__(self, gui, system: SystemConfig) -> None:
        self.session = OperatorSessionClient(
            timeout_s=system.observability.operator_session_timeout_s
        )
        self.control_enabled = system.operator_panel.control_enabled
        self.gui = gui
        self.gate = None
        self.buttons = []
        self.lock = Lock()
        with gui.add_folder("Collection") as self.folder:
            self.status = gui.add_html("")
            self.result = gui.add_text("Last action", "", disabled=True, visible=False)

    def refresh(self) -> None:
        try:
            snapshot = self.session.status()
            status = foxglove_workflow_status(snapshot)
        except (OperatorSessionUnavailable, RuntimeError, ValueError):
            self.status.content = "Waiting for a collection session."
            self._update_buttons(None, None)
            return
        if status["workflow"] != "collect":
            self.status.content = "Waiting for a collection session."
            self._update_buttons(None, None)
            return

        lines = [str(status["status_line"] or status["state"]), status["input_detail"]]
        for item in status["progress"]:
            progress = item["detail"] or item["phase"]
            if item["current"] is not None:
                count = str(item["current"])
                if item["total"] is not None:
                    count += f" / {item['total']}"
                progress = f"{count} {progress}".strip()
            lines.append(f"{item['label']} · {progress}")
        self.status.content = _lines(lines)

        if (
            not self.control_enabled
            or not status["active"]
            or status["state"] == "stopping"
        ):
            self._update_buttons(None, None)
            return
        gate = (
            status["run_id"],
            status["input_revision"],
            status["state"],
            status["input_phase"],
        )
        self._update_buttons(gate, snapshot)

    def _update_buttons(self, gate, snapshot) -> None:
        with self.lock:
            self._replace_buttons(gate, snapshot)

    def _replace_buttons(self, gate, snapshot) -> None:
        if gate == self.gate:
            return
        for button in self.buttons:
            button.remove()
        self.buttons.clear()
        self.gate = gate
        if gate is None:
            return

        with self.folder:
            phase = snapshot["input_phase"]
            phase_actions = {
                "ready": A1_COLLECTION_INTERACTION.start_action_ids,
                "recording": A1_COLLECTION_INTERACTION.recording_action_ids,
            }
            available = {item["id"] for item in snapshot["input_actions"]}.intersection(
                phase_actions.get(phase, ())
            )
            for action in A1_COLLECTION_INTERACTION.input_actions:
                if action.action_id in available:
                    request = prepare_collection_action(
                        snapshot, action_id=action.action_id, expected_phase=phase
                    )
                    button = self.gui.add_button(
                        action.label, color="red" if action.tone == "danger" else None
                    )
                    submit = partial(self._send, button, request)
                    if action.action_id in {"reset", "discard", "quit"}:
                        submit = partial(_confirm, action.label, submit)
                    button.on_click(submit)
                    self.buttons.append(button)
            if "quit" not in available:
                run_id = prepare_collection_stop(snapshot)
                button = self.gui.add_button("Stop session")
                button.on_click(
                    partial(
                        _confirm, "Stop session", partial(self._stop, button, run_id)
                    )
                )
                self.buttons.append(button)

    def _send(self, button, request, _event) -> None:
        self._submit(
            button,
            partial(
                self.session.input,
                request.action_id,
                run_id=request.run_id,
                input_revision=request.input_revision,
            ),
        )

    def _stop(self, button, run_id: str, _event) -> None:
        self._submit(button, partial(self.session.stop, run_id=run_id))

    def _submit(self, button, send) -> None:
        with self.lock:
            if button not in self.buttons or button.disabled:
                return
            button.disabled = True
        try:
            send()
            result = "Accepted"
        except (OperatorSessionUnavailable, RuntimeError, ValueError) as exc:
            result = f"Rejected · {exc}"
            with self.lock:
                if button in self.buttons:
                    button.disabled = False
        self.result.value = result
        self.result.visible = True


def _confirm(label, callback, event) -> None:
    if event.client is None:
        return
    gui = event.client.gui
    with gui.add_modal(label) as dialog:
        cancel = gui.add_button("Cancel")
        confirm = gui.add_button("Confirm", color="red")

    @cancel.on_click
    def cancel_action(_event) -> None:
        dialog.close()

    @confirm.on_click
    def confirm_action(confirm_event) -> None:
        dialog.close()
        callback(confirm_event)


class TeleopView:
    def __init__(self, server, node, system: SystemConfig) -> None:
        import numpy as np
        from diagnostic_msgs.msg import DiagnosticArray
        from rcl_interfaces.msg import Log
        from sensor_msgs.msg import CompressedImage, JointState

        self.system = system
        self.clock_start = monotonic()
        self.events = deque(maxlen=10)
        self.frames = {}
        self.signals = {}
        self.joint_names = system.joint_safety.names
        topics = system.observability.topics
        self.controls = CollectionControls(server.gui, system)

        with server.gui.add_folder("Cameras"):
            self.cameras = server.gui.add_html(
                "Waiting for fresh front and wrist images."
            )
            self.images = {
                topic: server.gui.add_image(
                    np.zeros((1, 1, 3), dtype=np.uint8),
                    label=label,
                    format="jpeg",
                    jpeg_quality=system.observability.jpeg_quality,
                    visible=False,
                )
                for topic, label in (
                    (topics.front_image, "Front"),
                    (topics.wrist_image, "Wrist"),
                )
            }
        with server.gui.add_folder("Robot and relay"):
            self.feedback = server.gui.add_html("Waiting for valid joint feedback.")
            self.diagnostics = server.gui.add_html("Waiting for diagnostics.")
        with server.gui.add_folder("Signals", expand_by_default=False):
            self.selected_joint = server.gui.add_dropdown("Joint", self.joint_names)
            self.joint_chart = _plot(
                server.gui, "Joint position (rad)", ("Measured", "Staged", "Forwarded")
            )
            self.gripper_chart = _plot(
                server.gui, "Gripper stroke (mm)", ("Measured", "Target", "Forwarded")
            )
        with server.gui.add_folder("ROS logs", expand_by_default=False):
            self.logs = server.gui.add_html("Waiting for ROS logs.")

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
        self.joint_history = deque(maxlen=_PLOT_SAMPLES)
        self.gripper_history = deque(maxlen=_PLOT_SAMPLES)

        self.robot_frame, self.robot = _robot(server, system)
        for topic in self.images:
            node.create_subscription(
                CompressedImage, topic, partial(self._image, topic), 1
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
        self.diagnostic_at = None
        observation = system.observability
        node.create_timer(1 / observation.image_rate_hz, self._show_images)
        node.create_timer(1 / observation.diagnostics_rate_hz, self._show_signals)
        node.create_timer(
            1 / observation.operator_panel_poll_rate_hz, self.controls.refresh
        )

    def _image(self, topic, message) -> None:
        self.frames[topic] = (monotonic(), message.data)

    def _show_images(self) -> None:
        import numpy as np
        from PIL import Image

        now = monotonic()
        for topic, handle in self.images.items():
            received, pending = self.frames.get(topic, (0.0, None))
            handle.visible = (
                topic in self.frames and now - received <= self.system.cameras.max_age_s
            )
            if not handle.visible or pending is None:
                continue
            self.frames[topic] = (received, None)
            try:
                with Image.open(BytesIO(pending)) as image:
                    handle.image = np.asarray(image.convert("RGB"))
            except (OSError, ValueError):
                self.frames.pop(topic, None)
                handle.visible = False
        self.cameras.visible = not all(
            handle.visible for handle in self.images.values()
        )

    def _joint(self, topic, names, message) -> None:
        try:
            positions = ordered_joint_positions(
                message, names, label=topic, allow_unnamed=False
            )
        except ValueError:
            self.signals.pop(topic, None)
            return
        self.signals[topic] = (monotonic(), positions)

    def _show_signals(self) -> None:
        import numpy as np

        now = monotonic()
        age_limit = self.system.joint_safety.max_feedback_age_s
        dof = len(self.joint_names)
        arms = tuple(
            self._signal(topic, now, age_limit, dof) for topic in self.arm_topics
        )
        grippers = tuple(
            self._signal(topic, now, age_limit, 1)[0] for topic in self.gripper_topics
        )
        measured = arms[0]
        self.robot_frame.visible = bool(np.isfinite(measured).all())
        self.feedback.content = (
            "Joint feedback is live."
            if self.robot_frame.visible
            else "Waiting for valid, fresh joint feedback."
        )
        if self.robot_frame.visible:
            by_name = dict(zip(self.joint_names, measured, strict=True))
            self.robot.update_cfg(
                np.array(
                    [by_name[name] for name in self.robot.get_actuated_joint_names()]
                )
            )

        elapsed = now - self.clock_start
        self.joint_history.append((elapsed, *arms))
        self.gripper_history.append((elapsed, *grippers))
        joint = self.joint_names.index(self.selected_joint.value)
        self.joint_chart.data = tuple(
            np.array(column)
            for column in zip(
                *(
                    (t, measured[joint], staged[joint], forwarded[joint])
                    for t, measured, staged, forwarded in self.joint_history
                ),
                strict=True,
            )
        )
        self.gripper_chart.data = tuple(
            np.array(column) for column in zip(*self.gripper_history, strict=True)
        )

        if (
            self.diagnostic_at is None
            or now - self.diagnostic_at
            > 2 / self.system.observability.diagnostics_rate_hz
        ):
            self.diagnostics.content = "Waiting for current diagnostics."

    def _signal(self, topic, now, age_limit, size):
        sample = self.signals.get(topic)
        if sample is None or now - sample[0] > age_limit:
            return (float("nan"),) * size
        return sample[1]

    def _diagnostics(self, message) -> None:
        self.diagnostic_at = monotonic()
        self.diagnostics.content = _lines(
            f"{entry.name} · {entry.message}" for entry in message.status
        )

    def _log(self, message) -> None:
        self.events.append(f"{message.name} · {message.msg}")
        self.logs.content = _lines(self.events)


def _lines(lines) -> str:
    return "<br>".join(escape(line) for line in lines if line)


def _plot(gui, title, labels):
    import numpy as np

    return gui.add_uplot(
        data=tuple(np.array([], dtype=np.float64) for _ in range(1 + len(labels))),
        series=(
            {},
            *(
                {"label": label, "stroke": color}
                for label, color in zip(labels, _COLORS, strict=True)
            ),
        ),
        scales={"x": {"time": False}},
        title=title,
        aspect=1.7,
    )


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
    from rclpy.signals import SignalHandlerOptions
    import viser

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    system = load_system_config(parser.parse_args().config)
    observation = system.observability
    if not observation.enabled:
        parser.error("System observability is disabled")

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node(
        "a1_teleop_viser", enable_rosout=False, start_parameter_services=False
    )
    server = None
    try:
        server = viser.ViserServer(
            host=observation.viser_bind,
            port=observation.viser_port,
            label="Galaxea A1 Teleop",
        )
        if server.get_port() != observation.viser_port:
            raise RuntimeError("Configured Viser port is already in use")
        TeleopView(server, node, system)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        print(
            f"A1 Teleop Viser ready at http://{observation.viser_bind}:{observation.viser_port}",
            flush=True,
        )
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if server is not None:
            server.stop()
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
