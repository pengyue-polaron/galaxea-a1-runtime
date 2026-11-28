"""Local demo UI on the existing supervised Operator Panel server."""

from __future__ import annotations
import argparse
from pathlib import Path
import signal
import sys

from embodied_ops.operator_panel import (
    PANEL_CATALOG_SCHEMA_VERSION,
    OperatorPanelApplication,
    PanelCapabilities,
    WorkflowLaunch,
    create_operator_panel_server,
    fetch_camera_health,
    select_field,
    text_field,
)
from .demo_config import load_demo_config
from .pick_config import load_pick_config
from galaxea_a1_runtime.configuration.system import load_system_config


class DemoAdapter:
    def __init__(self, config):
        self.config = config
        self.repo_root = config.root
        self.pick = load_pick_config(config.pick_config)
        self.system = load_system_config(self.pick.paths["system"])
        self.capabilities = PanelCapabilities(camera=self)

    def camera_health(self):
        return fetch_camera_health(self.system.web_preview.port)

    def catalog(self):
        return {
            "schema_version": PANEL_CATALOG_SCHEMA_VERSION,
            "product": {"brand": "GRASP STUDIO", "title": "Galaxea A1 · Live Demo"},
            "cameras": [
                {
                    "id": "agent",
                    "label": "AgentView",
                    "port": self.system.web_preview.port,
                    "path": "/agent.mjpg",
                },
                {
                    "id": "wrist",
                    "label": "Wrist",
                    "port": self.system.web_preview.port,
                    "path": "/wrist.mjpg",
                },
                {
                    "id": "pointcloud",
                    "label": "3D",
                    "port": self.config.pointcloud_port,
                    "path": "/",
                },
                {
                    "id": "grasp",
                    "label": "抓取位姿",
                    "port": self.config.grasp_port,
                    "path": "/",
                },
            ],
            "camera_controls": [],
            "workflows": [
                {
                    "id": "grasp-chat",
                    "label": "AI 对话",
                    "eyebrow": "AI",
                    "title": "说出你的目标",
                    "submit_label": "发送",
                    "fields": [
                        text_field("message", "指令", placeholder="帮我抓一下芒果")
                    ],
                },
                {
                    "id": "grasp-reset",
                    "label": "一键复位",
                    "eyebrow": "RESET",
                    "title": "恢复初始位置",
                    "submit_label": "复位",
                    "fields": [
                        select_field(
                            "action",
                            "动作",
                            [{"value": "reset", "label": "复位"}],
                            default="reset",
                        )
                    ],
                },
            ],
            "registrations": [],
            "configuration_types": [],
            "configuration_groups": [],
        }

    def build_launch(self, workflow, values):
        if not self.system.operator_panel.control_enabled:
            raise RuntimeError("System operator controls are disabled")
        command = [
            sys.executable,
            "-m",
            "galaxea_a1_runtime.apps.graspgenx.demo_frontend",
            "--config",
            str(self.config.path),
        ]
        if workflow == "grasp-chat" and set(values) == {"message"}:
            message = values["message"]
            if (
                not isinstance(message, str)
                or not message.strip()
                or len(message) > 2000
            ):
                raise ValueError("请输入不超过2000字的指令")
            command += ["--message", message]
        elif workflow == "grasp-reset" and values == {"action": "reset"}:
            command += ["--reset"]
        else:
            raise ValueError("Unknown demo workflow or arguments")
        return WorkflowLaunch(workflow=workflow, name=workflow, command=tuple(command))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_demo_config(args.config)
    adapter = DemoAdapter(config)
    app = OperatorPanelApplication(adapter)
    server = create_operator_panel_server(
        app,
        bind=adapter.system.operator_panel.bind,
        port=adapter.system.operator_panel.port,
        asset_root=Path(__file__).with_name("demo_assets"),
    )
    original = server.RequestHandlerClass

    class DemoHandler(original):
        def send_header(self, keyword, value):
            if keyword.lower() == "content-security-policy":
                value += "; frame-src http: https:"
            super().send_header(keyword, value)

    server.RequestHandlerClass = DemoHandler

    def stop(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, stop)
    print(
        f"Demo ready: http://0.0.0.0:{adapter.system.operator_panel.port}", flush=True
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        current = app.workflow.snapshot()
        if current["active"]:
            app.stop({"run_id": current["run_id"]})


if __name__ == "__main__":
    main()
