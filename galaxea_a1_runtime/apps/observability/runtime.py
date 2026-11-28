"""Start one part of the persistent ROS 2 observation stack."""

from __future__ import annotations

import argparse
from contextlib import suppress
import os
from pathlib import Path
import subprocess

from galaxea_a1_runtime.runtime.web_access import (
    AUTH_DIRECTORY,
    WEB_MOUNT,
    local_web_directory,
)
from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.configuration.paths import COLLECTION_TASKS_DIR
from galaxea_a1_runtime.observability import legacy_observation_topics
from galaxea_a1_runtime.runtime.local_ipc import process_state_root
from galaxea_a1_runtime.runtime.ros2 import ROS1_BRIDGE_IMAGE, ROS2_IMAGE

_MANAGED_LABEL = "io.galaxea.a1-runtime.managed=true"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    core = commands.add_parser("core")
    core.add_argument("bridge")
    core.add_argument("native")
    commands.add_parser("foxglove").add_argument("container")
    commands.add_parser("viser").add_argument("container")
    args = parser.parse_args()

    system = load_system_config(args.config)
    root = Path(__file__).resolve().parents[3]
    config = f"/workspace/{system.path.relative_to(root)}"
    common = [
        "--network",
        "host",
        "--ipc",
        "host",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{root}:/workspace:ro",
        "-e",
        f"ROS_DOMAIN_ID={system.ros2.domain_id}",
        "-e",
        "ROS_LOG_DIR=/tmp/ros-log",
        "-e",
        "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST",
        "-e",
        f"A1_SYSTEM_CONFIG_PATH={config}",
    ]
    if args.command == "foxglove":
        _run(
            args.container,
            common,
            ROS2_IMAGE,
            "ros2",
            "launch",
            "/workspace/scripts/apps/observability/foxglove.launch.py",
        )
        return 0

    state_root = process_state_root()
    state_root.mkdir(parents=True, exist_ok=True)
    with_session = [
        *common,
        "-v",
        f"{state_root}:/run/galaxea-a1-runtime:ro",
        "-e",
        "A1_PROCESS_STATE_ROOT=/run/galaxea-a1-runtime",
    ]
    if args.command == "viser":
        web_directory = local_web_directory()
        auth_directory = web_directory / AUTH_DIRECTORY
        if not auth_directory.is_dir():
            raise RuntimeError(
                "A1 Workspace credentials are missing. Run just web-setup."
            )
        web_access = [
            *with_session,
            "--restart",
            "unless-stopped",
            "-v",
            f"{auth_directory}:{WEB_MOUNT / AUTH_DIRECTORY}:rw",
        ]
        if system.operator_panel.control_enabled:
            web_access.extend(
                (
                    "-v",
                    f"{root / COLLECTION_TASKS_DIR}:/workspace/{COLLECTION_TASKS_DIR}:rw",
                )
            )
        _run(
            args.container,
            web_access,
            ROS2_IMAGE,
            "/opt/a1-viser/bin/python",
            "-m",
            "galaxea_a1_runtime.apps.teleop.viser_view",
            "--config",
            config,
        )
        return 0

    _run(
        args.bridge,
        [
            *common,
            "-e",
            "ROS_MASTER_URI=http://127.0.0.1:11311",
            "-e",
            "ROS_IP=127.0.0.1",
        ],
        ROS1_BRIDGE_IMAGE,
        *(value for entry in legacy_observation_topics(system) for value in entry),
    )
    try:
        _run(
            args.native,
            with_session,
            ROS2_IMAGE,
            "python3",
            "-m",
            "galaxea_a1_runtime.apps.observability.native",
            "--config",
            config,
        )
    except BaseException:
        with suppress(subprocess.CalledProcessError):
            subprocess.run(["docker", "rm", "-f", args.bridge], check=True)
        raise
    return 0


def _run(name: str, options: list[str], image: str, *command: str) -> None:
    subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--init",
            "--name",
            name,
            "--label",
            _MANAGED_LABEL,
            *options,
            image,
            *command,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


if __name__ == "__main__":
    raise SystemExit(main())
