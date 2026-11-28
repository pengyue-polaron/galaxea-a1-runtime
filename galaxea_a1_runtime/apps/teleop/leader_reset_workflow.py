"""Run the supervised, leader-only reset after the operator starts it."""

from __future__ import annotations

import signal
import subprocess
from pathlib import Path
from threading import Event

from embodied_ops.operator_panel import announce_input

from galaxea_a1_runtime.apps.reset.progress import ResetProgress
from galaxea_a1_runtime.apps.teleop.leader_inspect import require_free_leader_port
from galaxea_a1_runtime.apps.teleop.reset_config import load_home_pose
from galaxea_a1_runtime.configuration.paths import TELEOP_CONFIG
from galaxea_a1_runtime.console import failure, success
from galaxea_a1_runtime.teleop.config import load_teleop_config


class ResetStopped(KeyboardInterrupt):
    pass


def main() -> int:
    root = Path(__file__).resolve().parents[3]
    config = load_teleop_config(root / TELEOP_CONFIG, repo_root=root)
    pose = load_home_pose(config.reset.config, teleop=config)
    if not pose.leader.enabled:
        failure("Leader reset is disabled.")
        return 1
    try:
        announce_input(("move",), phase="ready", detail="Ready for leader-only reset.")
        if input("Start leader reset? ").strip() != "start":
            return 130
        stop = Event()

        def request_stop(_signal, _frame):
            stop.set()

        def check_stop() -> None:
            if stop.is_set():
                raise ResetStopped("Leader reset stopped.")

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
        from galaxea_a1_runtime.apps.teleop.reset_leader import reset_leader_home

        require_free_leader_port(config.leader.port)
        reset_leader_home(pose, ResetProgress(("Leader",)), check_stop=check_stop)
        if stop.is_set():
            success("Stopped. Leader torque is off.")
            return 130
        success("Leader reset complete. Torque is off.")
        return 0
    except ResetStopped:
        success("Leader reset stopped.")
        return 130
    except (KeyboardInterrupt, EOFError):
        return 130
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        failure(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
