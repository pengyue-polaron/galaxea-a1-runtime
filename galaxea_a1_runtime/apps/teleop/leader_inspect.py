"""Read leader encoders with torque off, without configuring any motor."""

from __future__ import annotations

from math import isfinite
from pathlib import Path
import subprocess
import time

from galaxea_a1_runtime.apps.teleop.leader_feedback import report_leader_feedback
from galaxea_a1_runtime.configuration.paths import TELEOP_CONFIG
from galaxea_a1_runtime.console import failure, success
from galaxea_a1_runtime.teleop.config import load_teleop_config


def require_free_leader_port(port_name: str) -> Path:
    port = Path(port_name).resolve(strict=True)
    if not port.is_char_device():
        raise RuntimeError("The configured SO Leader port is unavailable.")
    in_use = subprocess.run(
        ["fuser", str(port)], capture_output=True, text=True, timeout=2
    )
    if in_use.returncode != 1 or in_use.stderr:
        raise RuntimeError("Could not confirm that the SO Leader port is free.")
    return port


def main() -> int:
    from lerobot_teleoperator_galaxea_a1_so_leader import (
        GalaxeaA1SOLeader,
        GalaxeaA1SOLeaderConfig,
    )

    root = Path(__file__).resolve().parents[3]
    config = load_teleop_config(root / TELEOP_CONFIG, repo_root=root)
    try:
        port = require_free_leader_port(config.leader.port)
        leader = GalaxeaA1SOLeader(
            GalaxeaA1SOLeaderConfig(
                id=config.leader.id,
                port=str(port),
                motor_write_retries=config.leader.motor_write_retries,
            )
        )
        # The bus handshake only pings and reads. The plugin's connect method
        # would configure the motors, and its disconnect normally disables torque.
        bus = leader.bus
        bus.connect()
        try:
            motors = set(bus.motors)
            observation = config.system.observability
            interval = min(
                1 / observation.diagnostics_rate_hz,
                config.system.joint_safety.max_feedback_age_s / 2,
            )
            announced = False
            with report_leader_feedback(enabled=True, interval_s=interval) as publish:
                while True:
                    torque = bus.sync_read("Torque_Enable", normalize=False)
                    if set(torque) != motors or any(
                        value != 0 for value in torque.values()
                    ):
                        raise RuntimeError(
                            "Cannot inspect with missing or enabled torque flags."
                        )
                    positions = leader.get_action()
                    if not all(isfinite(value) for value in positions.values()):
                        raise RuntimeError(
                            "SO Leader returned an invalid encoder reading."
                        )
                    publish(positions)
                    if not announced:
                        success(
                            "Read-only SO Leader feedback ready. All torque flags are off."
                        )
                        announced = True
                    time.sleep(interval)
        finally:
            bus.disconnect(disable_torque=False)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        failure(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
