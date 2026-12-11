#!/usr/bin/env python3
"""Inspect the A1 runtime and its read-only telemetry."""

from __future__ import annotations

from pathlib import Path

from embodied_ops import finish_checks

from galaxea_a1_runtime.runtime.telemetry_ipc import TelemetryIpcClient
from galaxea_a1_runtime.configuration.system import (
    SYSTEM_CONFIG,
    load_system_config,
)
from galaxea_a1_runtime.console import ArgumentParser
from galaxea_a1_runtime.runtime.a1_client import A1Client, A1ClientError
from galaxea_a1_runtime.runtime.health_checks import Check, add_check, add_level

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--require-execution", action="store_true")
    parser.add_argument("--system-config", type=Path, default=ROOT / SYSTEM_CONFIG)
    args = parser.parse_args()
    system = load_system_config(args.system_config, repo_root=ROOT)
    required = args.require_execution

    checks: list[Check] = []
    serial = Path(system.host.a1_serial)
    add_check(checks, "serial", serial.is_char_device(), str(serial), required=required)

    client = A1Client()
    try:
        status = client.status()
    except A1ClientError as exc:
        add_check(checks, "control_socket", False, str(exc), required=required)
    else:
        add_check(checks, "control_socket", True, str(client.socket_path))
        relay = status.get("relay_state")
        add_check(
            checks,
            "execution",
            status.get("readonly") is False and relay in ("LOCKED", "ACTIVE"),
            f"relay={relay}, read-only={status.get('readonly')}, "
            f"profile={status.get('profile')}, hz={status.get('hz')}",
            required=required or relay == "FAULT",
        )

    snapshot = TelemetryIpcClient().poll()
    add_check(
        checks,
        "telemetry",
        snapshot is not None
        and tuple(snapshot["joint_names"]) == system.joint_safety.names,
        "Expected joint names and a valid telemetry snapshot",
        required=required,
    )
    if snapshot is not None:
        for finding in snapshot["diagnostics"]:
            level = {0: "PASS", 1: "WARN", 2: "FAIL"}.get(finding["level"], "WARN")
            add_level(checks, finding["name"], level, finding["message"])

    return finish_checks(checks, json_output=args.json)


if __name__ == "__main__":
    raise SystemExit(main())
