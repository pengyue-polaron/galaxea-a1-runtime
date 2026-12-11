"""Exclusive pick runtime ownership, with optional idle LOCKED reuse."""

from __future__ import annotations
import json
import os
import subprocess


RUNTIME_CONTAINERS = (
    "a1-joint-runtime-driver",
    "a1-joint-runtime-joint-tracker-staged",
    "a1-joint-runtime-command-relay",
)


def container_ids():
    rows = subprocess.check_output(
        ["docker", "ps", "--no-trunc", "--format", "{{.Names}} {{.ID}}"], text=True
    )
    return {
        name: identifier
        for name, identifier in (r.split() for r in rows.splitlines())
        if name in RUNTIME_CONTAINERS
    }


def runtime_command(config, action):
    subprocess.run(
        [str(config.root / "scripts/runtime/a1_joint_runtime.sh"), action],
        cwd=config.root,
        env={**os.environ, "A1_SYSTEM_CONFIG_PATH": str(config.paths["system"])},
        check=True,
    )


def stop_resident(config, owner):
    marker = config.spool / "runtime_owner.json"
    if not marker.exists():
        return
    record = json.loads(marker.read_text())
    if record["owner"] != owner:
        raise RuntimeError("Resident runtime belongs to a different controller")
    current = container_ids()
    if any(
        record["containers"].get(name) != identifier
        for name, identifier in current.items()
    ):
        raise RuntimeError("Runtime containers were replaced by another owner")
    runtime_command(config, "stop")
    marker.unlink(missing_ok=True)


def pick_runtime(config, system, job):
    raise RuntimeError("Live GraspGenX requires the Wave 2 control bridge migration.")
