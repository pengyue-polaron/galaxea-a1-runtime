"""Exclusive pick runtime ownership with optional idle LOCKED reuse."""

from __future__ import annotations

import json
import os
import subprocess
from contextlib import contextmanager

from galaxea_a1_runtime.runtime.a1_client import A1Client

from .calibration import sha256
from .pick_protocol import process_identity, write_json


def runtime_command(config, action, *args):
    return subprocess.run(
        [str(config.root / "scripts/runtime/a1_runtime.sh"), action, *args],
        cwd=config.root,
        env={**os.environ, "A1_SYSTEM_CONFIG_PATH": str(config.paths["system"])},
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout.strip()


def stop_resident(config, owner):
    marker = config.spool / "runtime_owner.json"
    if not marker.exists():
        return
    record = json.loads(marker.read_text())
    if record["owner"] != owner:
        raise RuntimeError("Resident runtime belongs to a different controller")
    runtime_command(config, "stop-owned-driver", *record["driver"])
    marker.unlink()


@contextmanager
def pick_runtime(config, job):
    owner = process_identity(os.getppid())
    service = json.loads((config.spool / "service.json").read_text())
    if service["pid"] != owner["pid"]:
        raise RuntimeError("Worker is not a child of the pick controller")
    marker = config.spool / "runtime_owner.json"
    receipt = {"owner": owner, "system_sha256": sha256(config.paths["system"])}
    if marker.exists():
        record = json.loads(marker.read_text())
        if (
            record["owner"] != owner
            or record["system_sha256"] != receipt["system_sha256"]
            or record["driver"] != runtime_command(config, "driver-identity").split()
        ):
            raise RuntimeError("Resident A1 runtime ownership or configuration changed")
        state = A1Client().status()
        if state["relay_state"] != "LOCKED" or state["readonly"]:
            raise RuntimeError("Resident A1 runtime must be writable and LOCKED")
    write_json(
        job / "runtime_owned.json",
        {"workflow": "pick/reset", "resident": config["keep_runtime_alive"]},
        exclusive=True,
    )
    if not marker.exists():
        driver = runtime_command(config, "start-exclusive-driver").split()
        try:
            write_json(marker, {**receipt, "driver": driver}, exclusive=True)
        except BaseException:
            runtime_command(config, "stop-owned-driver", *driver)
            raise
    success = False
    try:
        yield
        success = True
    finally:
        if not success or not config["keep_runtime_alive"]:
            stop_resident(config, owner)
