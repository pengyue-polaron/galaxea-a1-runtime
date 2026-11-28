"""Exclusive pick runtime ownership, with optional idle LOCKED reuse."""

from __future__ import annotations
from contextlib import contextmanager
import json
import os
import subprocess

from .calibration import sha256
from .pick_protocol import process_identity, write_json

RUNTIME_CONTAINERS = (
    "a1-joint-runtime-driver",
    "a1-joint-runtime-joint-tracker-staged",
    "a1-joint-runtime-command-relay",
)


def ownership(system, root, *, allow_runtime=False):
    from galaxea_a1_runtime.runtime.ros1_env import configure_ros1_python

    configure_ros1_python(root)
    import rosgraph

    publishers, _, _ = rosgraph.Master("/grasp_pick_preflight").getSystemState()
    control = {
        system.topics.joint_target,
        system.topics.gripper_target,
        system.topics.motion_enable,
    }
    busy = {topic: nodes for topic, nodes in publishers if topic in control and nodes}
    if busy:
        raise RuntimeError(f"Another command owner is active: {busy}")
    running = subprocess.check_output(
        ["docker", "ps", "--format", "{{.Names}}"], text=True
    ).splitlines()
    if not allow_runtime and any(
        name.startswith("a1-joint-runtime-") for name in running
    ):
        raise RuntimeError(
            "Existing joint runtime is not owned by this pick controller"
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


@contextmanager
def pick_runtime(config, system, job):
    owner = process_identity(os.getppid())
    service = json.loads((config.spool / "service.json").read_text())
    if service["pid"] != owner["pid"]:
        raise RuntimeError("Worker is not a child of the pick controller")
    marker = config.spool / "runtime_owner.json"
    attached = False
    if marker.exists():
        record = json.loads(marker.read_text())
        if (
            record["owner"] != owner
            or record["system_sha256"] != sha256(config.paths["system"])
            or record["containers"] != container_ids()
            or len(record["containers"]) != len(RUNTIME_CONTAINERS)
        ):
            raise RuntimeError(
                "Resident runtime ownership/configuration changed; stop it before restarting"
            )
        attached = True
    ownership(system, config.root, allow_runtime=attached)
    write_json(
        job / "runtime_owned.json",
        {"workflow": "pick/reset", "resident": config["keep_runtime_alive"]},
        exclusive=True,
    )
    success = False
    try:
        if not attached:
            runtime_command(config, "services")
            ids = container_ids()
            if len(ids) != len(RUNTIME_CONTAINERS):
                raise RuntimeError("Incomplete pick runtime startup")
            write_json(
                marker,
                {
                    "owner": owner,
                    "system_sha256": sha256(config.paths["system"]),
                    "containers": ids,
                },
                exclusive=True,
            )
        else:
            print("[PASS] Reusing this controller's idle runtime", flush=True)
        yield
        success = True
    finally:
        if not success or not config["keep_runtime_alive"]:
            if marker.exists():
                stop_resident(config, owner)
            else:
                runtime_command(config, "stop")
