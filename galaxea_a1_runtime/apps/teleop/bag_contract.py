"""Identity, clocks, and durable file layout for native collection takes."""

from __future__ import annotations

import fcntl
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

from embodied_ops.export_queue import (
    MANIFEST_NAME,
    RECORDING_ID_RE,
    CollectionExportBusy,
    collection_export_lock,
    lock_recording,
    sync_path,
)
from galaxea_a1_runtime.lerobot.timing import LEGACY_DATASET_CAPTURE_CONTRACT
from galaxea_a1_runtime.schema import BAG_CAPTURE_CLOCK, BAG_CAPTURE_CONTRACT

CAPTURE_CONTRACT = BAG_CAPTURE_CONTRACT
LEGACY_CAPTURE_CONTRACTS = ("rosbag2_mcap_v1", LEGACY_DATASET_CAPTURE_CONTRACT)
CAPTURE_CLOCK = BAG_CAPTURE_CLOCK
COLOR_ROLES = ("front", "wrist")
IMAGE_ROLES = (*COLOR_ROLES, "depth")
STATE_ROLES = ("eef", "joints", "gripper")
ACTION_ROLES = ("action", "gripper_action")
TELEMETRY_SIGNALS = {
    "joints": "measured_joints",
    "gripper": "measured_gripper",
    "action": "forwarded_joints",
    "gripper_action": "forwarded_gripper",
    "requested_joints": "requested_joints",
    "staged_joints": "staged_joints",
    "requested_gripper": "requested_gripper",
}


def source_topics(system) -> dict[str, str]:
    return {
        "front": "camera/front",
        "wrist": "camera/wrist",
        **({"depth": "camera/front/depth_mm"} if system.cameras.front.depth else {}),
        "eef": "telemetry/eef_pose",
        **{role: f"telemetry/{key}" for role, key in TELEMETRY_SIGNALS.items()},
    }


def is_native_recording(path: Path, manifest: dict | None) -> bool:
    return (
        manifest is not None
        and manifest.get("capture_contract") == CAPTURE_CONTRACT
        and manifest.get("bag_id") == path.name
        and RECORDING_ID_RE.fullmatch(path.name) is not None
    )


def part_stem(index: int) -> str:
    return f"part-{index:04d}"


def part_paths(episode: Path, manifest: dict) -> tuple[Path, ...]:
    parts = manifest.get("parts")
    if (
        not isinstance(parts, list)
        or not parts
        or any(part != part_stem(index) for index, part in enumerate(parts))
    ):
        raise ValueError("raw manifest requires consecutive native parts")
    return tuple(
        episode / f"{part}.{extension}"
        for part in parts
        for extension in ("bin", "jsonl")
    )


@contextmanager
def capture_lock(episode: Path):
    """Guard an active take and recovery using the take directory's inode."""
    fd = os.open(episode, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def config_fingerprint(config) -> dict[str, str]:
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (("teleop", config.path), ("system", config.system.path))
    }


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = [
    "ACTION_ROLES",
    "CAPTURE_CLOCK",
    "CAPTURE_CONTRACT",
    "COLOR_ROLES",
    "IMAGE_ROLES",
    "LEGACY_CAPTURE_CONTRACTS",
    "MANIFEST_NAME",
    "STATE_ROLES",
    "TELEMETRY_SIGNALS",
    "CollectionExportBusy",
    "capture_lock",
    "collection_export_lock",
    "config_fingerprint",
    "file_digest",
    "is_native_recording",
    "lock_recording",
    "part_paths",
    "part_stem",
    "source_topics",
    "sync_path",
]
