"""Shared identity and topic contract for authoritative collection bags."""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import re
from time import monotonic, sleep

from galaxea_a1_runtime.apps.cameras.ros2_pipeline import (
    CAMERA_NAMESPACE,
    image_topic,
    recording_color_topic,
)

from galaxea_a1_runtime.schema import BAG_CAPTURE_CONTRACT

CAPTURE_CONTRACT = BAG_CAPTURE_CONTRACT
MANIFEST_NAME = "episode.json"
COLOR_ROLES = ("front", "wrist")
MCAP_MAGIC = b"\x89MCAP0\r\n"


class CollectionExportBusy(RuntimeError):
    """Collection or another export already owns the processing lock."""


@contextmanager
def collection_export_lock(data_root: Path, *, wait_s: float = 0):
    data_root.mkdir(parents=True, exist_ok=True)
    with (data_root / ".collection-export.lock").open("a") as lock:
        deadline = monotonic() + wait_s
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                if monotonic() >= deadline:
                    raise CollectionExportBusy(
                        "Collection or dataset export is already using the data pipeline."
                    ) from exc
                sleep(0.1)
        yield


@contextmanager
def lock_recording(data_root: Path, bag_id: str, *, exclusive: bool = False):
    if not isinstance(bag_id, str) or re.fullmatch(r"[0-9a-f]{32}", bag_id) is None:
        raise ValueError("invalid raw bag identity")
    folder = data_root / ".bag-recording-locks"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{bag_id}.lock").open("a") as lock:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(lock.fileno(), mode | fcntl.LOCK_NB)
        yield


def source_topics(system, *, compressed_color: bool = True) -> dict[str, str]:
    topics = system.topics
    mirrors = system.observability.topics
    color_topic = recording_color_topic if compressed_color else image_topic
    result = {
        "front": color_topic("front"),
        "wrist": color_topic("wrist"),
        "joints": topics.joint_states,
        "eef": topics.eef_pose,
        "gripper": mirrors.gripper_feedback_state,
        "action": topics.joint_target,
        "gripper_action": mirrors.gripper_target_state,
    }
    if system.cameras.front.depth:
        result["depth"] = f"{CAMERA_NAMESPACE}/front/aligned_depth_to_color/image_raw"
    return result


def source_message_type(role: str, topic: str) -> str:
    if role in COLOR_ROLES:
        if topic == recording_color_topic(role):
            return "sensor_msgs/msg/CompressedImage"
        return "sensor_msgs/msg/Image"
    if role == "depth":
        return "sensor_msgs/msg/Image"
    if role == "eef":
        return "geometry_msgs/msg/PoseStamped"
    return "sensor_msgs/msg/JointState"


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


def completed_part(path: Path) -> bool:
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        if size < 2 * len(MCAP_MAGIC):
            return False
        stream.seek(-len(MCAP_MAGIC), os.SEEK_END)
        return stream.read(len(MCAP_MAGIC)) == MCAP_MAGIC


def sync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
