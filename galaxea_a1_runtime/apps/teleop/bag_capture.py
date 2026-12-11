"""Read-only rosbag2 acquisition with durable operator episode boundaries."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import uuid

from embodied_ops.artifacts import atomic_write_text
from galaxea_a1_runtime.apps.cameras.ros2_pipeline import image_topic
from galaxea_a1_runtime.apps.cameras.ros2_tools import recording_topics
from galaxea_a1_runtime.apps.teleop.bag_contract import (
    CAPTURE_CONTRACT,
    COLOR_ROLES,
    MANIFEST_NAME,
    completed_part,
    config_fingerprint,
    source_topics,
    sync_path,
)
from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.observability import legacy_observation_topics
from galaxea_a1_runtime.runtime.ros2 import ROS2_IMAGE

FINALIZE_TIMEOUT_S = 30
BAG_PART_DURATION_S = 30
PART_SYNC_INTERVAL_S = 1.0
STORAGE_CONFIG_NAME = "storage-config.yaml"
# Lossless chunk compression for depth, JPEG and telemetry.
STORAGE_CONFIG = "compression: Zstd\ncompressionLevel: Default\n"
PREFLIGHT_ATTEMPTS = 3
PREFLIGHT_TIMEOUT_S = 6.0
PREFLIGHT_RETRY_S = 3.0


def require_source_topics_delivered(system) -> None:
    """Verify camera and robot streams from the recorder's ROS 2 namespace."""

    _require_topics_delivered(
        system, source_topics(system), attempts=PREFLIGHT_ATTEMPTS, label="Recording"
    )


def require_camera_topics_delivered(system) -> None:
    """Check the recording streams without starting any robot processes."""

    topics = {
        role: topic
        for role, topic in source_topics(system).items()
        if role in (*COLOR_ROLES, "depth")
    }
    _require_topics_delivered(system, topics, attempts=1, label="Recording camera")


def _require_topics_delivered(
    system, topics: dict[str, str], *, attempts: int, label: str
) -> None:
    repo = Path(__file__).resolve().parents[3]
    details = "probe did not run"
    for attempt in range(attempts):
        with tempfile.TemporaryDirectory(prefix="a1-telemetry-preflight-") as scratch:
            manifest = Path(scratch) / "preflight.json"
            manifest.write_text(json.dumps({"topics": topics}))
            result = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "host",
                    "--ipc",
                    "host",
                    "--user",
                    f"{os.getuid()}:{os.getgid()}",
                    "-v",
                    f"{scratch}:/check",
                    "-v",
                    f"{repo}:/workspace:ro",
                    "-e",
                    f"ROS_DOMAIN_ID={system.ros2.domain_id}",
                    "-e",
                    "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST",
                    "-e",
                    "ROS_LOG_DIR=/tmp/ros-log",
                    ROS2_IMAGE,
                    "python3",
                    "-m",
                    "galaxea_a1_runtime.apps.teleop.bag_probe",
                    "/check/preflight.json",
                    str(PREFLIGHT_TIMEOUT_S),
                ],
                capture_output=True,
                text=True,
                timeout=PREFLIGHT_TIMEOUT_S + 30,
            )
        if result.returncode == 0:
            return
        output = (result.stderr or result.stdout).strip().splitlines()
        details = output[-1] if output else f"probe exited {result.returncode}"
        if attempt + 1 < attempts:
            time.sleep(PREFLIGHT_RETRY_S)
    raise RuntimeError(f"{label} streams are unavailable in ROS 2 ({details})")


class BagCapture:
    """Own one recorder; all outcomes retain the raw files and manifest."""

    def __init__(self, config, *, experiment: str, task: str):
        self.config = config
        self.run_id = uuid.uuid4().hex
        self.root = (
            config.collection.dataset_root.parent
            / "recordings"
            / experiment
            / self.run_id
        )
        self.container = f"a1-collection-bag-{self.run_id}"
        self.process = None
        self.log = None
        self._synced_parts: set[Path] = set()
        self._next_sync = 0.0
        self.manifest = {
            "capture_contract": CAPTURE_CONTRACT,
            "bag_id": self.run_id,
            "experiment": experiment,
            "task": task,
            "config_sha256": config_fingerprint(config),
            "config_snapshots": {
                "teleop": config.path.read_text(),
                "system": config.system.path.read_text(),
            },
            "topics": source_topics(config.system),
            "clock": "ros_system_time",
            "automatic_export": True,
            "status": "preparing",
            "disposition": "interrupted",
        }

    def _write_manifest(self):
        path = self.root / MANIFEST_NAME
        atomic_write_text(
            path,
            json.dumps(self.manifest, indent=2, sort_keys=True) + "\n",
        )
        sync_path(path)
        sync_path(self.root)
        sync_path(self.root.parent)
        sync_path(self.root.parent.parent)

    def _sync_completed_parts(self) -> None:
        bag = self.root / "bag"
        for part in bag.glob("*.mcap"):
            if part in self._synced_parts or not completed_part(part):
                continue
            sync_path(part)
            sync_path(bag)
            sync_path(self.root)
            self._synced_parts.add(part)

    def start(self):
        self.root.mkdir(parents=True, exist_ok=False)
        atomic_write_text(self.root / STORAGE_CONFIG_NAME, STORAGE_CONFIG)
        self._write_manifest()
        repo = Path(__file__).resolve().parents[3]
        required = source_topics(self.config.system)
        topics = sorted(
            (
                set(required.values())
                | set(recording_topics(self.config.system))
                | {t for _, t, _ in legacy_observation_topics(self.config.system)}
            )
            - {image_topic(role) for role in COLOR_ROLES}
        )
        self.log = (self.root / "recorder.log").open("w")
        self.process = subprocess.Popen(
            [
                "docker",
                "run",
                "--rm",
                "--name",
                self.container,
                "--label",
                "io.galaxea.a1-runtime.managed=true",
                "--network",
                "host",
                "--ipc",
                "host",
                "--init",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-v",
                f"{self.root}:/recordings",
                "-v",
                f"{repo}:/workspace:ro",
                "-e",
                f"ROS_DOMAIN_ID={self.config.system.ros2.domain_id}",
                "-e",
                "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST",
                "-e",
                "ROS_LOG_DIR=/tmp/ros-log",
                ROS2_IMAGE,
                "ros2",
                "bag",
                "record",
                "--storage",
                "mcap",
                "--storage-config-file",
                f"/recordings/{STORAGE_CONFIG_NAME}",
                "--output",
                "/recordings/bag",
                "--max-bag-duration",
                str(BAG_PART_DURATION_S),
                "--disable-keyboard-controls",
                "--topics",
                *topics,
            ],
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + self.config.collection.ready_timeout_s
        while time.monotonic() < deadline:
            self.check()
            log = (self.root / "recorder.log").read_text()
            if all(
                f"Subscribed to topic '{topic}'" in log for topic in required.values()
            ):
                try:
                    subprocess.run(
                        [
                            "docker",
                            "exec",
                            self.container,
                            "/ros_entrypoint.sh",
                            "python3",
                            "-m",
                            "galaxea_a1_runtime.apps.teleop.bag_probe",
                            "/recordings/episode.json",
                            str(self.config.collection.ready_timeout_s),
                        ],
                        check=True,
                        stdout=self.log,
                        stderr=subprocess.STDOUT,
                        timeout=self.config.collection.ready_timeout_s + 5,
                    )
                except subprocess.CalledProcessError as exc:
                    raise RuntimeError(
                        "robot telemetry topics are not being delivered to the recorder; "
                        "restart the observation stack (just cameras stop, then "
                        "just cameras start) and retry"
                    ) from exc
                time.sleep(
                    max(
                        self.config.system.cameras.max_age_s,
                        self.config.system.joint_safety.max_feedback_age_s,
                    )
                )
                self.check()
                return
            time.sleep(0.05)
        raise RuntimeError(
            f"rosbag2 required subscriptions not ready; see {self.root / 'recorder.log'}"
        )

    def begin(self):
        self.check()
        self.manifest.update(status="recording", start_ns=time.time_ns())
        self._write_manifest()

    def check(self):
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError(
                f"rosbag2 recorder is not running; raw data retained at {self.root}"
            )
        now = time.monotonic()
        if now >= self._next_sync:
            self._sync_completed_parts()
            self._next_sync = now + PART_SYNC_INTERVAL_S

    def stop(self, disposition="interrupted"):
        if "end_ns" in self.manifest:
            return
        self.manifest.update(end_ns=time.time_ns(), disposition=str(disposition))
        finalized = False
        try:
            if self.process is not None:
                # Allow queued JPEGs and feedback after the operator's end boundary
                # to reach the bag before flushing the recorder.
                if disposition == "save" and self.process.poll() is None:
                    time.sleep(
                        max(
                            self.config.system.cameras.max_age_s,
                            self.config.system.joint_safety.max_feedback_age_s,
                            self.config.system.eef.max_feedback_age_s,
                        )
                    )
                subprocess.run(
                    ["docker", "kill", "--signal", "SIGINT", self.container],
                    capture_output=True,
                )
                try:
                    self.process.wait(timeout=FINALIZE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    subprocess.run(
                        ["docker", "stop", "--time", "5", self.container],
                        capture_output=True,
                    )
                    self.process.wait(timeout=10)
                self._sync_completed_parts()
                parts = tuple((self.root / "bag").glob("*.mcap"))
                closed = (
                    self.process.returncode == 0
                    and (self.root / "bag/metadata.yaml").is_file()
                    and bool(parts)
                    and all(part in self._synced_parts for part in parts)
                )
                if closed:
                    sync_path(self.root / "bag/metadata.yaml")
                    sync_path(self.root / "bag")
                finalized = closed
        finally:
            if self.log is not None:
                self.log.close()
            self.manifest["status"] = "finalized" if finalized else "incomplete"
            self._write_manifest()
        if not finalized:
            raise RuntimeError(
                f"rosbag2 did not finalize; raw data retained at {self.root}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the collection camera streams.")
    parser.add_argument("--system-config", required=True, type=Path)
    args = parser.parse_args()
    try:
        require_camera_topics_delivered(load_system_config(args.system_config))
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
