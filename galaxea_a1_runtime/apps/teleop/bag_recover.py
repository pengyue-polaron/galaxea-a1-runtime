"""Reindex finalized MCAP parts from an interrupted collection."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from embodied_ops.artifacts import atomic_output_directory
import yaml

from galaxea_a1_runtime.apps.teleop.bag_contract import (
    CAPTURE_CONTRACT,
    MANIFEST_NAME,
    completed_part,
    config_fingerprint,
    source_topics,
    sync_path,
)
from galaxea_a1_runtime.collection import validate_experiment_name
from galaxea_a1_runtime.runtime.ros2 import ROS2_IMAGE
from galaxea_a1_runtime.teleop.config import default_config_path, load_teleop_config


def recover_bag(episode: Path, *, config) -> Path:
    episode = episode.resolve(strict=True)
    manifest = json.loads((episode / MANIFEST_NAME).read_text())
    bag_id = manifest.get("bag_id")
    if (
        manifest.get("capture_contract") != CAPTURE_CONTRACT
        or not isinstance(bag_id, str)
        or re.fullmatch(r"[0-9a-f]{32}", bag_id) is None
        or type(manifest.get("start_ns")) is not int
        or manifest.get("clock") != "ros_system_time"
        or manifest.get("topics")
        not in (
            source_topics(config.system),
            source_topics(config.system, compressed_color=False),
        )
        or manifest.get("config_sha256") != config_fingerprint(config)
    ):
        raise ValueError(
            "Recovery requires a started collection and its recorded configuration."
        )
    if manifest.get("status") == "finalized" and manifest.get("disposition") == "save":
        raise ValueError("This saved bag is already finalized; use bag-export.")
    active = subprocess.run(
        [
            "docker",
            "ps",
            "--filter",
            f"name=^/a1-collection-bag-{bag_id}$",
            "--format",
            "{{.Names}}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    if active.stdout.strip():
        raise ValueError("The source recorder is still running.")

    parts = {}
    for path in (episode / "bag").glob("*.mcap"):
        match = re.fullmatch(r".+_([0-9]+)\.mcap", path.name)
        if match is None or int(match[1]) in parts:
            raise ValueError(f"Unexpected MCAP part name: {path.name}")
        parts[int(match[1])] = path
    files = [parts[index] for index in sorted(parts)]
    intact = []
    for index, part in enumerate(files):
        if parts.get(index) != part or not completed_part(part):
            break
        intact.append(part)
    if not intact:
        raise ValueError("No finalized MCAP part could be recovered.")
    experiment = validate_experiment_name(manifest["experiment"])
    output = (
        config.collection.dataset_root.parent
        / "recovered_recordings"
        / experiment
        / bag_id
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output_directory(output, overwrite=False) as staging:
        bag = staging / "bag"
        bag.mkdir()
        for part in intact:
            os.link(part, bag / part.name)
            sync_path(bag / part.name)
        subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-e",
                "ROS_LOG_DIR=/tmp/ros-log",
                "-v",
                f"{bag}:/bag",
                ROS2_IMAGE,
                "ros2",
                "bag",
                "reindex",
                "-s",
                "mcap",
                "/bag",
            ],
            check=True,
        )
        metadata_path = bag / "metadata.yaml"
        metadata = yaml.safe_load(metadata_path.read_text())[
            "rosbag2_bagfile_information"
        ]
        counts = {
            row["topic_metadata"]["name"]: row["message_count"]
            for row in metadata["topics_with_message_count"]
        }
        if missing := [
            topic for topic in manifest["topics"].values() if not counts.get(topic)
        ]:
            raise ValueError(f"Recovered MCAP parts lack required streams: {missing}")
        end_ns = (
            metadata["starting_time"]["nanoseconds_since_epoch"]
            + metadata["duration"]["nanoseconds"]
        )
        # Reserve the same kind of trailing neighborhood as a graceful stop.
        tail_ns = round(
            1e9
            * max(
                config.system.cameras.max_age_s,
                config.system.joint_safety.max_feedback_age_s,
                config.system.eef.max_feedback_age_s,
            )
        )
        cutoff = min(manifest.get("end_ns", end_ns), end_ns - tail_ns)
        if cutoff <= manifest["start_ns"]:
            raise ValueError("No recording interval remains in the finalized parts.")
        manifest.update(
            end_ns=cutoff,
            status="finalized",
            disposition="save",
            recovery={
                "source": str(episode),
                "retained": [path.name for path in intact],
                "omitted": [path.name for path in files if path not in intact],
            },
        )
        target = staging / MANIFEST_NAME
        target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        for path in (metadata_path, target, bag, staging):
            sync_path(path)
    sync_path(output.parent)
    return output


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--config", type=Path, default=default_config_path(root))
    args = parser.parse_args()
    config = load_teleop_config(args.config, repo_root=root)
    print(recover_bag(args.episode, config=config))


if __name__ == "__main__":
    main()
