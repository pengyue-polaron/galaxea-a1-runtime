"""Recover the contiguous closed prefix of a native raw episode."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil

from embodied_ops.artifacts import atomic_output_directory

from galaxea_a1_runtime.apps.teleop.bag_contract import (
    CAPTURE_CLOCK,
    CAPTURE_CONTRACT,
    MANIFEST_NAME,
    capture_lock,
    config_fingerprint,
    part_stem,
    source_topics,
    sync_path,
)
from galaxea_a1_runtime.apps.teleop.bag_reader import read_part
from galaxea_a1_runtime.collection import validate_experiment_name
from galaxea_a1_runtime.teleop.config import default_config_path, load_teleop_config


def recover_bag(episode: Path, *, config) -> Path:
    episode = episode.resolve(strict=True)
    try:
        with capture_lock(episode):
            return _recover_closed_prefix(episode, config)
    except BlockingIOError as exc:
        raise ValueError("The source recorder or recovery is still running.") from exc


def _recover_closed_prefix(episode, config):
    manifest = json.loads((episode / MANIFEST_NAME).read_text())
    if not isinstance(manifest, dict):
        raise ValueError("invalid raw episode manifest")
    bag_id = manifest.get("bag_id")
    start = manifest.get("start_ns")
    if (
        manifest.get("capture_contract") != CAPTURE_CONTRACT
        or not isinstance(bag_id, str)
        or re.fullmatch(r"[0-9a-f]{32}", bag_id) is None
        or type(start) is not int
        or start <= 0
        or manifest.get("clock") != CAPTURE_CLOCK
        or manifest.get("topics") != source_topics(config.system)
        or manifest.get("config_sha256") != config_fingerprint(config)
    ):
        raise ValueError(
            "Recovery requires a started native take and its recorded configuration."
        )
    if manifest.get("status") == "finalized" and manifest.get("disposition") == "save":
        raise ValueError("This saved episode is already finalized; use bag-export.")
    if manifest.get("disposition") in ("discard", "quit"):
        raise ValueError("The operator discarded or quit this episode.")

    experiment = validate_experiment_name(manifest["experiment"])
    output = (
        config.collection.dataset_root.parent
        / "recovered_recordings"
        / experiment
        / bag_id
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output_directory(output, overwrite=False) as staging:
        retained = _copy_prefix(episode, staging, manifest, start)
        manifest.update(
            status="finalized",
            disposition="save",
            automatic_export=False,
            recovery=retained,
        )
        target = staging / MANIFEST_NAME
        target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        sync_path(target)
        sync_path(staging)
    sync_path(output.parent)
    return output


def _copy_prefix(episode, staging, manifest, start):
    indices = defaultdict(int)
    first = {}
    last = {}
    parts = []
    filenames = []
    failure = None
    for part_index in range(len(list(episode.glob("part-*.jsonl")))):
        stem = part_stem(part_index)
        binary, index = (episode / f"{stem}.{ext}" for ext in ("bin", "jsonl"))
        part_first = {}
        part_last = {}
        try:
            for row in read_part(
                binary,
                index,
                roles=manifest["topics"],
                indices=indices,
                verify_payload=True,
            ):
                role = row["role"]
                stamp = row["source_ns"] or row["receive_ns"]
                if stamp < part_last.get(role, last.get(role, 0)):
                    raise ValueError(f"{role} clock reversed in {index.name}")
                part_first.setdefault(role, stamp)
                part_last[role] = stamp
        except (OSError, ValueError) as exc:
            failure = str(exc)
            break
        for path in (binary, index):
            target = staging / path.name
            shutil.copyfile(path, target)
            sync_path(target)
            filenames.append(path.name)
        parts.append(stem)
        for role, stamp in part_first.items():
            first.setdefault(role, stamp)
        last.update(part_last)

    if not parts:
        raise ValueError(
            f"No closed native part could be recovered{': ' + failure if failure else '.'}"
        )
    required = set(manifest["topics"])
    if required - last.keys() or max(first.values()) > start:
        raise ValueError(
            "Closed native parts lack required streams at the recording start."
        )
    end = min(last.values())
    if type(manifest.get("end_ns")) is int:
        end = min(end, manifest["end_ns"])
    if end <= start:
        raise ValueError("No recording interval remains inside the closed parts.")
    manifest.update(parts=parts, end_ns=end)
    return {
        "source": str(episode),
        "retained": filenames,
        "omitted": sorted(
            path.name for path in episode.glob("part-*") if path.name not in filenames
        ),
    }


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
