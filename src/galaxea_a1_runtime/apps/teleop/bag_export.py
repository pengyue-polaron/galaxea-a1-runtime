"""Offline conversion of raw A1 recordings to LeRobot with source timing."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from itertools import groupby, pairwise
import json
from operator import itemgetter
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import numpy as np
from embodied_ops.collection import LeadingStillnessTrimmer

from galaxea_a1_runtime.apps.teleop.bag_contract import (
    ACTION_ROLES,
    CAPTURE_CLOCK,
    CAPTURE_CONTRACT,
    RAW_CAPTURE_CONTRACTS,
    IMAGE_ROLES,
    MANIFEST_NAME,
    STATE_ROLES,
    collection_export_lock,
    config_fingerprint,
    file_digest,
    lock_recording,
    part_paths,
    source_topics,
    sync_path,
)
from galaxea_a1_runtime.apps.teleop.bag_reader import read_bag
from galaxea_a1_runtime.apps.teleop.dataset_contract import direct_dataset_identity
from galaxea_a1_runtime.apps.teleop.metadata import (
    DatasetProvenanceRequest,
    build_dataset_provenance,
)
from galaxea_a1_runtime.collection import (
    validate_experiment_name,
    find_joint_action_step_violation,
)
from galaxea_a1_runtime.collection.bag_alignment import AlignedSample, align_records
from galaxea_a1_runtime.collection.lerobot_frame import build_lerobot_frame
from galaxea_a1_runtime.configuration.cameras import required_front_roi
from galaxea_a1_runtime.hardware.image_geometry import crop_image
from galaxea_a1_runtime.lerobot.direct_recording import (
    DirectLeRobotEpisode,
    inspect_direct_dataset,
    validate_direct_dataset_provenance,
)
from galaxea_a1_runtime.lerobot.timing import reject_duplicate_bag, source_interval
from galaxea_a1_runtime.schema import JOINT_ACTION_NAMES_RAD
from galaxea_a1_runtime.teleop.config import (
    default_config_path,
    load_teleop_config,
    validate_collection_config,
)

NS_PER_SECOND = 1_000_000_000
AUTO_REVIEW_FRAME_PERIODS = 3


class DatasetExportBusy(RuntimeError):
    """An export to this dataset currently owns the lock."""


class RequiresCameraReview(ValueError):
    def __init__(self, detail: str, camera_timing: dict):
        super().__init__(detail)
        self.camera_timing = camera_timing


@dataclass(frozen=True)
class ExportResult:
    sampled_frames: int
    stored_frames: int
    trimmed_frames: int
    root: Path
    camera_timing: dict


@dataclass(frozen=True)
class _PlannedEpisode:
    source: dict
    samples: list[AlignedSample]
    result: ExportResult


def export_provenance(config, experiment):
    repo = Path(__file__).resolve().parents[4]
    wrist = config.system.cameras.wrist
    wrist_source = (
        f"realsense:{wrist.serial}" if wrist.backend == "realsense" else wrist.device
    )
    result = build_dataset_provenance(
        DatasetProvenanceRequest(
            experiment,
            required_front_roi(config.system.cameras),
            wrist_source,
            (
                config.path.relative_to(repo)
                if config.path.is_relative_to(repo)
                else config.path
            ).as_posix(),
            config,
        )
    )
    result.update(
        capture_contract=CAPTURE_CONTRACT, config_sha256=config_fingerprint(config)
    )
    result["action"]["semantics"] = (
        "absolute forwarded joint targets in radians plus normalized forwarded gripper target"
    )
    result["action_signals"] = {
        "joint_target": "forwarded_joints",
        "gripper_target": "forwarded_gripper",
    }
    result["timing"] = {
        "clock": CAPTURE_CLOCK,
        "storage": "meta/timing/episode-NNNNNN.parquet",
        "training_grid": "integer nanoseconds at collection FPS; stationary prefix only trimmed",
        "camera": "nearest synchronized source pair; bounded reuse explicitly recorded",
        "state": "bounded linear interpolation; quaternion SLERP",
        "action": "most recent command at or before sample time",
        "robot_clock": "host monotonic clock at serial feedback or command transmission",
        "source_stamp_ns": "original device or message stamp; zero when unavailable",
    }
    return result


def image_array(item):
    encoding = item["encoding"].lower()
    if encoding == "jpeg":
        import cv2

        image = cv2.imdecode(
            np.frombuffer(item["data"], dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image is None or image.shape != (item["height"], item["width"], 3):
            raise ValueError("invalid recorded JPEG or image dimensions")
        return image
    if encoding != "16uc1":
        raise ValueError(f"unsupported recorded image encoding: {encoding}")
    dtype = np.dtype(">u2" if item["bigendian"] else "<u2")
    height, width, stride = item["height"], item["width"], item["step"]
    if (
        min(height, width) <= 0
        or stride < width * dtype.itemsize
        or len(item["data"]) != height * stride
    ):
        raise ValueError("invalid recorded image dimensions/stride/payload")
    return np.ndarray(
        (height, width),
        dtype=dtype,
        buffer=item["data"],
        strides=(stride, dtype.itemsize),
    ).astype(np.uint16)


@contextmanager
def _dataset_lock(config, experiment, *, wait_s: float = 0):
    import fcntl

    lock_root = config.collection.dataset_root.parent / ".bag-export-locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    with (lock_root / f"{experiment}.lock").open("a") as lock:
        deadline = monotonic() + wait_s
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                if monotonic() >= deadline:
                    raise DatasetExportBusy(
                        f"another exporter owns dataset {experiment}"
                    ) from exc
                sleep(0.1)
        yield


def _repair_transaction(identity) -> None:
    target = identity.target_root
    stage = sorted(target.parent.glob(f".{target.name}.staging-*"))
    backups = sorted(target.parent.glob(f".{target.name}.backup-*"))
    if not stage and not backups:
        return
    if any(p.is_symlink() or not p.is_dir() for p in [*stage, *backups]):
        raise ValueError(f"invalid transaction leftovers beside {target}")
    if backups and not target.exists():
        if len(backups) != 1:
            raise ValueError(f"ambiguous committed dataset backups beside {target}")
        backup = backups.pop()
        inspect_direct_dataset(replace(identity, target_root=backup))
        backup.rename(target)
    if stage or backups:
        quarantine = (
            target.parent / ".interrupted-exports" / f"{target.name}-{uuid4().hex}"
        )
        quarantine.mkdir(parents=True)
        for item in [*stage, *backups]:
            item.rename(quarantine / item.name)
        sync_path(quarantine)
        sync_path(quarantine.parent)
    sync_path(target.parent)


def repair_dataset_transaction(config, *, experiment: str) -> None:
    experiment = validate_experiment_name(experiment)
    with _dataset_lock(config, experiment, wait_s=config.collection.ready_timeout_s):
        _repair_transaction(direct_dataset_identity(config, experiment))


def export_bag(
    episode: Path,
    *,
    config,
    experiment: str | None = None,
    slice_seconds: tuple[float, float] | None = None,
    automatic: bool = False,
) -> ExportResult:
    return _export(
        episode,
        config=config,
        experiment=experiment,
        intervals=[slice_seconds],
        automatic=automatic,
    )[0]


def export_slices(
    episode: Path,
    *,
    config,
    experiment: str | None,
    intervals: list[tuple[float, float]],
) -> list[ExportResult]:
    if not intervals:
        raise ValueError("at least one slice is required")
    return _export(
        episode,
        config=config,
        experiment=experiment,
        intervals=intervals,
        automatic=False,
    )


def _export(episode, *, config, experiment, intervals, automatic) -> list[ExportResult]:
    validate_collection_config(config)
    episode = episode.resolve(strict=True)
    manifest = json.loads((episode / MANIFEST_NAME).read_text())
    if (
        not isinstance(manifest, dict)
        or manifest.get("capture_contract") not in RAW_CAPTURE_CONTRACTS
        or manifest.get("status") != "finalized"
        or manifest.get("disposition") != "save"
    ):
        raise ValueError(
            "only finalized, operator-saved raw recordings can be exported"
        )
    if manifest.get("clock") != CAPTURE_CLOCK or manifest.get(
        "topics"
    ) != source_topics(config.system):
        raise ValueError("bag topics/clock differ from the collection contract")
    if manifest.get("config_sha256") != config_fingerprint(config):
        raise ValueError(
            "bag configuration differs; use the recorded configuration before exporting"
        )
    experiment = validate_experiment_name(experiment or manifest["experiment"])
    identity = direct_dataset_identity(config, experiment)
    provenance = export_provenance(config, experiment)
    provenance["capture_contract"] = manifest["capture_contract"]
    sources = sorted(
        (_slice_source(manifest, episode, selection) for selection in intervals),
        key=source_interval,
    )
    bounds = [source_interval(source) for source in sources]
    if any(left[1] > right[0] for left, right in pairwise(bounds)):
        raise ValueError("batch slices overlap")
    with (
        collection_export_lock(config.collection.dataset_root.parent),
        _dataset_lock(config, experiment),
        lock_recording(config.collection.dataset_root.parent, manifest["bag_id"]),
    ):
        _repair_transaction(identity)
        validate_direct_dataset_provenance(identity, provenance)
        if automatic:
            committed = _committed_result(identity.target_root, sources[0])
            if committed is not None:
                return [committed]
        for source in sources:
            reject_duplicate_bag(identity.target_root, source)
        plans = _plan_exports(episode, config, identity.target_root, sources, automatic)
        _write_exports(episode, config, identity, provenance, plans)
        return [plan.result for plan in plans]


def _slice_source(manifest: dict, episode: Path, selection) -> dict:
    source = {**manifest, "raw_episode_path": str(episode)}
    if selection is not None:
        origin, end = source_interval(manifest)
        start_s, end_s = selection
        if not 0 <= start_s < end_s <= (end - origin) / NS_PER_SECOND:
            raise ValueError("slice seconds must be ordered and within the recording")
        source["slice"] = {
            "start_ns": origin + round(start_s * NS_PER_SECOND),
            "end_ns": origin + round(end_s * NS_PER_SECOND),
        }
    return source


def _plan_exports(episode, config, root, sources, automatic) -> list[_PlannedEpisode]:
    system = config.system
    padding = 2 * round(
        NS_PER_SECOND
        * max(
            system.cameras.max_age_s,
            system.joint_safety.max_feedback_age_s,
            system.eef.max_feedback_age_s,
        )
    )
    sliced = "slice" in sources[0]
    receive_window = None
    if sliced:
        receive_window = (
            source_interval(sources[0])[0] - padding,
            source_interval(sources[-1])[1] + padding + 1,
        )
    records = defaultdict(list)
    image_roles = tuple(role for role in IMAGE_ROLES if role in sources[0]["topics"])
    required_roles = {*image_roles, *STATE_ROLES, *ACTION_ROLES}
    for item in read_bag(episode, receive_window=receive_window):
        if item["role"] in required_roles:
            records[item["role"]].append(item)
    if set(records) != required_roles:
        raise ValueError("bag is missing required collection streams")

    plans = []
    for source in sources:
        start, end = source_interval(source)
        if sliced:
            # Keep bracketing feedback and causal commands around the cut.
            # Camera pixels always come from inside the selected interval.
            selected = {}
            for role, stream in records.items():
                left = bisect_left(
                    stream, start - padding, key=itemgetter("receive_ns")
                )
                right = bisect_right(
                    stream, end + padding, key=itemgetter("receive_ns")
                )
                selected[role] = stream[left:right]
            pairs = set.intersection(
                *(
                    {
                        item["pair_seq"]
                        for item in selected[role]
                        if start <= item["source_ns"] < end
                    }
                    for role in image_roles
                )
            )
            for role in image_roles:
                selected[role] = [
                    item for item in selected[role] if item["pair_seq"] in pairs
                ]
        else:
            selected = records

        trimmer = LeadingStillnessTrimmer(config.collection.leading_stillness)
        samples = []
        sampled = 0
        for row in align_records(selected, config=config, start_ns=start, end_ns=end):
            sampled += 1
            samples.extend(trimmer.push(row, row.action))
        camera_timing = _camera_timing(selected, samples, start, end)
        if samples and automatic:
            _require_camera_review(camera_timing, config.collection.fps, system.cameras)
        violation = find_joint_action_step_violation(
            (s.action for s in samples),
            action_names=JOINT_ACTION_NAMES_RAD,
            max_step_rad=config.bridge.max_joint_action_step_rad,
        )
        if violation:
            raise ValueError(f"recorded action discontinuity: {violation.describe()}")
        result = ExportResult(
            sampled, len(samples), trimmer.result.trimmed_frames, root, camera_timing
        )
        plans.append(
            _PlannedEpisode({**source, "camera_timing": camera_timing}, samples, result)
        )
    return plans


def _write_exports(episode, config, identity, provenance, plans) -> None:
    nonempty = [plan for plan in plans if plan.samples]
    if not nonempty:
        return
    fingerprints = {
        path.name: file_digest(path)
        for path in (episode / MANIFEST_NAME, *part_paths(episode, nonempty[0].source))
    }
    timeline = [sample for plan in nonempty for sample in plan.samples]
    crop = required_front_roi(config.system.cameras)
    with closing(_stream_frames(episode, timeline, crop)) as images:
        for index, plan in enumerate(nonempty):
            with DirectLeRobotEpisode(
                identity=identity, task=plan.source["task"], provenance=provenance
            ) as writer:
                for sample in plan.samples:
                    selected = next(images)
                    writer.add_frame(
                        build_lerobot_frame(
                            state=sample.state,
                            action=sample.action,
                            front_bgr=selected["front"],
                            wrist_bgr=selected["wrist"],
                            task=writer.task,
                            front_depth_mm=selected.get("depth"),
                        )
                    )
                if index == len(nonempty) - 1 and next(images, None) is not None:
                    raise ValueError("decoded more frames than the export planned")
                writer.attach_timing(
                    [sample.timing for sample in plan.samples],
                    {**plan.source, "files_sha256": fingerprints},
                )
                writer.commit()


def _camera_timing(records, samples, start_ns, end_ns) -> dict:
    duration_s = (end_ns - start_ns) / NS_PER_SECOND
    timing = {}
    for role in IMAGE_ROLES:
        if role not in records:
            continue
        stamps = [
            item["source_ns"]
            for item in records[role]
            if start_ns <= item["source_ns"] < end_ns
        ]
        widest = max(pairwise(stamps), key=lambda pair: pair[1] - pair[0], default=None)
        timing[role] = {
            "source_frames": len(stamps),
            "source_fps": len(stamps) / duration_s,
            "max_source_gap_ns": widest[1] - widest[0] if widest else None,
            "max_source_gap_at_s": (widest[0] - start_ns) / NS_PER_SECOND
            if widest
            else None,
            "reused_output_frames": sum(s.timing[f"{role}_reused"] for s in samples),
            "longest_reuse_run": max(
                (
                    sum(1 for _ in items)
                    for reused, items in groupby(
                        s.timing[f"{role}_reused"] for s in samples
                    )
                    if reused
                ),
                default=0,
            ),
            "max_grid_offset_ns": max(
                (abs(s.timing[f"{role}_offset_ns"]) for s in samples), default=None
            ),
        }
    timing["max_pair_skew_ns"] = max(
        (s.timing["camera_pair_skew_ns"] for s in samples), default=None
    )
    return timing


def _require_camera_review(camera_timing: dict, fps: float, cameras) -> None:
    limit_ns = AUTO_REVIEW_FRAME_PERIODS * NS_PER_SECOND / fps
    findings = []
    for role in IMAGE_ROLES:
        if role not in camera_timing:
            continue
        metrics = camera_timing[role]
        source_fps = cameras.wrist.fps if role == "wrist" else cameras.front.fps
        gap_limit = AUTO_REVIEW_FRAME_PERIODS * NS_PER_SECOND / source_fps
        gap = metrics["max_source_gap_ns"] or 0
        label = {"front": "Agent View", "wrist": "Wrist View", "depth": "Depth"}[role]
        if gap > gap_limit:
            detail = f"{label} gap {gap / 1e6:.0f} ms at {metrics['max_source_gap_at_s']:.1f}s"
            findings.append((gap / gap_limit, detail))
        elif metrics["longest_reuse_run"] >= AUTO_REVIEW_FRAME_PERIODS:
            detail = (
                f"{label}: {metrics['longest_reuse_run']} consecutive reused frames"
            )
            findings.append(
                (metrics["longest_reuse_run"] / AUTO_REVIEW_FRAME_PERIODS, detail)
            )
        elif (metrics["max_grid_offset_ns"] or 0) > limit_ns:
            detail = f"{label}: large offset from the training clock"
            findings.append((metrics["max_grid_offset_ns"] / limit_ns, detail))
    if findings:
        raise RequiresCameraReview(max(findings)[1], camera_timing)


def _committed_result(root: Path, source: dict) -> ExportResult | None:
    import pyarrow.parquet as pq

    for path in (root / "meta/timing").glob("episode-*.json"):
        prior = json.loads(path.read_text())
        if prior.get("bag_id") == source["bag_id"] and source_interval(
            prior
        ) == source_interval(source):
            count = pq.ParquetFile(path.with_suffix(".parquet")).metadata.num_rows
            return ExportResult(count, count, 0, root, prior.get("camera_timing", {}))
    return None


def _stream_frames(episode, samples, crop):
    """Read selected images once and release the cache at each frame's last use."""
    last_use = {}
    last_indices: dict[str, int] = {}
    for sample_index, sample in enumerate(samples):
        for role, index in sample.images.items():
            last_use[(role, index)] = sample_index
            last_indices[role] = max(index, last_indices.get(role, 0))
    cache = {}
    with closing(read_bag(episode, image_end_indices=last_indices)) as stream:
        for sample_index, sample in enumerate(samples):
            keys = set(sample.images.items())
            while not keys <= cache.keys():
                item = next(stream, None)
                if item is None:
                    raise ValueError(
                        "bag image decode did not supply all selected frames"
                    )
                role, index = item["role"], item["index"]
                key = (role, index)
                if key not in last_use:
                    continue
                image = image_array(item)
                if crop is not None and role in ("front", "depth"):
                    image = crop_image(image, crop, label=role)
                cache[key] = image
            yield {role: cache[(role, index)] for role, index in keys}
            for key in keys:
                if last_use[key] == sample_index:
                    del cache[key]
                    del last_use[key]
        if next(stream, None) is not None:
            raise ValueError("bag image reader exceeded its selected frame range")


def main():
    repo = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "episode",
        type=Path,
        help="raw episode directory containing episode.json and part files",
    )
    parser.add_argument("--config", type=Path, default=default_config_path(repo))
    parser.add_argument(
        "--experiment",
        help="optional new destination experiment for reproducible re-export",
    )
    parser.add_argument(
        "--start-s", type=float, help="slice start in seconds from recording start"
    )
    parser.add_argument(
        "--end-s", type=float, help="slice end in seconds from recording start"
    )
    parser.add_argument(
        "--slice",
        type=float,
        nargs=2,
        action="append",
        metavar=("START_S", "END_S"),
        help="add a slice relative to recording start; repeat for a batch",
    )
    args = parser.parse_args()
    if (args.start_s is None) != (args.end_s is None):
        parser.error("--start-s and --end-s must be passed together")
    if args.slice and args.start_s is not None:
        parser.error("--slice cannot be combined with --start-s or --end-s")
    interval = None if args.start_s is None else (args.start_s, args.end_s)
    config = load_teleop_config(args.config, repo_root=repo)
    if args.slice:
        intervals = sorted((start, end) for start, end in args.slice)
        results = export_slices(
            args.episode, config=config, experiment=args.experiment, intervals=intervals
        )
        print(
            json.dumps(
                {
                    "slices": [
                        {"start_s": start, "end_s": end, **_export_report(result)}
                        for (start, end), result in zip(intervals, results, strict=True)
                    ]
                }
            )
        )
        return
    result = export_bag(
        args.episode, config=config, experiment=args.experiment, slice_seconds=interval
    )
    print(json.dumps(_export_report(result)))


def _export_report(result: ExportResult) -> dict:
    return {
        "dataset": str(result.root),
        "sampled_frames": result.sampled_frames,
        "stored_frames": result.stored_frames,
        "trimmed_frames": result.trimmed_frames,
        "camera_timing": result.camera_timing,
    }


if __name__ == "__main__":
    main()
