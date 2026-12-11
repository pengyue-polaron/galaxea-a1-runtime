"""Durable automatic export jobs derived from finalized recording manifests."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic

from embodied_ops.artifacts import atomic_write_json

from galaxea_a1_runtime.apps.teleop.bag_contract import (
    MANIFEST_NAME,
    CollectionExportBusy,
    sync_path,
)
from galaxea_a1_runtime.apps.teleop.bag_retention import raw_recordings, recordings_root
from galaxea_a1_runtime.console import info, warning
from galaxea_a1_runtime.teleop.config import default_config_path, load_teleop_config

_POLL_S = 3.0
_EXPORT_NICE = 5


def _result_path(config, bag: Path) -> Path:
    return (
        config.collection.dataset_root.parent
        / ".bag-export-results"
        / bag.name
        / "result.json"
    )


def _request_path(config, bag: Path) -> Path:
    return _result_path(config, bag).with_name("requested.json")


def _write_job_file(path: Path, record: dict) -> None:
    atomic_write_json(path, record)
    for entry in (path, path.parent, path.parent.parent, path.parent.parent.parent):
        sync_path(entry)


def enqueue_saved_recording(config, bag: Path) -> None:
    root = recordings_root(config).resolve()
    bag = bag.resolve(strict=True)
    if bag.parent.parent != root:
        raise ValueError(
            "queued recording must be inside the configured raw recordings directory"
        )
    manifest = json.loads((bag / MANIFEST_NAME).read_text())
    if (
        manifest.get("bag_id") != bag.name
        or manifest.get("experiment") != bag.parent.name
        or manifest.get("status") != "finalized"
        or manifest.get("disposition") != "save"
    ):
        raise ValueError("only finalized, operator-saved recordings can be queued")
    if _result_path(config, bag).is_file():
        raise ValueError("this recording already has an export result")
    _write_job_file(_request_path(config, bag), {"bag_id": bag.name})


def _automatic_bags(config) -> list[tuple[Path, dict]]:
    root = recordings_root(config)
    if not root.is_dir():
        return []
    return [
        (bag, manifest)
        for bag, manifest in raw_recordings(root)
        if (
            manifest.get("automatic_export") is True
            or _request_path(config, bag).is_file()
        )
        and manifest.get("bag_id") == bag.name
        and manifest.get("status") == "finalized"
        and manifest.get("disposition") == "save"
        and type(manifest.get("end_ns")) is int
    ]


def pending_exports(config) -> list[Path]:
    pending = [
        (manifest["end_ns"], bag)
        for bag, manifest in _automatic_bags(config)
        if not _result_path(config, bag).is_file()
    ]
    return [bag for _, bag in sorted(pending)]


def export_overview(config) -> dict:
    bags = _automatic_bags(config)
    if not bags:
        return {"pending": 0, "latest": None}
    bag, manifest = max(bags, key=lambda item: item[1]["end_ns"])
    result = _result_path(config, bag)
    latest = {"task": manifest.get("task"), "state": "queued"}
    if result.is_file():
        saved = json.loads(result.read_text())
        latest.update(
            state=saved["state"],
            detail=saved.get("detail"),
            stored_frames=saved.get("stored_frames"),
        )
    return {
        "pending": sum(not _result_path(config, path).is_file() for path, _ in bags),
        "latest": latest,
    }


class IdleExportWorker:
    """Allow the workspace to run one independent export while idle."""

    def __init__(self, repo_root: Path) -> None:
        self._repo = repo_root
        self._process: subprocess.Popen | None = None
        self._interrupt_sent = False
        self._next_scan = 0.0

    def tick(self, *, idle: bool) -> None:
        if self._process is not None:
            if self._process.poll() is None:
                if not idle and not self._interrupt_sent:
                    self._interrupt_sent = True
                    self._process.send_signal(signal.SIGINT)
                return
            self._process = None
        if not idle or monotonic() < self._next_scan:
            return
        self._next_scan = monotonic() + _POLL_S
        try:
            config = load_teleop_config(
                default_config_path(self._repo), repo_root=self._repo
            )
            pending = pending_exports(config)
            if pending:
                self._process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        __name__,
                        "--config",
                        str(config.path),
                        "--job",
                        str(pending[0]),
                    ],
                    cwd=self._repo,
                    start_new_session=True,
                )
                self._interrupt_sent = False
        except (OSError, ValueError) as exc:
            warning(f"Could not start a pending export: {exc}")

    def close(self) -> None:
        if self._process is None or self._process.poll() is not None:
            return
        if not self._interrupt_sent:
            self._process.send_signal(signal.SIGINT)
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()


def run_job(config, bag: Path) -> None:
    from galaxea_a1_runtime.apps.teleop.bag_export import (
        DatasetExportBusy,
        RequiresCameraReview,
        export_bag,
    )

    root = recordings_root(config).resolve()
    bag = bag.resolve(strict=True)
    if bag.parent.parent != root or bag not in pending_exports(config):
        return
    target = _result_path(config, bag)
    manifest = json.loads((bag / MANIFEST_NAME).read_text())
    try:
        result = export_bag(bag, config=config, automatic=True)
    except (CollectionExportBusy, DatasetExportBusy):
        return
    except RequiresCameraReview as exc:
        report = {
            "state": "needs_review",
            "camera_timing": exc.camera_timing,
            "detail": str(exc),
        }
    except Exception as exc:
        report = {"state": "failed", "detail": str(exc)}
    else:
        report = {
            "state": "exported" if result.stored_frames else "stationary",
            "stored_frames": result.stored_frames,
            "camera_timing": result.camera_timing,
            "dataset": str(result.root) if result.stored_frames else None,
        }
    _write_job_file(
        target,
        {"bag_id": manifest["bag_id"], "experiment": manifest["experiment"], **report},
    )
    info(f"Dataset export {bag.name}: {report['state']}")


def main() -> int:
    repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config_path(repo))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--job", type=Path, help=argparse.SUPPRESS)
    mode.add_argument("--enqueue", type=Path, help="queue a previously saved recording")
    args = parser.parse_args()
    config = load_teleop_config(args.config, repo_root=repo)
    if args.enqueue:
        enqueue_saved_recording(config, args.enqueue)
        return 0
    os.nice(_EXPORT_NICE)
    try:
        jobs = [args.job] if args.job else pending_exports(config)
        for bag in jobs:
            run_job(config, bag)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
