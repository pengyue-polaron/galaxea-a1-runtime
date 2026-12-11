"""Galaxea A1 background export queue built on ``embodied_ops.export_queue``."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from embodied_ops.export_queue import (
    MANIFEST_NAME,
    CollectionExportBusy,
    IdleExportWorker as SharedIdleExportWorker,
    enqueue_saved_recording as _enqueue_saved_recording,
    export_overview as _export_overview,
    export_result_path,
    pending_exports as _pending_exports,
    recordings_root as _recordings_root,
    write_queue_file,
)

from galaxea_a1_runtime.console import info, warning
from galaxea_a1_runtime.teleop.config import default_config_path, load_teleop_config

_POLL_S = 3.0
_EXPORT_NICE = 5


def _data_root(config) -> Path:
    return config.collection.dataset_root.parent


def enqueue_saved_recording(config, bag: Path) -> None:
    _enqueue_saved_recording(_data_root(config), bag)


def pending_exports(config) -> list[Path]:
    return _pending_exports(_data_root(config))


def export_overview(config) -> dict:
    return _export_overview(_data_root(config))


class IdleExportWorker(SharedIdleExportWorker):
    """Run one independent Galaxea A1 bag export while the workspace is idle."""

    def __init__(self, repo_root: Path) -> None:
        repo = Path(repo_root)

        def _next_command() -> list[str] | None:
            config = load_teleop_config(default_config_path(repo), repo_root=repo)
            pending = pending_exports(config)
            if not pending:
                return None
            return [
                sys.executable,
                "-m",
                __name__,
                "--config",
                str(config.path),
                "--job",
                str(pending[0]),
            ]

        super().__init__(
            find_next_command=_next_command,
            cwd=repo,
            poll_s=_POLL_S,
            on_warning=warning,
        )


def run_job(config, bag: Path) -> None:
    from galaxea_a1_runtime.apps.teleop.bag_export import (
        DatasetExportBusy,
        RequiresCameraReview,
        export_bag,
    )

    data_root = _data_root(config)
    root = _recordings_root(data_root).resolve()
    bag = bag.resolve(strict=True)
    if bag.parent.parent != root or bag not in pending_exports(config):
        return
    target = export_result_path(data_root, bag.name)
    manifest = json.loads((bag / MANIFEST_NAME).read_text(encoding="utf-8"))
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
    write_queue_file(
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
