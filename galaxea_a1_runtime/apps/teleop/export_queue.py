"""Galaxea A1 background export queue built on ``embodied_ops.export_queue``."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from embodied_ops.export_queue import (
    MANIFEST_NAME,
    VALID_EXPORT_STATES,
    CollectionExportBusy,
    IdleExportWorker as SharedIdleExportWorker,
    automatic_recordings,
    enqueue_saved_recording as _enqueue_saved_recording,
    export_result_path,
    load_recording_manifest,
    recordings_root,
    run_export_job,
)

from galaxea_a1_runtime.apps.teleop.bag_contract import is_native_recording
from galaxea_a1_runtime.console import info, warning
from galaxea_a1_runtime.teleop.config import default_config_path, load_teleop_config

_POLL_S = 3.0
_EXPORT_NICE_INCREMENT = 5


class _NonNativeRecording(ValueError):
    """A recording outside the native queue's capture contract."""


def _data_root(config) -> Path:
    return config.collection.dataset_root.parent


def enqueue_saved_recording(config, bag: Path) -> None:
    root = _data_root(config)
    recording = bag.resolve(strict=True)
    if recording.parent.parent != recordings_root(
        root
    ).resolve() or not is_native_recording(
        recording, load_recording_manifest(recording)
    ):
        raise _NonNativeRecording(
            "only native recordings in the raw root can be queued"
        )
    _enqueue_saved_recording(root, recording)


def _queue(config) -> list[tuple[Path, dict, Path]]:
    root = _data_root(config)
    items = []
    for recording, manifest in automatic_recordings(root):
        if is_native_recording(recording, manifest):
            try:
                saved_at_ns = (recording / MANIFEST_NAME).stat().st_mtime_ns
            except OSError:
                continue
            items.append((saved_at_ns, recording, manifest))
    return [
        (recording, manifest, export_result_path(root, recording.name))
        for _, recording, manifest in sorted(items)
    ]


def pending_exports(config) -> list[Path]:
    return [
        recording for recording, _, result in _queue(config) if not result.is_file()
    ]


def export_overview(config) -> dict:
    entries = _queue(config)
    if not entries:
        return {"pending": 0, "latest": None}
    _, manifest, result = entries[-1]
    latest = {"task": manifest.get("task"), "state": "queued"}
    try:
        saved = json.loads(result.read_text())
    except (OSError, ValueError):
        saved = None
    if isinstance(saved, dict):
        state = saved.get("state")
        if isinstance(state, str) and state in VALID_EXPORT_STATES:
            latest.update(
                state=state,
                detail=saved.get("detail"),
                stored_frames=saved.get("stored_frames"),
            )
        else:
            latest.update(
                state="failed", detail=f"Invalid export result state: {state!r}"
            )
    return {
        "pending": sum(not result.is_file() for _, _, result in entries),
        "latest": latest,
    }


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
    recording = bag.resolve()
    root = _data_root(config)
    if recording.parent.parent != recordings_root(
        root
    ).resolve() or not is_native_recording(
        recording, load_recording_manifest(recording)
    ):
        return
    from galaxea_a1_runtime.apps.teleop.bag_export import (
        DatasetExportBusy,
        RequiresCameraReview,
        export_bag,
    )

    def _export(recording: Path, manifest: dict) -> dict:
        if not is_native_recording(recording, manifest):
            raise _NonNativeRecording
        result = export_bag(recording, config=config, automatic=True)
        return {
            "state": "exported" if result.stored_frames else "stationary",
            "stored_frames": result.stored_frames,
            "camera_timing": result.camera_timing,
            "dataset": str(result.root) if result.stored_frames else None,
        }

    run_export_job(
        data_root=root,
        recording=recording,
        exporter=_export,
        busy_exceptions=(CollectionExportBusy, DatasetExportBusy, _NonNativeRecording),
        error_handlers=(
            (
                RequiresCameraReview,
                lambda exc: {
                    "state": "needs_review",
                    "camera_timing": exc.camera_timing,
                    "detail": str(exc),
                },
            ),
        ),
        on_complete=lambda rec, record: info(
            f"Dataset export {rec.name}: {record['state']}"
        ),
    )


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
        try:
            enqueue_saved_recording(config, args.enqueue)
        except (OSError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")
        return 0
    try:
        os.nice(_EXPORT_NICE_INCREMENT)
    except OSError:
        pass
    try:
        for item in [args.job] if args.job else pending_exports(config):
            run_job(config, item)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
