"""Galaxea A1 background export queue built on ``embodied_ops.export_queue``."""

from __future__ import annotations

from pathlib import Path
import sys

from embodied_ops.export_queue import (
    CollectionExportBusy,
    IdleExportWorker as SharedIdleExportWorker,
    enqueue_saved_recording as _enqueue_saved_recording,
    export_overview as _export_overview,
    pending_exports as _pending_exports,
    run_export_cli,
    run_export_job,
)

from galaxea_a1_runtime.console import info, warning
from galaxea_a1_runtime.teleop.config import default_config_path, load_teleop_config

_POLL_S = 3.0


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

    def _export(recording: Path, _manifest: dict) -> dict:
        result = export_bag(recording, config=config, automatic=True)
        return {
            "state": "exported" if result.stored_frames else "stationary",
            "stored_frames": result.stored_frames,
            "camera_timing": result.camera_timing,
            "dataset": str(result.root) if result.stored_frames else None,
        }

    run_export_job(
        data_root=_data_root(config),
        recording=bag,
        exporter=_export,
        busy_exceptions=(CollectionExportBusy, DatasetExportBusy),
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
    return run_export_cli(
        description=__doc__,
        load_config=lambda path: load_teleop_config(path, repo_root=repo),
        data_root_for=_data_root,
        run_job_fn=run_job,
        default_config=default_config_path(repo),
    )


if __name__ == "__main__":
    raise SystemExit(main())
