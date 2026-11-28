"""Collection task identities and the collection-facing registry."""

from __future__ import annotations

from pathlib import Path

from galaxea_a1_runtime.lerobot.direct_recording import normalize_dataset_task


def collection_catalog_paths(repo_root: Path) -> list[Path]:
    return sorted((repo_root / "configs/tasks").glob("*/catalog.json"))


def normalize_collection_task(value: str) -> str:
    """Normalize through the authoritative direct-dataset task contract."""

    return normalize_dataset_task(value)
