"""Collection task identities delegated to ``embodied_ops.CollectionTaskLibrary``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from embodied_ops import CollectionTaskLibrary

from galaxea_a1_runtime.configuration.paths import COLLECTION_TASKS_DIR
from galaxea_a1_runtime.schema import normalize_dataset_task


def normalize_collection_task(value: str) -> str:
    """Normalize through the authoritative direct-dataset task contract."""
    return normalize_dataset_task(value)


def task_library(repo_root: Path) -> CollectionTaskLibrary:
    return CollectionTaskLibrary(
        repo_root,
        COLLECTION_TASKS_DIR,
        normalize=normalize_collection_task,
    )


def collection_catalog_paths(repo_root: Path) -> list[Path]:
    return task_library(repo_root).catalog_paths()


def list_collection_task_sets(repo_root: Path) -> list[dict[str, Any]]:
    return task_library(repo_root).list_task_sets()


def collection_tasks(task_sets: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "id": f"{task_set['id']}/{prompt['id']}",
            "name": prompt["text"],
            "collection": task_set["id"],
            "prompt": prompt["text"],
        }
        for task_set in task_sets
        for prompt in task_set["prompts"]
    ]


def register_collection_task(repo_root: Path, name: Any) -> dict[str, Any]:
    return task_library(repo_root).register_task(name)


def register_collection_prompt(
    repo_root: Path, payload: dict[str, Any]
) -> dict[str, Any]:
    return task_library(repo_root).register_prompt(payload)
