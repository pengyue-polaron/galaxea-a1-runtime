"""Collection task identities and the collection-facing registry."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re
from typing import Any

from embodied_ops import create_task_catalog, load_task_catalog, register_task_prompt

from galaxea_a1_runtime.configuration.paths import COLLECTION_TASKS_DIR
from galaxea_a1_runtime.schema import normalize_dataset_task

_TASK_SET_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")


def collection_catalog_paths(repo_root: Path) -> list[Path]:
    return sorted(
        path
        for path in (repo_root / COLLECTION_TASKS_DIR).glob("*/catalog.json")
        if not path.parent.name.startswith(".")
    )


def normalize_collection_task(value: str) -> str:
    """Normalize through the authoritative direct-dataset task contract."""

    return normalize_dataset_task(value)


def list_collection_task_sets(repo_root: Path) -> list[dict[str, Any]]:
    sets = []
    for path in collection_catalog_paths(repo_root):
        catalog = load_task_catalog(path, repo_root=repo_root)
        sets.append(
            {
                "id": path.parent.name,
                "label": catalog.catalog_id,
                "prompts": [
                    {"id": task.task_id, "text": task.prompt} for task in catalog.tasks
                ],
            }
        )
    return sets


def register_collection_prompt(
    repo_root: Path, payload: dict[str, Any]
) -> dict[str, Any]:
    if set(payload) != {"task_set", "prompt", "new_set"}:
        raise ValueError("Select a task set and enter a prompt.")
    set_id, prompt, new_set = (
        payload["task_set"],
        payload["prompt"],
        payload["new_set"],
    )
    if not isinstance(set_id, str) or not _TASK_SET_ID.fullmatch(set_id):
        raise ValueError(
            "Use a task set ID with lowercase letters, digits, hyphens or underscores."
        )
    if (
        not isinstance(prompt, str)
        or normalize_collection_task(prompt) != prompt
        or not isinstance(new_set, bool)
    ):
        raise ValueError("Enter a single-line prompt without surrounding spaces.")

    path = repo_root / COLLECTION_TASKS_DIR / set_id / "catalog.json"
    fields = {
        "task_id": f"prompt-{sha256(prompt.encode('utf-8')).hexdigest()[:16]}",
        "prompt": prompt,
        "distribution": "ood",
        "repo_root": repo_root,
    }
    try:
        if new_set:
            create_task_catalog(path, catalog_id=set_id, **fields)
        else:
            register_task_prompt(path, **fields)
    except (FileExistsError, ValueError):
        # Retrying the same prompt after a lost response selects the existing record.
        if not path.is_file():
            raise
        current = load_task_catalog(path, repo_root=repo_root)
        if not any(task.prompt == prompt for task in current.tasks):
            raise

    task_sets = list_collection_task_sets(repo_root)
    selected = next(item for item in task_sets if item["id"] == set_id)
    registered = next(item for item in selected["prompts"] if item["text"] == prompt)
    return {"task_sets": task_sets, "task_set": set_id, "prompt_id": registered["id"]}
