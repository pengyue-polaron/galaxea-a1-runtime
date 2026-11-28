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
    if not isinstance(name, str):
        raise ValueError("Enter a task name.")
    name = normalize_collection_task(name)
    if "\x00" in name:
        raise ValueError("The task name contains a null character.")
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    digest = sha256(name.encode("utf-8")).hexdigest()[:16]
    set_id = f"{slug[:63].rstrip('-') or 'task'}-{digest}"
    sets = list_collection_task_sets(repo_root)
    tasks = collection_tasks(sets)
    matches = [task for task in tasks if task["name"] == name]
    if len(matches) > 1:
        raise ValueError("This task name is in multiple collections. Select one.")
    if matches:
        return {"tasks": tasks, "task_id": matches[0]["id"]}
    result = register_collection_prompt(
        repo_root, {"task_set": set_id, "prompt": name, "new_set": True}
    )
    return {
        "tasks": collection_tasks(result["task_sets"]),
        "task_id": f"{set_id}/{result['prompt_id']}",
    }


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
