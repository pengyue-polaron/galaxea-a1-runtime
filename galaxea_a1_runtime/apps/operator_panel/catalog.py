"""Build the dynamic A1 form and configuration catalog."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from embodied_ops import load_task_catalog
from embodied_ops.operator_panel import (
    PANEL_CATALOG_SCHEMA_VERSION,
    checkbox_field,
    combobox_field,
    order_workflow_forms,
    select_field,
    standard_camera_controls,
    standard_core_workflows,
    standard_panel_product,
    text_field,
)

from galaxea_a1_runtime.apps.lingbot.batch_config import load_lingbot_batch_config
from galaxea_a1_runtime.apps.lingbot.config import load_lingbot_config
from galaxea_a1_runtime.apps.pi05.kitchen_model import (
    REPLAN_STEPS,
    load_config as load_kitchen_config,
    load_verified_stats,
    registered_pi05_deployments,
)
from galaxea_a1_runtime.apps.reset.config import load_a1_home_pose
from galaxea_a1_runtime.apps.teleop.collection_task import collection_catalog_paths
from galaxea_a1_runtime.collection import validate_experiment_name
from galaxea_a1_runtime.configuration.paths import (
    A1_RESET_POSE,
    KITCHEN_CONFIG,
    LINGBOT_BATCH_CONFIG,
    LINGBOT_CONFIG,
    SYSTEM_CONFIG,
    TELEOP_CONFIG,
)
from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.models.registry import registered_models
from galaxea_a1_runtime.teleop.config import load_teleop_config

from ..repository_config import looks_like_a1_pose

_LOGGER = logging.getLogger(__name__)


def build_a1_catalog(repo_root: Path) -> dict[str, Any]:
    root = repo_root.resolve()
    system = load_system_config(root / SYSTEM_CONFIG, repo_root=root)
    teleop_options = []
    experiment_options = []
    for path in sorted((root / "configs/teleop").glob("*.toml")):
        config = load_teleop_config(path, repo_root=root)
        config_reference = _reference(config.path, root)
        teleop_options.append(_option(config.path, root))
        experiment_options.extend(
            _experiment_options(
                config.collection.dataset_root,
                depends_value=config_reference,
            )
        )

    deployment_options = []
    task_options = []
    for path in sorted((root / "configs/deployments/lingbot").glob("*.toml")):
        try:
            config = load_lingbot_config(path, repo_root=root)
        except FileNotFoundError as exc:
            _LOGGER.warning("Omitting unavailable deployment %s: %s", path, exc)
            continue
        reference = _reference(config.path, root)
        deployment_options.append(_option(config.path, root))
        task_options.extend(
            {
                "value": task.task_id,
                "label": f"{task.prompt} · {task.distribution.upper()}",
                "depends_value": reference,
            }
            for task in config.task_catalog.tasks
        )

    batch_options = []
    reset_paths: set[Path] = set()
    for path in sorted((root / "configs/runs/lingbot").glob("*.toml")):
        try:
            config = load_lingbot_batch_config(path, repo_root=root)
        except FileNotFoundError as exc:
            _LOGGER.warning("Omitting unavailable batch plan %s: %s", path, exc)
            continue
        reset_paths.add(config.reset_pose)
        batch_options.append(
            {
                "value": _reference(config.path, root),
                "label": f"{config.batch_id} · {config.total_attempts} attempts",
            }
        )

    for path in sorted((root / "configs/poses").glob("*.toml")):
        if looks_like_a1_pose(path):
            load_a1_home_pose(path, system=system, repo_root=root)
            reset_paths.add(path.resolve())
    reset_options = [_option(path, root) for path in sorted(reset_paths)]

    model_options = [{"value": "", "label": "Default from configuration"}]
    model_options.extend(
        {
            "value": model.path.stem,
            "label": f"{model.path.stem} · {model.source.revision_label}",
        }
        for model in registered_models(root, backend="lingbot_va")
    )
    collection_task_options = []
    for path in collection_catalog_paths(root):
        task_catalog = load_task_catalog(path, repo_root=root)
        collection_task_options.extend(
            {
                "value": task.prompt,
                "label": (
                    f"{task_catalog.catalog_id} · {task.task_id} · {task.prompt}"
                ),
            }
            for task in task_catalog.tasks
            if task.distribution == "train"
        )
    return {
        "schema_version": PANEL_CATALOG_SCHEMA_VERSION,
        "product": standard_panel_product("GALAXEA A1"),
        "cameras": [
            {
                "id": "agent",
                "label": "Agent",
                "port": system.web_preview.port,
                "path": "/agent.mjpg",
            },
            {
                "id": "wrist",
                "label": "Wrist",
                "port": system.web_preview.port,
                "path": "/wrist.mjpg",
            },
        ],
        "camera_controls": standard_camera_controls(
            stop_confirm=("Stop the persistent camera service?")
        ),
        "workflows": _workflow_forms(
            teleop_options=teleop_options,
            experiment_options=experiment_options,
            collection_task_options=collection_task_options,
            deployment_options=deployment_options,
            task_options=task_options,
            batch_options=batch_options,
            model_options=model_options,
            reset_options=reset_options,
            inference=_kitchen_workflow(root),
        ),
        "registrations": [],
        "configuration_types": [],
        "configuration_groups": [
            {"label": "Teleop", "items": teleop_options},
            {"label": "Evaluation", "items": deployment_options},
            {"label": "Batch", "items": batch_options},
            {"label": "Reset", "items": reset_options},
            {"label": "Models", "items": model_options[1:]},
        ],
    }


def _kitchen_workflow(root: Path) -> dict[str, Any] | None:
    try:
        deployments = registered_pi05_deployments(root)
    except (OSError, KeyError, ValueError) as exc:
        _LOGGER.warning("Omitting unavailable inference: %s", exc)
        return None

    collections, weights, tasks = [], [], []
    default_config = load_kitchen_config(KITCHEN_CONFIG, root)
    for collection_id, (_, config) in deployments.items():
        collection_weights = []
        for weights_id, checkpoint in config.checkpoints.items():
            try:
                receipt, _ = load_verified_stats(
                    checkpoint.path,
                    checkpoint.sha256,
                    expected_contract=config.action_contract,
                    system=config.system,
                )
            except (OSError, KeyError, ValueError) as exc:
                _LOGGER.warning("Omitting unavailable weights %s: %s", weights_id, exc)
                continue
            kind = "π0.5"
            if receipt["provenance"]["reverse_variant"] == "random-dit":
                kind = "ERIC Reverse"
            elif weights_id == "pi05-earlier":
                kind = "π0.5 (Earlier)"
            collection_weights.append(
                {
                    "value": weights_id,
                    "label": kind,
                    "depends_value": collection_id,
                }
            )
        if not collection_weights:
            continue
        collections.append(
            {"value": collection_id, "label": collection_id.replace("-", " ").title()}
        )
        weights.extend(collection_weights)
        tasks.extend(
            {
                "value": task,
                "depends_value": collection_id,
                "label": f"OOD · {prompt}" if task in config.ood_tasks else prompt,
            }
            for task, prompt in config.prompts.items()
        )

    if not collections:
        return None
    if not any(
        option["value"] == default_config.collection_id for option in collections
    ):
        default_config = deployments[collections[0]["value"]][1]
    default_weights = default_config.weights_id
    if not any(
        option["value"] == default_weights
        and option["depends_value"] == default_config.collection_id
        for option in weights
    ):
        default_weights = next(
            option["value"]
            for option in weights
            if option["depends_value"] == default_config.collection_id
        )
    return {
        "id": "inference",
        "label": "Inference",
        "eyebrow": "POLICY",
        "title": "Inference",
        "submit_label": "Start inference",
        "fields": [
            select_field(
                "collection",
                "Collection",
                collections,
                default=default_config.collection_id,
            ),
            select_field(
                "weights",
                "Weights",
                weights,
                default=default_weights,
                depends_on="collection",
            ),
            select_field("task", "Task", tasks, depends_on="collection"),
            select_field(
                "mode",
                "Mode",
                [
                    {"value": "dry-run", "label": "Dry run"},
                    {"value": "run", "label": "Start inference"},
                ],
            ),
            select_field(
                "steps_per_chunk",
                "Steps per replan",
                [{"value": str(step), "label": str(step)} for step in REPLAN_STEPS],
                default=str(default_config.steps_per_chunk),
            ),
            {
                "name": "max_steps",
                "label": "Max action steps",
                "type": "text",
                "required": False,
            },
        ],
    }


def _workflow_forms(
    *,
    teleop_options: list[dict[str, str]],
    experiment_options: list[dict[str, str]],
    collection_task_options: list[dict[str, str]],
    deployment_options: list[dict[str, str]],
    task_options: list[dict[str, str]],
    batch_options: list[dict[str, str]],
    model_options: list[dict[str, str]],
    reset_options: list[dict[str, str]],
    inference: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    collection_config = select_field(
        "config",
        "Collection config",
        teleop_options,
        default=TELEOP_CONFIG.as_posix(),
    )
    dataset_fields = _dataset_fields(teleop_options, experiment_options)
    core = standard_core_workflows(
        hardware_fields=[collection_config],
        collect_fields=[
            collection_config,
            checkbox_field("guided", "Start recording after startup reset"),
            text_field(
                "experiment",
                "Experiment",
                placeholder="experiment_01",
            ),
            combobox_field(
                "task",
                "Task prompt",
                collection_task_options,
                placeholder="pick up the object and place it at the target",
                help_text=(
                    "Select a tracked training prompt or type an exact new prompt. "
                    "One experiment may contain episodes from multiple prompts."
                ),
            ),
        ],
        reset_fields=[
            select_field(
                "pose",
                "Pose config",
                reset_options,
                default=A1_RESET_POSE.as_posix(),
            )
        ],
        dataset_fields=dataset_fields,
        reset_confirm=(
            "This moves A1 to the selected tracked collection pose. "
            "Confirm the workspace is clear?"
        ),
    )
    extensions = [
        {
            "id": "skill-server",
            "label": "Skill Server",
            "eyebrow": "CONTROL",
            "title": "Start A1 Skill Server",
            "description": "Start the ROS-free HTTP Skill Server for 3D View execution and Skills.",
            "submit_label": "Start Skill Server",
            "fields": [
                select_field(
                    "backend",
                    "Backend",
                    [
                        {"value": "dryrun", "label": "Dry-run (sim)"},
                        {"value": "real", "label": "Real robot"},
                    ],
                    default="dryrun",
                )
            ],
        },
        {
            "id": "leader-reset",
            "label": "Leader reset",
            "eyebrow": "DEVICES",
            "title": "Reset the SO Leader only",
            "submit_label": "Prepare reset",
            "fields": [
                select_field(
                    "config",
                    "Teleop config",
                    [{"value": TELEOP_CONFIG.as_posix(), "label": "SO Leader"}],
                    default=TELEOP_CONFIG.as_posix(),
                )
            ],
        },
        {
            "id": "leader-inspect",
            "label": "Leader joints",
            "eyebrow": "DEVICES",
            "title": "Read SO Leader encoders",
            "submit_label": "Start readings",
            "fields": [
                select_field(
                    "config",
                    "Teleop config",
                    [{"value": TELEOP_CONFIG.as_posix(), "label": "SO Leader"}],
                    default=TELEOP_CONFIG.as_posix(),
                )
            ],
        },
        {
            "id": "driver",
            "label": "A1 driver",
            "eyebrow": "DEVICES",
            "title": "Read A1 joint feedback",
            "submit_label": "Start driver",
            "fields": [
                select_field(
                    "config",
                    "System config",
                    [{"value": SYSTEM_CONFIG.as_posix(), "label": "A1"}],
                    default=SYSTEM_CONFIG.as_posix(),
                )
            ],
        },
        {
            "id": "evaluate",
            "label": "Evaluation",
            "eyebrow": "LIVE EVALUATION",
            "title": "Run one evaluation",
            "description": "Run one tracked task and preserve its result.",
            "submit_label": "Start evaluation",
            "fields": [
                select_field(
                    "config",
                    "Deployment config",
                    deployment_options,
                    default=_available_default(LINGBOT_CONFIG, deployment_options),
                ),
                select_field("model", "Model", model_options, required=False),
                select_field("task", "Task", task_options, depends_on="config"),
                text_field(
                    "scene_note",
                    "Scene note",
                    placeholder="table centered, normal lighting",
                    required=False,
                ),
            ],
        },
        {
            "id": "batch",
            "label": "Batch",
            "eyebrow": "BATCH",
            "title": "Run a repository plan",
            "description": "Execute the selected tracked evaluation plan.",
            "submit_label": "Start batch",
            "fields": [
                select_field(
                    "config",
                    "Batch config",
                    batch_options,
                    default=_available_default(LINGBOT_BATCH_CONFIG, batch_options),
                ),
                select_field("model", "Model", model_options, required=False),
                text_field(
                    "scene_note",
                    "Scene note",
                    placeholder="randomized setup A",
                    required=False,
                ),
                checkbox_field("resume", "Resume completed plan"),
            ],
        },
    ]
    available_extensions = [
        form
        for form in extensions
        if form["id"] in {"skill-server", "driver", "leader-inspect", "leader-reset"}
        or (deployment_options if form["id"] == "evaluate" else batch_options)
    ]
    if inference is not None:
        available_extensions.append(inference)
    return order_workflow_forms([*core, *available_extensions])


def _available_default(path: Path, options: list[dict[str, str]]) -> str | None:
    reference = path.as_posix()
    return reference if any(item["value"] == reference for item in options) else None


def _dataset_fields(
    teleop_options: list[dict[str, str]],
    experiment_options: list[dict[str, str]],
) -> list[dict[str, Any]]:
    return [
        select_field(
            "config",
            "Collection config",
            teleop_options,
            default=TELEOP_CONFIG.as_posix(),
        ),
        combobox_field(
            "experiment",
            "Experiment",
            experiment_options,
            placeholder="fruit_placement_v1",
            help_text="Select an existing canonical dataset or enter its exact name.",
            depends_on="config",
        ),
    ]


def _experiment_options(
    dataset_root: Path, *, depends_value: str
) -> list[dict[str, str]]:
    if not dataset_root.is_dir():
        return []
    options = []
    for path in sorted(dataset_root.iterdir(), key=lambda item: item.name):
        if not path.is_dir() or path.name.startswith("."):
            continue
        try:
            experiment = validate_experiment_name(path.name)
        except ValueError:
            continue
        options.append(
            {
                "value": experiment,
                "label": experiment,
                "depends_value": depends_value,
            }
        )
    return options


def _option(path: Path, root: Path) -> dict[str, str]:
    return {"value": _reference(path, root), "label": path.stem}


def _reference(path: Path, root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return str(resolved)
