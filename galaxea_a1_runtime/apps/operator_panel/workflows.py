"""Build validated argv-only launches for A1 panel workflows."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from embodied_ops.operator_panel import InputAction, WorkflowLaunch

from galaxea_a1_runtime.apps.lingbot.batch_config import load_lingbot_batch_config
from galaxea_a1_runtime.apps.lingbot.config import load_lingbot_config
from galaxea_a1_runtime.apps.lingbot.operator_input import validate_scene_note
from galaxea_a1_runtime.apps.pi05.kitchen_model import (
    load_config as load_kitchen_config,
    REPLAN_STEPS,
    registered_pi05_deployments,
)
from galaxea_a1_runtime.apps.reset.config import load_a1_home_pose
from galaxea_a1_runtime.apps.teleop.collection_task import normalize_collection_task
from galaxea_a1_runtime.apps.teleop.interaction import (
    A1_COLLECTION_INTERACTION,
    GUIDED_COLLECTION_ACTIONS,
)
from galaxea_a1_runtime.apps.teleop.reset_config import require_guided_reset
from galaxea_a1_runtime.collection import validate_experiment_name
from galaxea_a1_runtime.configuration.paths import KITCHEN_CONFIG, SYSTEM_CONFIG
from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.teleop.config import (
    load_teleop_config,
    validate_collection_config,
)


def build_a1_workflow_launch(
    repo_root: Path, workflow: str, values: dict[str, Any]
) -> WorkflowLaunch:
    root = repo_root.resolve()
    if workflow == "skill-server":
        backend = str(values.get("backend", "dryrun")).strip().lower()
        if backend not in {"dryrun", "real"}:
            raise ValueError("skill-server backend must be dryrun or real")
        return WorkflowLaunch(
            workflow="skill-server",
            name=f"skill-server:{backend}",
            command=(
                sys.executable,
                "-u",
                "-m",
                "galaxea_a1_runtime.apps.skills.service",
                "--backend",
                backend,
            ),
        )

    if workflow == "leader-reset":
        return WorkflowLaunch(
            workflow="leader-reset",
            name="SO Leader reset",
            command=(
                sys.executable,
                "-m",
                "galaxea_a1_runtime.apps.teleop.leader_reset_workflow",
            ),
            input_actions=(InputAction("move", "Start reset", "start\n", "danger"),),
        )

    if workflow == "leader-inspect":
        return WorkflowLaunch(
            workflow="leader-inspect",
            name="Read-only SO Leader feedback",
            command=(
                sys.executable,
                "-m",
                "galaxea_a1_runtime.apps.teleop.leader_inspect",
            ),
        )

    if workflow == "driver":
        config_path = _repository_config(root, values.get("config"), "configs/system")
        system = load_system_config(config_path, repo_root=root)
        return WorkflowLaunch(
            workflow="driver",
            name="A1 joint feedback",
            command=(
                "env",
                f"A1_SYSTEM_CONFIG_PATH={system.path}",
                str(root / "scripts/runtime/a1_joint_runtime.sh"),
                "observe-driver",
            ),
        )

    if workflow == "hardware":
        config_path = _repository_config(root, values.get("config"), "configs/teleop")
        config = load_teleop_config(config_path, repo_root=root)
        return WorkflowLaunch(
            workflow="hardware",
            name=f"hardware:{config.path.stem}",
            command=(
                sys.executable,
                "-m",
                "galaxea_a1_runtime.cli",
                "hardware",
                "--repo-root",
                str(root),
                "--config",
                str(config.path),
            ),
        )

    if workflow == "collect":
        config_path = _repository_config(root, values.get("config"), "configs/teleop")
        config = load_teleop_config(config_path, repo_root=root)
        experiment = validate_experiment_name(_text(values, "experiment"))
        task = normalize_collection_task(_text(values, "task"))
        guided = values.get("guided", False)
        if not isinstance(guided, bool):
            raise ValueError("guided must be a boolean")
        if guided:
            validate_collection_config(config)
            require_guided_reset(config)
        return WorkflowLaunch(
            workflow="collect",
            name=f"collect:{experiment}",
            command=(
                str(root / "scripts/apps/teleop/a1_teleop_runtime.sh"),
                "--config",
                str(config.path),
                "--task",
                task,
                *(("--guided",) if guided else ()),
                "collect",
                experiment,
            ),
            input_actions=(
                A1_COLLECTION_INTERACTION.input_actions
                + (GUIDED_COLLECTION_ACTIONS if guided else ())
            ),
        )

    if workflow in {"dataset-doctor", "export-v21"}:
        config_path = _repository_config(root, values.get("config"), "configs/teleop")
        config = load_teleop_config(config_path, repo_root=root)
        experiment = validate_experiment_name(_text(values, "experiment"))
        command = [
            sys.executable,
            "-m",
            "galaxea_a1_runtime.cli",
            "dataset",
            "doctor" if workflow == "dataset-doctor" else "export-v21",
            "--repo-root",
            str(root),
        ]
        if workflow == "dataset-doctor":
            command.extend(("--config", str(config.path)))
        else:
            _repository_config(
                root,
                f"configs/datasets/{experiment}_derivatives.toml",
                "configs/datasets",
            )
        command.append(experiment)
        return WorkflowLaunch(
            workflow=workflow,
            name=f"{workflow}:{experiment}",
            command=tuple(command),
        )

    if workflow == "inference":
        deployments = registered_pi05_deployments(root)
        default = load_kitchen_config(KITCHEN_CONFIG, root).collection_id
        collection_id = values.get("collection", default)
        if collection_id not in deployments:
            raise ValueError("Select a registered inference collection")
        config_path, _ = deployments[collection_id]
        config = load_kitchen_config(
            config_path, root, weights_id=_optional_text(values.get("weights"))
        )
        task = _text(values, "task")
        mode = _text(values, "mode")
        if task not in config.prompts or mode not in {"dry-run", "run"}:
            raise ValueError("Select a Kitchen task and an inference mode")
        steps = values.get("steps_per_chunk", str(config.steps_per_chunk))
        if steps not in tuple(map(str, REPLAN_STEPS)):
            raise ValueError("Select 8, 16, or 32 steps per replan")
        max_steps = str(values.get("max_steps", ""))
        step_budget = ()
        if max_steps:
            if (
                not max_steps.isascii()
                or not max_steps.isdecimal()
                or int(max_steps) <= 0
            ):
                raise ValueError("Max action steps must be a positive integer")
            step_budget = ("--max-steps", max_steps)
        task_label = task.replace("_", " ").capitalize()
        if task in config.ood_tasks:
            task_label += " · OOD"
        return WorkflowLaunch(
            workflow=workflow,
            name=f"{collection_id} · {task_label} · {'Dry run' if mode == 'dry-run' else 'Inference'}",
            command=(
                str(root / "scripts/apps/pi05/a1_kitchen_runtime.sh"),
                mode,
                task,
                "--config",
                str(config_path),
                "--weights",
                config.weights_id,
                "--steps-per-chunk",
                steps,
                *step_budget,
            ),
        )

    if workflow == "evaluate":
        config_path = _repository_config(
            root, values.get("config"), "configs/deployments/lingbot"
        )
        model = _optional_text(values.get("model"))
        config = load_lingbot_config(
            config_path,
            repo_root=root,
            model_selector=model,
        )
        task_id = _text(values, "task")
        config.task_catalog.task(task_id)
        scene_note = validate_scene_note(values.get("scene_note", ""))
        command = [
            str(root / "scripts/apps/lingbot/a1_lingbot_runtime.sh"),
            "--config",
            str(config.path),
        ]
        if model is not None:
            command.extend(("--model", model))
        command.extend(("--task", task_id, "--scene-note", scene_note, "run"))
        return WorkflowLaunch(
            workflow="evaluate",
            name=f"evaluate:{task_id}",
            command=tuple(command),
            input_actions=(
                InputAction("enter", "Next", "\n", "primary"),
                InputAction("quit", "Quit", "q\n", "quiet"),
            ),
        )

    if workflow == "batch":
        plan_path = _repository_config(
            root, values.get("config"), "configs/runs/lingbot"
        )
        model = _optional_text(values.get("model"))
        config = load_lingbot_batch_config(
            plan_path,
            repo_root=root,
            model_selector=model,
        )
        scene_note = validate_scene_note(values.get("scene_note", ""))
        resume = values.get("resume", False)
        if not isinstance(resume, bool):
            raise ValueError("resume must be a boolean")
        command = [
            str(root / "scripts/apps/lingbot/a1_lingbot_runtime.sh"),
            "--config",
            str(config.deployment_path),
        ]
        if model is not None:
            command.extend(("--model", model))
        command.extend(("--scene-note", scene_note, "batch"))
        if resume:
            command.append("--resume")
        command.append(str(config.path))
        return WorkflowLaunch(
            workflow="batch",
            name=f"batch:{config.batch_id}",
            command=tuple(command),
            input_actions=(
                InputAction("enter", "Next / Count", "\n", "primary"),
                InputAction("discard", "Discard", "d\n", "danger"),
                InputAction("quit", "Quit", "q\n", "quiet"),
            ),
        )

    if workflow == "reset":
        system = load_system_config(root / SYSTEM_CONFIG, repo_root=root)
        pose_path = _repository_config(root, values.get("pose"), "configs/poses")
        pose = load_a1_home_pose(pose_path, system=system, repo_root=root)
        return WorkflowLaunch(
            workflow="reset",
            name=f"reset:{pose.path.stem}",
            command=(
                str(root / "scripts/apps/reset/a1_reset_runtime.sh"),
                "--system-config",
                str(system.path),
                "--pose",
                str(pose.path),
            ),
        )

    if workflow == "camera":
        system = load_system_config(root / SYSTEM_CONFIG, repo_root=root)
        action = _text(values, "action")
        if action not in {"start", "stop"}:
            raise ValueError("camera action must be start or stop")
        command = [
            str(root / "scripts/apps/cameras/a1_camera_observability_runtime.sh"),
            "--config",
            str(system.path),
            action,
        ]
        return WorkflowLaunch(
            workflow="camera",
            name=f"camera:{action}",
            command=tuple(command),
        )

    raise ValueError(f"unknown operator workflow: {workflow!r}")


def _repository_config(root: Path, value: Any, directory: str) -> Path:
    text = _text_value(value, label="config path")
    path = Path(text)
    candidate = path if path.is_absolute() else root / path
    resolved = candidate.resolve()
    allowed = (root / directory).resolve()
    if not resolved.is_relative_to(allowed) or resolved.suffix != ".toml":
        raise ValueError(f"config must be a repository TOML under {directory}: {text}")
    if not resolved.is_file():
        raise FileNotFoundError(f"repository config is missing: {resolved}")
    return resolved


def _text(values: dict[str, Any], key: str) -> str:
    return _text_value(values.get(key), label=key)


def _text_value(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{label} must not have surrounding whitespace")
    return value


def _optional_text(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return _text_value(value, label="model")
