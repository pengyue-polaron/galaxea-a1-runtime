"""PyTorch π0.5 actor and the Kitchen joint-action contract."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from galaxea_a1_runtime.configuration.base import (
    absolute_path,
    boolean,
    floating,
    hex_digest,
    integer,
    lower_identifier,
    load_toml,
    referenced_config,
    repo_path,
    require_exact_keys,
    required_table,
    string,
)
from galaxea_a1_runtime.schema import A1_STATE_NAMES, JOINT_ACTION_NAMES_RAD

if TYPE_CHECKING:
    from galaxea_a1_runtime.configuration.system import SystemConfig

CONTRACT = "galaxea_a1_joint_chunk_relative_v1"
EEF_CONTRACT = "galaxea_eef_episode_xyzw_v1"
ACTION_DIMS = {CONTRACT: len(JOINT_ACTION_NAMES_RAD), EEF_CONTRACT: 8}
HORIZON = 32
REPLAN_STEPS = (8, 16, HORIZON)
MODEL_DIM = 32
JOINT_REFERENCE = slice(7, 13)
INPUT_SIZE = (224, 224)
DENOISING_STEPS = 10


@dataclass(frozen=True)
class KitchenCheckpoint:
    path: Path
    sha256: str


@dataclass(frozen=True)
class KitchenConfig:
    system: SystemConfig
    weights_id: str
    action_contract: str
    checkpoints: dict[str, KitchenCheckpoint]
    python: Path
    collection_id: str
    prompts: dict[str, str]
    ood_tasks: frozenset[str]
    rate_hz: float
    steps_per_chunk: int
    max_steps: int | None
    dry_run_chunks: int
    recording_enabled: bool
    recording_root: Path | None

    @property
    def action_dim(self) -> int:
        return ACTION_DIMS[self.action_contract]

    @property
    def checkpoint(self) -> Path:
        return self.checkpoints[self.weights_id].path

    @property
    def sha256(self) -> str:
        return self.checkpoints[self.weights_id].sha256


def _checkpoint(data: dict, root: Path) -> KitchenCheckpoint:
    return KitchenCheckpoint(
        path=repo_path(root, string(data, "checkpoint")),
        sha256=hex_digest(string(data, "sha256"), 64, label="Kitchen model sha256"),
    )


def load_config(
    path: Path, root: Path, *, weights_id: str | None = None
) -> KitchenConfig:
    from embodied_ops import load_task_catalog

    from galaxea_a1_runtime.configuration.system import load_system_config

    _, root, data = load_toml(path, repo_root=root)
    tasks_key = "tasks" if "tasks" in data else "prompts"
    require_exact_keys(
        data,
        required={"system", "model", tasks_key, "execution", "recording"},
        label="Kitchen deployment",
    )
    model = required_table(data, "model")
    execution = required_table(data, "execution")
    recording = required_table(data, "recording")
    recording_enabled = boolean(recording, "camera_videos_enabled")
    require_exact_keys(
        recording,
        required={"camera_videos_enabled", "output_root"}
        if recording_enabled
        else {"camera_videos_enabled"},
        label="Inference recording",
    )
    recording_root = (
        repo_path(root, string(recording, "output_root")) if recording_enabled else None
    )
    contract = (
        CONTRACT if "action_contract" not in model else string(model, "action_contract")
    )
    if contract not in ACTION_DIMS:
        raise ValueError(f"Unsupported π0.5 action contract {contract!r}")
    contract_key = {"action_contract"} & model.keys()
    if "checkpoints" in model:
        require_exact_keys(
            model,
            required={"default", "checkpoints", "python"} | contract_key,
            label="Kitchen model",
        )
        default_weights = string(model, "default")
        checkpoints = {}
        for entry in required_table(model, "checkpoints"):
            lower_identifier(entry, label="Kitchen weights ID")
            table = required_table(model["checkpoints"], entry)
            require_exact_keys(
                table,
                required={"checkpoint", "sha256"},
                label=f"Kitchen weights {entry}",
            )
            checkpoints[entry] = _checkpoint(table, root)
        if default_weights not in checkpoints:
            raise ValueError(
                "Kitchen default weights are missing from the configuration"
            )
    else:
        require_exact_keys(
            model,
            required={"checkpoint", "sha256", "python"} | contract_key,
            label="Kitchen model",
        )
        default_weights = "default"
        checkpoints = {default_weights: _checkpoint(model, root)}
    selected_weights = default_weights if weights_id is None else weights_id
    if selected_weights not in checkpoints:
        raise ValueError(f"Unknown Kitchen weights {selected_weights!r}")
    if tasks_key == "tasks":
        catalog = load_task_catalog(
            referenced_config(data, root, key="tasks"), repo_root=root
        )
        collection_id = catalog.catalog_id
        prompts = {task.task_id: task.prompt for task in catalog.tasks}
        ood_tasks = frozenset(
            task.task_id for task in catalog.tasks if task.distribution == "ood"
        )
    else:
        collection_id = "kitchen-object-placement"
        legacy_prompts = required_table(data, "prompts")
        require_exact_keys(
            legacy_prompts, required={"banana", "milk", "oreo"}, label="Kitchen tasks"
        )
        prompts = {task: string(legacy_prompts, task) for task in legacy_prompts}
        ood_tasks = frozenset()
    execution_keys = {"rate_hz", "steps_per_chunk", "dry_run_chunks"}
    budget_key = next(
        (key for key in ("max_steps", "max_chunks") if key in execution), None
    )
    if budget_key is not None:
        execution_keys.add(budget_key)
    require_exact_keys(execution, required=execution_keys, label="Kitchen execution")
    steps_per_chunk = integer(execution, "steps_per_chunk")
    max_steps = None
    if budget_key is not None:
        max_steps = integer(execution, budget_key)
        if budget_key == "max_chunks":
            max_steps *= steps_per_chunk
    config = KitchenConfig(
        system=load_system_config(referenced_config(data, root), repo_root=root),
        weights_id=selected_weights,
        action_contract=contract,
        checkpoints=checkpoints,
        python=absolute_path(root, string(model, "python")),
        collection_id=collection_id,
        prompts=prompts,
        ood_tasks=ood_tasks,
        rate_hz=floating(execution, "rate_hz"),
        steps_per_chunk=steps_per_chunk,
        max_steps=max_steps,
        dry_run_chunks=integer(execution, "dry_run_chunks"),
        recording_enabled=recording_enabled,
        recording_root=recording_root,
    )
    if (
        config.steps_per_chunk not in REPLAN_STEPS
        or min(config.rate_hz, config.dry_run_chunks) <= 0
        or (config.max_steps is not None and config.max_steps <= 0)
    ):
        raise ValueError("Invalid Kitchen execution rate or chunk count")
    if not os.access(config.python, os.X_OK):
        raise FileNotFoundError(config.python)
    return config


def registered_pi05_deployments(root: Path) -> dict[str, tuple[Path, KitchenConfig]]:
    """Find deployment configs by their task catalog identifier."""
    deployments = {}
    for path in sorted((root / "configs/deployments/pi05").glob("*.toml")):
        _, _, data = load_toml(path, repo_root=root)
        model = data.get("model", {})
        if not isinstance(model, dict) or not (
            {"checkpoints", "checkpoint"} & model.keys()
        ):
            continue
        config = load_config(path, root)
        if config.collection_id in deployments:
            raise ValueError(f"Duplicate π0.5 collection {config.collection_id!r}")
        deployments[config.collection_id] = (path, config)
    return deployments


def load_verified_stats(
    checkpoint: Path,
    sha256: str,
    *,
    expected_contract: str | None = None,
    system: SystemConfig | None = None,
) -> tuple[dict, dict]:
    receipt = json.loads((checkpoint / "complete.json").read_text())
    verified = json.loads((checkpoint / "verified.json").read_text())
    weight = checkpoint / "model.safetensors"
    payload = (checkpoint / "norm_stats.json").read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    contract = receipt.get("provenance", {}).get("dataset_contract")
    if (
        receipt.get("completed") is not True
        or receipt.get("sha256") != sha256
        or verified.get("sha256") != sha256
        or receipt.get("bytes") != weight.stat().st_size
        or receipt.get("stats_sha256") != digest
        or verified.get("stats_sha256") != digest
        or contract not in ACTION_DIMS
        or (expected_contract is not None and contract != expected_contract)
    ):
        raise ValueError("Kitchen checkpoint and verified receipt differ")
    metadata = json.loads(payload)
    if (
        metadata.get("dataset_contract") != contract
        or metadata.get("action_horizon") != HORIZON
    ):
        raise ValueError("Kitchen normalization has the wrong action contract")
    if contract == EEF_CONTRACT:
        manifest_payload = (checkpoint / "manifest.json").read_bytes()
        manifest_hash = hashlib.sha256(manifest_payload).hexdigest()
        if metadata.get("source_manifest_sha256") != manifest_hash:
            raise ValueError("π0.5 EEF statistics do not match the training manifest")
        if system is not None:
            manifest = json.loads(manifest_payload)
            eef = manifest["eef"]
            training_ik = eef["kinematics"]
            training_action = eef["action"]
            ik = system.eef_ik
            if (
                training_ik["base_link"] != ik.base_link
                or training_ik["tip_link"] != ik.tip_link
                or tuple(training_ik["joint_names"]) != system.joint_safety.names
                or training_ik["urdf_sha256"]
                != hashlib.sha256(ik.urdf.read_bytes()).hexdigest()
                or training_action["gripper_stroke_min_mm"]
                != system.gripper.stroke_min_mm
                or training_action["gripper_stroke_max_mm"]
                != system.gripper.stroke_max_mm
            ):
                raise ValueError(
                    "π0.5 EEF training and runtime geometry or gripper scale differ"
                )
    stats = metadata["norm_stats"]
    for key, dim in (
        ("state", len(A1_STATE_NAMES)),
        ("actions", ACTION_DIMS[contract]),
    ):
        for name in ("mean", "std", "q01", "q99"):
            value = np.asarray(stats[key][name], dtype=np.float32)
            if value.shape != (dim,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid Kitchen statistics for {key}.{name}")
            stats[key][name] = value
        if np.any(stats[key]["q99"] < stats[key]["q01"]):
            raise ValueError(f"Invalid Kitchen quantile order for {key}")
    return receipt, stats


def decode_actions(
    normalized: np.ndarray, state: np.ndarray, stats: dict, *, contract: str = CONTRACT
) -> tuple[np.ndarray, int]:
    """Undo quantile scaling, restoring the observed joint reference for joint policies."""
    if normalized.shape != (HORIZON, MODEL_DIM) or not np.isfinite(normalized).all():
        raise ValueError("Kitchen actions must be a finite 32x32 tensor")
    q01, q99 = stats["q01"], stats["q99"]
    actions = (normalized[:, : ACTION_DIMS[contract]] + 1.0) / 2.0 * (
        q99 - q01 + 1e-6
    ) + q01
    if contract == CONTRACT:
        actions[:, :-1] += state[JOINT_REFERENCE]
    if not np.isfinite(actions).all():
        raise ValueError("Kitchen action decode overflowed")
    gripper = actions[:, -1]
    capped = int(np.count_nonzero((gripper < 0.0) | (gripper > 1.0)))
    np.clip(gripper, 0.0, 1.0, out=gripper)
    return actions, capped


def commands_for_chunk(
    actions: np.ndarray, config: KitchenConfig, *, steps: int | None = None
) -> list[dict[str, float]]:
    """Validate the prefix before submitting its first command."""
    prefix = actions[: config.steps_per_chunk if steps is None else steps]
    joints = prefix[:, :-1]
    lower = np.asarray(config.system.joint_safety.lower_limits)
    upper = np.asarray(config.system.joint_safety.upper_limits)
    outside = np.argwhere((joints < lower) | (joints > upper))
    if outside.size:
        step, joint = outside[0]
        raise ValueError(
            f"Kitchen action step {step + 1}, {JOINT_ACTION_NAMES_RAD[joint]} "
            f"{joints[step, joint]:.6f} is outside [{lower[joint]}, {upper[joint]}]"
        )
    return [
        dict(zip(JOINT_ACTION_NAMES_RAD, map(float, row), strict=True))
        for row in prefix
    ]


def configure_openpi(root: Path, receipt: dict, scratch: Path) -> None:
    _, _, backend = load_toml(
        Path("configs/inference/backends/openpi_pi05.toml"), repo_root=root
    )
    source = required_table(backend, "source")
    checkout = repo_path(root, string(source, "checkout"))
    revision = string(source, "revision")
    verified_revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    upstream = receipt["provenance"]["openpi_commit"]
    paths = [
        "src/openpi/models",
        "src/openpi/models_pytorch",
        "src/openpi/policies/libero_policy.py",
        "src/openpi/shared",
        "src/openpi/transforms.py",
    ]
    if (
        verified_revision != revision
        or subprocess.run(
            ["git", "-C", str(checkout), "diff", "--quiet", upstream, "--", *paths],
            check=False,
        ).returncode
    ):
        raise RuntimeError(
            "OpenPI actor source differs from the pinned training implementation"
        )
    dependencies = (
        checkout
        / ".venv"
        / f"lib/python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    overlay = scratch / "transformers"
    shutil.copytree(dependencies / "transformers", overlay, copy_function=os.symlink)
    replacements = checkout / "src/openpi/models_pytorch/transformers_replace"
    for patch in replacements.rglob("*.py"):
        dest = overlay / patch.relative_to(replacements)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.unlink(missing_ok=True)
        dest.symlink_to(patch)
    sys.path[1:1] = [
        str(scratch),
        str(dependencies),
        str(checkout / "src"),
        str(checkout / "packages/openpi-client/src"),
    ]


def kitchen_rgb(image: np.ndarray) -> np.ndarray:
    """Apply the RGB resize used for Kitchen training and action inference."""
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError("Kitchen images must be RGB uint8")
    if image.shape[:2] == INPUT_SIZE:
        return image
    return np.asarray(
        Image.fromarray(image).resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    )


class KitchenActor:
    def __init__(
        self,
        checkpoint: Path,
        sha256: str,
        root: Path,
        scratch: Path,
        *,
        device: str = "cuda:0",
    ) -> None:
        # Import CUDA and its paired torchvision from the selected GPU interpreter.
        import torch
        import torchvision  # noqa: F401

        receipt, self.stats = load_verified_stats(checkpoint, sha256)
        self.contract = receipt["provenance"]["dataset_contract"]
        configure_openpi(root, receipt, scratch)
        from openpi.models.model import ModelType
        from openpi.models.tokenizer import PaligemmaTokenizer
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
        from openpi.policies.libero_policy import LiberoInputs
        from openpi.shared.normalize import NormStats
        from openpi.transforms import Normalize, PadStatesAndActions, TokenizePrompt
        from safetensors.torch import load_model

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable on the Galaxea host. Check the NVIDIA driver."
            )
        torch.set_num_threads(4)
        torch.empty(1, device=self.device).zero_()
        self.inputs = LiberoInputs(ModelType.PI05)
        self.normalize = Normalize(
            {"state": NormStats(**self.stats["state"])}, use_quantiles=True, strict=True
        )
        self.tokenize = TokenizePrompt(
            PaligemmaTokenizer(max_len=200), discrete_state_input=True
        )
        self.pad = PadStatesAndActions(MODEL_DIM)
        model = PI0Pytorch(
            SimpleNamespace(
                pi05=True,
                paligemma_variant="gemma_2b",
                action_expert_variant="gemma_300m",
                dtype="float32",
                action_dim=MODEL_DIM,
                action_horizon=HORIZON,
                pytorch_compile_mode=None,
            )
        )
        load_model(
            model,
            str(checkpoint / "model.safetensors"),
            strict=True,
            device="cpu",
        )
        self.model = model.eval().to(self.device)

    def predict(
        self, front: np.ndarray, wrist: np.ndarray, state: np.ndarray, prompt: str
    ) -> tuple[np.ndarray, int]:
        if state.shape != (len(A1_STATE_NAMES),) or not np.isfinite(state).all():
            raise ValueError("Kitchen observation requires 14 finite state values")
        sample = self.inputs(
            {
                "observation/image": kitchen_rgb(front),
                "observation/wrist_image": kitchen_rgb(wrist),
                "observation/state": state,
                "prompt": prompt,
            }
        )
        sample = self.pad(self.tokenize(self.normalize(sample)))
        torch = self.torch
        obs = SimpleNamespace(
            images={
                key: (
                    torch.from_numpy(value.copy()).permute(2, 0, 1).float() / 127.5 - 1
                )[None].to(self.device)
                for key, value in sample["image"].items()
            },
            image_masks={
                key: torch.tensor([bool(valid)], device=self.device)
                for key, valid in sample["image_mask"].items()
            },
            state=torch.as_tensor(sample["state"][None], device=self.device),
            tokenized_prompt=torch.as_tensor(
                sample["tokenized_prompt"][None], device=self.device
            ),
            tokenized_prompt_mask=torch.as_tensor(
                sample["tokenized_prompt_mask"][None], device=self.device
            ),
            token_ar_mask=None,
            token_loss_mask=None,
        )
        prediction = self.model.sample_actions(
            self.device, obs, num_steps=DENOISING_STEPS
        )
        if prediction.shape != (1, HORIZON, MODEL_DIM):
            raise ValueError(f"Unexpected Kitchen model output {prediction.shape}")
        return decode_actions(
            prediction[0].float().cpu().numpy(),
            state,
            self.stats["actions"],
            contract=self.contract,
        )
