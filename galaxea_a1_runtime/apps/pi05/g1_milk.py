"""Registered offline π0.5 inference for G1 milk manipulation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from galaxea_a1_runtime.apps.pi05.kitchen_model import DENOISING_STEPS, configure_openpi
from galaxea_a1_runtime.configuration.base import (
    load_toml,
    repo_path,
    require_exact_keys,
    required_table,
    string,
)

CONFIG = Path("configs/deployments/g1/milk.toml")
JOINT_COUNT = 28
HORIZON = 16
MODEL_DIMS = 32
CONTRACT = "g1-dex3-28d-absolute-next-feedback-rad-h16-20hz-action4-v1"


def load_checkpoint(root: Path, config: dict, weights: str):
    models = required_table(config, "checkpoints")
    entry = required_table(models, weights)
    require_exact_keys(
        entry, required={"path", "sha256", "adapter_sha256"}, label=f"G1 {weights}"
    )
    root_dir = repo_path(root, string(entry, "path"))
    receipt = json.loads((root_dir / "complete.json").read_text())
    verified = json.loads((root_dir / "verified.json").read_text())
    stats_bytes = (root_dir / "norm_stats.json").read_bytes()
    profile_bytes = (root_dir / "g1-inference.json").read_bytes()
    adapter = root_dir / "g1_milk_data.py"
    provenance = receipt["provenance"]
    digest = string(entry, "sha256")
    stats_digest = hashlib.sha256(stats_bytes).hexdigest()
    if (
        receipt["completed"] is not True
        or receipt["sha256"] != digest
        or verified["sha256"] != digest
        or receipt["bytes"] != (root_dir / "model.safetensors").stat().st_size
        or receipt["stats_sha256"] != stats_digest
        or verified["stats_sha256"] != stats_digest
        or provenance["dataset_contract"] != CONTRACT
        or provenance["use_relative_actions"] is not False
        or hashlib.sha256(profile_bytes).hexdigest() != config["profile_sha256"]
        or hashlib.sha256(adapter.read_bytes()).hexdigest() != entry["adapter_sha256"]
    ):
        raise ValueError(
            f"G1 {weights} checkpoint, provenance, or verified files differ"
        )

    profile, meta = json.loads(profile_bytes), json.loads(stats_bytes)
    names = profile["joint_names"]
    if (
        meta["dataset_contract"] != CONTRACT
        or meta["action_horizon"] != HORIZON
        or profile["action_horizon"] != HORIZON
        or profile["fps"] != 20
        or profile["camera"] != "observation.images.agentview"
        or profile["use_relative_actions"] is not False
        or profile["dataset_revision"] != provenance["g1_milk_revision"]
        or len(names) != JOINT_COUNT
        or len(set(names)) != JOINT_COUNT
    ):
        raise ValueError(
            f"G1 {weights} has an incompatible observation/action contract"
        )
    stats = meta["norm_stats"]
    for key in ("state", "actions"):
        for field in ("mean", "std", "q01", "q99"):
            values = np.asarray(stats[key][field], dtype=np.float32)
            if values.shape != (JOINT_COUNT,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid G1 statistics for {key}.{field}")
        if np.any(np.asarray(stats[key]["q99"]) < np.asarray(stats[key]["q01"])):
            raise ValueError(f"Invalid G1 quantile order for {key}")
    return root_dir, receipt, profile, stats


def predict(checkpoint, root: Path, rgb: Path, state_file: Path, prompt: str):
    root_dir, receipt, profile, stats = checkpoint
    names = profile["joint_names"]
    measured = json.loads(state_file.read_text())
    if not isinstance(measured, dict) or set(measured) != set(names):
        raise ValueError(
            "State JSON must contain exactly the registered G1 joint names"
        )
    state = np.array([measured[name] for name in names], dtype=np.float32)
    if state.shape != (JOINT_COUNT,) or not np.isfinite(state).all():
        raise ValueError("Expected 28 finite joint positions in radians")

    import torch
    import torchvision  # noqa: F401

    with TemporaryDirectory(prefix="g1-openpi-") as directory:
        configure_openpi(root, receipt, Path(directory))
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
        from safetensors.torch import load_model

        # The checked, weight-specific adapter is the same code used during training.
        spec = importlib.util.spec_from_file_location(
            "g1_milk_data", root_dir / "g1_milk_data.py"
        )
        if spec is None or spec.loader is None:
            raise ValueError("Could not load the registered G1 transform")
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        transforms = adapter.G1Transforms(stats)
        with Image.open(rgb) as image:
            obs = adapter.observation(
                adapter.resize_action4(image), transforms.model_inputs(state, prompt)
            )

        torch.set_num_threads(4)
        device = torch.device("cuda:0")
        model = PI0Pytorch(
            SimpleNamespace(
                pi05=True,
                paligemma_variant="gemma_2b",
                action_expert_variant="gemma_300m",
                dtype="float32",
                action_dim=MODEL_DIMS,
                action_horizon=HORIZON,
                pytorch_compile_mode=None,
            )
        )
        load_model(
            model, str(root_dir / "model.safetensors"), strict=True, device="cpu"
        )
        model = model.eval().to(device)
        for field in ("images", "image_masks"):
            obs[field] = {
                key: tensor[None].to(device) for key, tensor in obs[field].items()
            }
        for field in ("state", "tokenized_prompt", "tokenized_prompt_mask"):
            obs[field] = obs[field][None].to(device)
        with torch.inference_mode():
            normalized = model.sample_actions(
                device, SimpleNamespace(**obs), num_steps=DENOISING_STEPS
            )
        if tuple(normalized.shape) != (1, HORIZON, MODEL_DIMS):
            raise ValueError("G1 policy returned an unexpected shape")
        absolute = transforms.absolute_actions(normalized[0].float().cpu().numpy())
        if absolute.shape != (HORIZON, JOINT_COUNT) or not np.isfinite(absolute).all():
            raise ValueError("Invalid G1 absolute joint prediction")
    return {
        "fps": profile["fps"],
        "joint_names": names,
        "absolute_targets_rad": absolute.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    validate = modes.add_parser("validate")
    validate.add_argument("--weights")
    offline = modes.add_parser("offline")
    offline.add_argument("--weights")
    offline.add_argument("--task", required=True)
    offline.add_argument("--rgb", type=Path, required=True)
    offline.add_argument("--state", type=Path, required=True)
    offline.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    try:
        _, _, config = load_toml(CONFIG, repo_root=root)
        require_exact_keys(
            config,
            required={"default", "profile_sha256", "checkpoints", "tasks"},
            label="G1 Milk",
        )
        models = required_table(config, "checkpoints")
        default = string(config, "default")
        if default not in models:
            raise ValueError("G1 default weights are not registered")
        tasks = required_table(config, "tasks")
        if args.mode == "validate":
            for weights in (args.weights,) if args.weights else models:
                _, _, profile, _ = load_checkpoint(root, config, weights)
                print(
                    f"[PASS] G1 Milk {weights} · {len(profile['joint_names'])} joints · {profile['fps']} Hz"
                )
        else:
            weights = args.weights or default
            prompt = string(tasks, args.task)
            checkpoint = load_checkpoint(root, config, weights)
            result = predict(checkpoint, root, args.rgb, args.state, prompt)
            with args.output.open("x") as output:
                output.write(
                    json.dumps({"weights": weights, "task": args.task, **result}) + "\n"
                )
            print(f"[PASS] G1 Milk {weights} offline prediction saved to {args.output}")
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"G1 Milk: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
