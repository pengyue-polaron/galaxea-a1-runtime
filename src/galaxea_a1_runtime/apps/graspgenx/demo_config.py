"""Strict configuration for the local AI demo panel."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import shutil

from galaxea_a1_runtime.configuration.base import (
    load_toml,
    require_exact_keys,
    string,
    floating,
    integer,
)
from .pick_config import load_pick_config


@dataclass(frozen=True)
class DemoConfig:
    path: Path
    root: Path
    pick_config: Path
    codex_executable: Path
    agent_timeout_s: float
    pointcloud_port: int
    grasp_port: int
    fast_targets: tuple[str, ...]


def _resolve_codex_executable(raw: str, root: Path) -> Path:
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        return candidate
    if "/" in raw:
        return (root / candidate).absolute()
    found = shutil.which(raw)
    if found:
        return Path(found).resolve()
    nvm_dir = Path.home() / ".nvm/versions/node"
    if nvm_dir.is_dir():
        matches = sorted(nvm_dir.glob(f"*/bin/{raw}"), reverse=True)
        if matches:
            return matches[0].resolve()
    return (root / candidate).absolute()


def load_demo_config(path: Path, *, repo_root: Path | None = None):
    path, root, raw = load_toml(path, repo_root=repo_root)
    require_exact_keys(raw, required={"demo"}, label="demo config")
    data = raw["demo"]
    require_exact_keys(
        data,
        required={
            "pick_config",
            "codex_executable",
            "agent_timeout_s",
            "pointcloud_port",
            "grasp_port",
            "fast_targets",
        },
        label="demo",
    )
    pick = (root / string(data, "pick_config")).absolute()
    load_pick_config(pick, repo_root=root)
    targets = data["fast_targets"]
    if (
        not isinstance(targets, list)
        or not targets
        or any(
            not isinstance(t, str) or not t.strip() or t != t.strip() for t in targets
        )
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("fast_targets must contain unique nonempty object names")
    result = DemoConfig(
        path,
        root,
        pick,
        _resolve_codex_executable(string(data, "codex_executable"), root),
        floating(data, "agent_timeout_s"),
        integer(data, "pointcloud_port"),
        integer(data, "grasp_port"),
        tuple(targets),
    )
    if result.agent_timeout_s <= 0 or not 1 <= result.pointcloud_port <= 65535:
        raise ValueError("Invalid demo timeout or point-cloud port")
    if (
        not 1 <= result.grasp_port <= 65535
        or result.grasp_port == result.pointcloud_port
    ):
        raise ValueError("Grasp viewer requires a distinct valid port")
    return result
