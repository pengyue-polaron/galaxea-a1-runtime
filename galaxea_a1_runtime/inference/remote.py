"""Staged ROS-free remote inference provider and GraspGen client on embodied-ops v0.11.

Provides declarative TOML profile loading and ``embodied_ops.inference`` re-exports for
new ROS-free clients. Existing ``apps/pi05``, ``apps/lingbot``, and ``apps/graspgenx``
apps continue to use their current local transports until migrated.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from embodied_ops.inference import (
    ExternalEndpointProvider,
    GraspGenHttpClient,
    GraspGenHttpError,
    InferenceEndpoint,
    JointActionContract,
    ManagedInferenceLease,
    ManagedResource,
)

__all__ = [
    "ExternalEndpointProvider",
    "GraspGenHttpClient",
    "GraspGenHttpError",
    "InferenceEndpoint",
    "JointActionContract",
    "ManagedInferenceLease",
    "ManagedResource",
    "load_external_inference_provider",
]


def load_external_inference_provider(path: Path) -> ExternalEndpointProvider:
    """Load declarative ``[profiles.<name>]`` endpoints from a tracked TOML file."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    endpoints: dict[str, InferenceEndpoint] = {}
    for name, cfg in (raw.get("profiles") or {}).items():
        if not isinstance(cfg, dict):
            raise ValueError(f"profile {name!r} must be a TOML table")
        protocol = str(cfg.get("protocol", "http"))
        url = str(cfg.get("url") or f"{protocol}://127.0.0.1:{int(cfg['port'])}")
        model_id = str(cfg.get("model_id", name))
        meta: dict[str, Any] = {
            k: v
            for k, v in cfg.items()
            if k not in ("protocol", "url", "port", "model_id")
        }
        endpoints[str(name)] = InferenceEndpoint(
            url=url, protocol=protocol, model_id=model_id, metadata=meta
        )
    return ExternalEndpointProvider(endpoints)
