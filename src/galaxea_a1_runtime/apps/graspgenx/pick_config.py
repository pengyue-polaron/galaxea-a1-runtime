"""Strict operator-owned configuration for the conversational pick workflow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from galaxea_a1_runtime.configuration.base import (
    boolean,
    floating,
    integer,
    load_toml,
    require_exact_keys,
    string,
)
from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.apps.reset.config import load_a1_home_pose

# Small matrix/surface operations are faster without nested BLAS thread pools.
NUMERICAL_WORKER_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


PATH_KEYS = {
    "system",
    "reset_pose",
    "planning_seed_pose",
    "camera_info",
    "calibration",
    "tool",
    "model_python",
    "checkpoint_root",
    "gripper_assets",
}
FLOAT_KEYS = {
    "grasp_arrival_position_tolerance_m",
    "place_source_mask_margin_m",
    "place_release_clearance_m",
    "place_edge_clearance_m",
    "place_transfer_clearance_m",
    "place_plane_tolerance_m",
    "place_max_tilt_rad",
    "place_min_depth_fraction",
    "capture_duration_s",
    "capture_joint_range_rad",
    "capture_skew_s",
    "selection_timeout_s",
    "session_idle_timeout_s",
    "scene_change_m",
    "clearance_m",
    "contact_distance_m",
    "approach_m",
    "lift_m",
    "empty_gripper_max_m",
    "min_move_s",
    "self_mask_distance_m",
    "fixture_radius_m",
    "fixture_min_base_z_m",
}
INT_KEYS = {
    "place_selection_attempts",
    "num_grasps",
    "collision_samples",
    "arm_samples",
    "path_samples",
    "ik_attempts",
    "arrival_attempts",
    "max_candidates",
    "generation_attempts",
    "seed",
}


@dataclass(frozen=True)
class PickConfig:
    path: Path
    root: Path
    paths: dict[str, Path]
    values: dict
    spool: Path

    def __getitem__(self, key):
        return self.values[key]


def load_pick_config(path: Path, *, repo_root: Path | None = None) -> PickConfig:
    path, root, data = load_toml(path, repo_root=repo_root)
    require_exact_keys(data, required={"paths", "pick"}, label="pick configuration")
    p, v = data["paths"], data["pick"]
    require_exact_keys(p, required=PATH_KEYS | {"spool"}, label="pick paths")
    require_exact_keys(
        v,
        required=FLOAT_KEYS
        | INT_KEYS
        | {
            "height_offsets_m",
            "place_yaw_offsets_rad",
            "gripper",
            "keep_runtime_alive",
        },
        label="pick behavior",
    )
    paths = {key: (root / string(p, key)).absolute() for key in PATH_KEYS}
    values = {key: floating(v, key) for key in FLOAT_KEYS}
    values.update({key: integer(v, key) for key in INT_KEYS})
    if any(value <= 0 for key, value in values.items() if key != "seed"):
        raise ValueError("Pick numeric settings must be positive")
    if (
        values["place_min_depth_fraction"] > 1
        or values["place_max_tilt_rad"] >= 1.5707963267948966
    ):
        raise ValueError("Invalid placement support constraints")
    offsets = v["height_offsets_m"]
    if (
        not isinstance(offsets, list)
        or not offsets
        or any(
            isinstance(x, bool)
            or not isinstance(x, (float, int))
            or not 0 <= x <= values["contact_distance_m"] * 2
            for x in offsets
        )
    ):
        raise ValueError(
            "height_offsets_m must be finite nonnegative contact-local offsets"
        )
    import math

    yaws = v["place_yaw_offsets_rad"]
    if (
        not isinstance(yaws, list)
        or not yaws
        or any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(x)
            or abs(x) > math.pi
            for x in yaws
        )
    ):
        raise ValueError(
            "place_yaw_offsets_rad requires finite horizontal rotations within pi"
        )
    values["place_yaw_offsets_rad"] = tuple(float(x) for x in yaws)
    values["height_offsets_m"] = tuple(float(x) for x in offsets)
    values["keep_runtime_alive"] = boolean(v, "keep_runtime_alive")
    values["gripper"] = string(v, "gripper")
    if Path(values["gripper"]).name != values["gripper"]:
        raise ValueError("Invalid gripper id")
    if values["path_samples"] < 2 or values["seed"] < 0:
        raise ValueError("Invalid path or lift settings")
    system = load_system_config(paths["system"], repo_root=root)
    load_a1_home_pose(paths["reset_pose"], system=system, repo_root=root)
    load_a1_home_pose(paths["planning_seed_pose"], system=system, repo_root=root)
    spool = (root / string(p, "spool")).resolve()
    if not spool.is_relative_to(root / "outputs"):
        raise ValueError("Pick spool must live under outputs/")
    return PickConfig(path, root, paths, values, spool)


def validate_pick_artifacts(config: PickConfig) -> None:
    """Resolve local model/calibration assets before any hardware startup."""
    import json

    paths, values = config.paths, config.values
    for key, value in paths.items():
        if not value.exists():
            raise ValueError(f"pick {key} does not exist: {value}")
    for role in ("gen", "dis"):
        directory = paths["checkpoint_root"] / "release" / role
        if not directory.is_dir() or not any(directory.iterdir()):
            raise ValueError(f"Missing GraspGenX checkpoint: {directory}")
    system = load_system_config(paths["system"], repo_root=config.root)
    front = system.cameras.front
    info = json.loads(paths["camera_info"].read_text())
    if (
        not front.depth
        or not front.align_depth_to_color
        or (info["width"], info["height"]) != (front.width, front.height)
    ):
        raise ValueError(
            "Pick requires configured, aligned AgentView depth and matching intrinsics"
        )
    from .deployment_calibration import load_robot_calibration
    from .robot_plan import load_tool

    calibration = load_robot_calibration(paths["calibration"], system)
    load_tool(
        paths["tool"],
        {
            "gripper": values["gripper"],
            "arguments": {"gripper_assets": str(paths["gripper_assets"])},
        },
        calibration,
        system,
    )
