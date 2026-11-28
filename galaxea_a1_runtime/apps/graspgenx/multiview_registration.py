"""Fit one provisional CAD-to-camera transform and evaluate held-out poses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from galaxea_a1_runtime.apps.graspgenx.calibration import read_record, write_record
from galaxea_a1_runtime.apps.graspgenx.model_registration import (
    arm_surface,
    rigid_fit,
    visible_points,
)
from galaxea_a1_runtime.configuration.system import load_system_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--captures", type=Path, nargs="+", required=True)
    parser.add_argument("--masks", type=Path, nargs="+", required=True)
    parser.add_argument("--training-count", type=int, required=True)
    parser.add_argument("--initial-fit", type=Path, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--max-distance-m", type=float, required=True)
    parser.add_argument("--trim-fraction", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.captures) != len(args.masks) or not 1 < args.training_count < len(
        args.captures
    ):
        raise ValueError(
            "Need paired capture/mask inputs, multiple training poses and a held-out pose"
        )
    if (
        min(args.samples, args.iterations) <= 0
        or not 0 < args.max_distance_m < float("inf")
        or not 0 < args.trim_fraction <= 1
    ):
        raise ValueError("Invalid search parameters")
    if args.output.exists():
        raise FileExistsError(args.output)
    import cv2
    from scipy.spatial import cKDTree

    system = load_system_config(args.system)
    views = []
    for capture, mask_path in zip(args.captures, args.masks, strict=True):
        report = read_record(capture / "report.json")
        with np.load(capture / "capture.npz", allow_pickle=False) as archive:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            depth = archive["depth_mm"]
            if (
                mask is None
                or mask.shape != depth.shape
                or not np.isin(mask, [0, 255]).all()
            ):
                raise ValueError("Invalid reviewed arm mask")
            target = archive["xyz_m"][mask[depth > 0] > 0]
            bgr = archive["color_bgr"].copy()
        if len(target) < 100 or report["camera_serial"] != system.cameras.front.serial:
            raise ValueError("Insufficient observations or wrong camera")
        _, points, normals, _ = arm_surface(system, report, args.samples)
        k = np.asarray(report["camera_info"]["k"]).reshape(3, 3)
        views.append((points, normals, k, cKDTree(target), target, bgr, report))
    pose = np.asarray(
        read_record(args.initial_fit)["candidates"][0]["camera_from_base"]
    )
    for _ in range(args.iterations):
        sources, targets = [], []
        for points, normals, k, tree, target, _, _ in views[: args.training_count]:
            visible = visible_points(points, normals, pose, k)
            distances, nearest = tree.query(visible)
            indices = np.flatnonzero(distances < args.max_distance_m)
            indices = indices[
                np.argsort(distances[indices])[: int(len(indices) * args.trim_fraction)]
            ]
            if len(indices) < 100:
                raise RuntimeError(
                    "Insufficient fit correspondences in a training pose"
                )
            sources.append(visible[indices])
            targets.append(target[nearest[indices]])
        update = rigid_fit(np.concatenate(sources), np.concatenate(targets))
        pose = update @ pose
        if np.linalg.norm(update - np.eye(4)) < 1e-6:
            break
    args.output.mkdir(parents=True)
    rows = []
    for i, (points, normals, k, tree, target, bgr, report) in enumerate(views):
        visible = visible_points(points, normals, pose, k)
        forward = tree.query(visible)[0]
        backward = cKDTree(visible).query(target)[0]
        rows.append(
            {
                "capture": str(args.captures[i]),
                "role": "training" if i < args.training_count else "held_out",
                "model_distance_quantiles_m": np.quantile(
                    forward, [0.5, 0.7, 0.9, 0.95]
                ).tolist(),
                "observed_distance_quantiles_m": np.quantile(
                    backward, [0.5, 0.7, 0.9, 0.95]
                ).tolist(),
            }
        )
        camera_points = points @ pose[:3, :3].T + pose[:3, 3]
        pixels, _ = cv2.projectPoints(
            camera_points,
            np.zeros(3),
            np.zeros(3),
            k,
            np.asarray(report["camera_info"]["d"]),
        )
        layer = bgr.copy()
        for u, v in np.round(pixels[:, 0]).astype(int):
            if 0 <= u < layer.shape[1] and 0 <= v < layer.shape[0]:
                layer[v, u] = [0, 255, 255]
        cv2.imwrite(
            str(args.output / f"overlay_{i}.png"),
            cv2.addWeighted(bgr, 0.5, layer, 0.5, 0),
        )
    result = {
        "status": "provisional_requires_physical_validation",
        "robot_execution_allowed": False,
        "camera_from_base": pose.tolist(),
        "base_from_camera": np.linalg.inv(pose).tolist(),
        "views": rows,
        "arguments": {
            key: [str(p) for p in value]
            if isinstance(value, list)
            else str(value)
            if isinstance(value, Path)
            else value
            for key, value in vars(args).items()
        },
        "limitations": [
            "Incomplete CAD fixtures/finger geometry and partial surface observations",
            "Surface residual is not physical targeting error",
            "No independent measured base-frame reference points",
        ],
    }
    write_record(args.output / "report.json", result)
    print(rows)


if __name__ == "__main__":
    main()
