"""Fit and verify an AgentView-to-A1 transform from measured point pairs.

This consumes measurement artifacts, not robot commands. It never opens hardware.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from galaxea_a1_runtime.configuration.base import require_exact_keys
from galaxea_a1_runtime.configuration.system import SystemConfig, load_system_config

CAMERA_FRAME = "agentview_color_optical"
SCENE_FRAME = "color optical; x right, y down, z forward; meters"
SE3_ATOL = 1e-5
MEASUREMENT_KEYS = {
    "schema_version",
    "camera_serial",
    "camera_frame",
    "base_link",
    "units",
    "setup_id",
    "measured_at",
    "measured_by",
    "fit_camera_points_m",
    "fit_base_points_m",
    "check_camera_points_m",
    "check_base_points_m",
}
CALIBRATION_KEYS = {
    "schema_version",
    "measurements",
    "max_error_m",
    "min_span_m",
    "base_from_camera",
    "fit_errors_m",
    "check_errors_m",
    "urdf_sha256",
}


def read_record(path: Path) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    result = json.loads(path.read_text(), object_pairs_hook=pairs)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return result


def write_record(path: Path, data: dict) -> None:
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(payload)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def positive(value: float, label: str) -> float:
    if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return float(value)


def provenance(record: dict) -> None:
    if type(record["schema_version"]) is not int or record["schema_version"] != 1:
        raise ValueError("Unsupported measurement schema_version")
    for key in ("setup_id", "measured_by", "measured_at"):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"{key} must identify the physical measurement")
    when = datetime.fromisoformat(record["measured_at"])
    if when.tzinfo is None or when > datetime.now(when.tzinfo):
        raise ValueError("measured_at needs a timezone and cannot be in the future")


def transform(value, label: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{label} must be a finite 4x4 transform")
    rotation = matrix[:3, :3]
    if (
        not np.allclose(matrix[3], [0, 0, 0, 1], atol=SE3_ATOL, rtol=0)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=SE3_ATOL, rtol=0)
        or not np.isclose(np.linalg.det(rotation), 1, atol=SE3_ATOL, rtol=0)
    ):
        raise ValueError(f"{label} must be a rigid, proper SE(3) transform")
    return matrix


def _points(value, count: int, dimensions: int, span: float, label: str) -> np.ndarray:
    points = np.asarray(value, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < count
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"{label}: need at least {count} finite XYZ points in meters")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError(f"{label}: duplicate measurement points")
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    if singular[dimensions - 1] / np.sqrt(len(points)) < span:
        raise ValueError(
            f"{label}: insufficient spatial spread; collect more viewpoints/heights"
        )
    return points


def fit_calibration(
    measurements: dict, system: SystemConfig, *, max_error_m: float, min_span_m: float
) -> dict:
    require_exact_keys(measurements, required=MEASUREMENT_KEYS, label="measurements")
    provenance(measurements)
    expected = {
        "camera_serial": system.cameras.front.serial,
        "camera_frame": CAMERA_FRAME,
        "base_link": system.eef_ik.base_link,
        "units": "m",
    }
    for key, value in expected.items():
        if measurements[key] != value:
            raise ValueError(f"Measurement {key} must be {value!r}")
    max_error_m = positive(max_error_m, "max_error_m")
    min_span_m = positive(min_span_m, "min_span_m")
    fit_c, fit_b, check_c, check_b = [
        _points(measurements[key], count, dims, min_span_m, key)
        for key, count, dims in (
            ("fit_camera_points_m", 6, 3),
            ("fit_base_points_m", 6, 3),
            ("check_camera_points_m", 3, 2),
            ("check_base_points_m", 3, 2),
        )
    ]
    if fit_c.shape != fit_b.shape or check_c.shape != check_b.shape:
        raise ValueError("Camera and base measurements must be paired one-to-one")
    for camera in (fit_c, check_c):
        if np.any(camera[:, 2] <= 0):
            raise ValueError("Optical camera points must have positive depth")
    for train, check in ((fit_c, check_c), (fit_b, check_b)):
        if any(np.any(np.all(train == point, axis=1)) for point in check):
            raise ValueError("Check points must be independent of fitting points")
    centered_c, centered_b = fit_c - fit_c.mean(0), fit_b - fit_b.mean(0)
    u, _, vt = np.linalg.svd(centered_c.T @ centered_b)
    correction = np.diag([1.0, 1.0, np.linalg.det(vt.T @ u.T)])
    rotation = vt.T @ correction @ u.T
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = fit_b.mean(0) - rotation @ fit_c.mean(0)
    transform(result, "base_from_camera")
    errors = [
        np.linalg.norm(c @ rotation.T + result[:3, 3] - b, axis=1)
        for c, b in ((fit_c, fit_b), (check_c, check_b))
    ]
    if max(float(error.max()) for error in errors) > max_error_m:
        raise ValueError(
            f"Calibration exceeds {max_error_m:g} m: "
            f"fit max={errors[0].max():.6g}, independent check max={errors[1].max():.6g}"
        )
    return {
        "schema_version": 1,
        "measurements": measurements,
        "max_error_m": max_error_m,
        "min_span_m": min_span_m,
        "base_from_camera": result.tolist(),
        "fit_errors_m": errors[0].tolist(),
        "check_errors_m": errors[1].tolist(),
        "urdf_sha256": sha256(system.eef_ik.urdf),
    }


def load_calibration(path: Path, system: SystemConfig) -> dict:
    record = read_record(path)
    require_exact_keys(record, required=CALIBRATION_KEYS, label="calibration")
    if type(record["schema_version"]) is not int or record["schema_version"] != 1:
        raise ValueError("Unsupported calibration schema_version")
    if record["urdf_sha256"] != sha256(system.eef_ik.urdf):
        raise ValueError("Calibration URDF differs from System")
    recomputed = fit_calibration(
        record["measurements"],
        system,
        max_error_m=record["max_error_m"],
        min_span_m=record["min_span_m"],
    )
    for key in ("base_from_camera", "fit_errors_m", "check_errors_m"):
        a, b = np.asarray(record[key]), np.asarray(recomputed[key])
        if a.shape != b.shape or not np.allclose(a, b, atol=1e-10, rtol=0):
            raise ValueError(f"Stored calibration {key} differs from measured fit")
    return recomputed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--max-error-m", type=float, required=True)
    parser.add_argument("--min-span-m", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    system = load_system_config(args.system)
    result = fit_calibration(
        read_record(args.measurements),
        system,
        max_error_m=args.max_error_m,
        min_span_m=args.min_span_m,
    )
    write_record(args.output, result)
    print(
        json.dumps(
            {"output": str(args.output), "check_errors_m": result["check_errors_m"]}
        )
    )


if __name__ == "__main__":
    main()
