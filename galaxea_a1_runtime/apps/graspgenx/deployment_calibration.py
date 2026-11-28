"""Bind an operator-accepted model-registration result to the A1 deployment."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from galaxea_a1_runtime.apps.graspgenx.calibration import (
    load_calibration,
    read_record,
    sha256,
    transform,
    write_record,
)
from galaxea_a1_runtime.configuration.base import require_exact_keys
from galaxea_a1_runtime.configuration.system import load_system_config

RECORD_KIND = "operator_accepted_model_registration"
KEYS = {
    "schema_version",
    "kind",
    "source_path",
    "source_sha256",
    "setup_id",
    "accepted_at",
    "accepted_by",
    "decision",
    "gripper_id",
}


def load_robot_calibration(path, system):
    record = read_record(path)
    if record.get("kind") != RECORD_KIND:
        return load_calibration(path, system)
    require_exact_keys(record, required=KEYS, label="accepted registration")
    if type(record["schema_version"]) is not int or record["schema_version"] != 1:
        raise ValueError("Unsupported accepted-registration schema")
    for key in ("setup_id", "accepted_by", "decision", "source_path"):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"Missing acceptance provenance: {key}")
    when = datetime.fromisoformat(record["accepted_at"])
    if when.tzinfo is None or when > datetime.now(when.tzinfo):
        raise ValueError("Invalid acceptance timestamp")
    source = Path(record["source_path"])
    if not source.is_absolute():
        source = path.parent / source
    if sha256(source) != record["source_sha256"]:
        raise ValueError("Accepted calibration source changed")
    fit = read_record(source)
    expected = {
        "schema_version": 1,
        "method": "multiview_CAD_depth_registration",
        "camera_serial": system.cameras.front.serial,
        "units": "m",
        "source_frame": "front_color_optical_frame",
        "target_frame": system.eef_ik.base_link,
        "urdf_sha256": sha256(system.eef_ik.urdf),
    }
    for key, value in expected.items():
        if fit.get(key) != value:
            raise ValueError(
                f"Accepted calibration {key} differs from this installation"
            )
    if record["gripper_id"] != "galaxea_g1":
        raise ValueError("This accepted installation is the operator-confirmed G1")
    base = transform(fit["base_from_camera"], "base_from_camera")
    inverse = transform(fit["camera_from_base"], "camera_from_base")
    if not np.allclose(base @ inverse, np.eye(4), atol=1e-8, rtol=0):
        raise ValueError("Accepted transform inverse mismatch")
    return {
        "base_from_camera": base.tolist(),
        "setup_id": record["setup_id"],
        "acceptance": record,
        "limitations": fit["limitations"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--setup-id", required=True)
    parser.add_argument("--accepted-by", required=True)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    system = load_system_config(args.system)
    record = {
        "schema_version": 1,
        "kind": RECORD_KIND,
        "source_path": str(args.source.resolve()),
        "source_sha256": sha256(args.source),
        "setup_id": args.setup_id,
        "accepted_at": datetime.now(timezone.utc).isoformat(),
        "accepted_by": args.accepted_by,
        "decision": args.decision,
        "gripper_id": "galaxea_g1",
    }
    # Validate before publishing the create-only acceptance artifact.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="a1-calibration-acceptance-") as directory:
        staged = Path(directory) / "accepted.json"
        write_record(staged, record)
        load_robot_calibration(staged, system)
    write_record(args.output, record)
    print(
        f"Accepted camera calibration saved: {args.output}; tool mapping remains separate"
    )


if __name__ == "__main__":
    main()
