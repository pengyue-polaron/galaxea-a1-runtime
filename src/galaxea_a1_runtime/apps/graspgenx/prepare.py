"""Convert a diagnostic RGB-D snapshot and an object box into metric scene data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    selection.add_argument(
        "--mask", type=Path, help="Reviewed binary mask in original RGB pixels"
    )
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import cv2
    import numpy as np
    import pyrealsense2 as rs

    report = json.loads((args.capture / "report.json").read_text())
    with np.load(args.capture / "capture.npz", allow_pickle=False) as capture:
        if "camera_info" in report:
            info = report["camera_info"]
            if (
                info["frame_id"] != "front_color_optical_frame"
                or info["distortion_model"] != "plumb_bob"
            ):
                raise ValueError("Expected full AgentView color optical CameraInfo")
            rgb = capture["color_bgr"][:, :, ::-1].copy()
            depth = capture["depth_mm"].astype(np.float64) / 1000.0
            k = info["k"]
            report = {
                **report,
                "serial": report["camera_serial"],
                "color_intrinsics": {
                    "width": info["width"],
                    "height": info["height"],
                    "fx": k[0],
                    "fy": k[4],
                    "cx": k[2],
                    "cy": k[5],
                    "distortion": "distortion.brown_conrady",
                    "coeffs": info["d"],
                },
            }
        else:
            rgb = capture["rgb"].copy()
            depth = capture["aligned_depth_m"].copy()
    if rgb.shape != (*depth.shape, 3) or not np.isfinite(depth).all():
        raise ValueError("Invalid aligned RGB-D snapshot")
    if args.mask:
        mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
        if (
            mask is None
            or mask.shape != depth.shape
            or not np.isin(mask, [0, 255]).all()
        ):
            raise ValueError(
                "Mask must be a binary 0/255 image matching the original RGB dimensions"
            )
        selected = mask == 255
    else:
        x, y, w, h = args.box
        height, width = depth.shape
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            raise ValueError("Object box must be inside the original RGB image")
        rect = tuple(args.box)
        if (w, h) == (width, height):
            # GrabCut needs known background outside the initialization rectangle.
            if min(w, h) <= 2:
                raise ValueError("Image too small for a GrabCut background border")
            rect = (1, 1, w - 2, h - 2)
        mask = np.zeros(depth.shape, np.uint8)
        cv2.grabCut(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            mask,
            rect,
            np.zeros((1, 65), np.float64),
            np.zeros((1, 65), np.float64),
            5,
            cv2.GC_INIT_WITH_RECT,
        )
        selected = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    valid = depth > 0
    if np.count_nonzero(selected & valid) < 100:
        raise ValueError("Selected target has fewer than 100 valid depth points")

    # SDK deprojection honors the actual distortion model. Aligned depth uses
    # the full, uncropped color intrinsics, not the policy's square image ROI.
    k = report["color_intrinsics"]
    intr = rs.intrinsics()
    intr.width, intr.height = k["width"], k["height"]
    intr.fx, intr.fy, intr.ppx, intr.ppy = k["fx"], k["fy"], k["cx"], k["cy"]
    intr.model = getattr(rs.distortion, k["distortion"].split(".")[-1])
    intr.coeffs = k["coeffs"]
    v, u = np.nonzero(valid)
    points = np.asarray(
        [
            rs.rs2_deproject_pixel_to_point(intr, [int(a), int(b)], float(depth[b, a]))
            for a, b in zip(u, v)
        ],
        dtype=np.float32,
    )
    target = selected[v, u]
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        args.output / "scene.npz",
        scene_xyz=points,
        scene_rgb=rgb[v, u],
        target_mask=target,
    )
    cv2.imwrite(str(args.output / "mask.png"), selected.astype(np.uint8) * 255)
    overlay = rgb.copy()
    overlay[selected] = (0.5 * overlay[selected] + np.array([0, 127, 0])).astype(
        np.uint8
    )
    if args.box:
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 255, 0), 1)
    cv2.imwrite(
        str(args.output / "segmentation.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    )
    metadata = {
        "capture": str(args.capture.resolve()),
        "camera_serial": report["serial"],
        "coordinate_frame": "color optical; x right, y down, z forward; meters",
        "target": args.target,
        "segmentation": "supplied reviewed mask"
        if args.mask
        else "GrabCut with an explicitly supplied image box; not semantic detection",
        "mask_source": str(args.mask.resolve()) if args.mask else None,
        "box_xywh": args.box,
        "object_points": int(target.sum()),
        "scene_points": len(points),
        "robot_base_transform": None,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
