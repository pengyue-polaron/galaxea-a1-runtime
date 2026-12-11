"""Read-only views of raw capture, dataset export, and Kitchen camera inputs."""

from __future__ import annotations

import base64
from contextlib import closing
import io
from time import perf_counter, time_ns

import numpy as np
from PIL import Image
from embodied_ops.artifacts import atomic_output_file

from galaxea_a1_runtime.apps.pi05.kitchen_model import kitchen_rgb
from galaxea_a1_runtime.configuration.cameras import required_front_roi
from galaxea_a1_runtime.configuration.system import SystemConfig
from galaxea_a1_runtime.hardware.camera_bridge import CameraBridgeReaders
from galaxea_a1_runtime.hardware.image_geometry import crop_image, draw_image_roi
from galaxea_a1_runtime.runtime.local_ipc import process_state_root


def _last_input_path():
    return process_state_root() / "kitchen-last-model-input.npz"


def record_model_input(front: np.ndarray, wrist: np.ndarray, task: str) -> None:
    """Publish the last successfully evaluated RGB pair in private runtime state."""
    with atomic_output_file(_last_input_path()) as temporary:
        with temporary.open("wb") as stream:
            np.savez(
                stream,
                front=front,
                wrist=wrist,
                task=np.array(task),
                timestamp_ns=np.int64(time_ns()),
            )


def _encode(rgb: np.ndarray, *, lossless: bool, quality: int) -> dict:
    encoding = "PNG" if lossless else "JPEG"
    output = io.BytesIO()
    Image.fromarray(rgb).save(
        output, format=encoding, **({} if lossless else {"quality": quality})
    )
    data = base64.b64encode(output.getvalue()).decode("ascii")
    height, width = rgb.shape[:2]
    return {
        "src": f"data:image/{encoding.lower()};base64,{data}",
        "width": width,
        "height": height,
    }


def camera_preview(system: SystemConfig, view: str) -> dict:
    """Read a fresh raw pair, or display the exact last RGB pair seen by the actor."""
    quality = system.web_preview.jpeg_quality
    roi = required_front_roi(system.cameras)
    geometry = {"x": roi.x, "y": roi.y, "width": roi.width, "height": roi.height}
    if view == "model":
        try:
            with np.load(_last_input_path(), allow_pickle=False) as saved:
                return {
                    "view": view,
                    "source": "last_input",
                    "timestamp_ms": int(saved["timestamp_ns"]) // 1_000_000,
                    "task": str(saved["task"].item()),
                    "roi": geometry,
                    **{
                        name: _encode(saved[name], lossless=True, quality=quality)
                        for name in ("front", "wrist")
                    },
                }
        except FileNotFoundError:
            pass

    with closing(CameraBridgeReaders(system.cameras)) as cameras:
        cameras.start(timeout_s=1.0)
        pair = cameras.latest_pair()
    if pair is None or any(
        perf_counter() - frame.monotonic_s > system.cameras.max_age_s for frame in pair
    ):
        raise RuntimeError("No fresh synchronized camera pair")

    front, wrist = pair
    front_bgr = front.value.color_bgr
    if view == "raw":
        front_bgr = draw_image_roi(
            front_bgr, roi, label="LEROBOT / MODEL CROP", color_bgr=(0, 255, 255)
        )
    else:
        front_bgr = crop_image(front_bgr, roi, label="Kitchen preview")
    front_rgb = front_bgr[..., ::-1]
    wrist_rgb = wrist.value[..., ::-1]
    if view == "model":
        front_rgb, wrist_rgb = kitchen_rgb(front_rgb), kitchen_rgb(wrist_rgb)
    return {
        "view": view,
        "source": "live",
        "roi": geometry,
        "front": _encode(front_rgb, lossless=view == "model", quality=quality),
        "wrist": _encode(wrist_rgb, lossless=view == "model", quality=quality),
    }
