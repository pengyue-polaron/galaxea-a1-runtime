"""Read-only LAN MJPEG preview for already-open camera readers."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

import cv2
import numpy as np
from embodied_ops.runtime import (
    CameraFrame,
    PreviewErrorUpdate,
    PreviewFrameUpdate,
    PreviewStreamState,
    PreviewUpdate,
    ThreadedCameraPreviewServer,
)

from galaxea_a1_runtime.configuration.image import ImageRoi
from galaxea_a1_runtime.configuration.web_preview import WebPreviewConfig
from galaxea_a1_runtime.console import info
from galaxea_a1_runtime.hardware.image_geometry import draw_image_roi


@dataclass(frozen=True)
class _StreamConfig:
    reader: Any
    extract: Callable[[Any], np.ndarray]
    source: str
    overlay_roi: ImageRoi | None = None
    overlay_label: str = ""


class CameraWebPreview:
    """Serve latest frames without opening cameras or talking to hardware.

    Delegates thread lifecycle, stream freshness tracking, and HTTP/MJPEG/snapshot/healthz
    serving to ``embodied_ops.runtime.ThreadedCameraPreviewServer``.
    """

    def __init__(self, config: WebPreviewConfig, *, max_source_age_s: float):
        config.validate()
        if max_source_age_s <= 0:
            raise ValueError("max_source_age_s must be positive")
        self.config = config
        self.max_source_age_s = max_source_age_s
        self._configs: dict[str, _StreamConfig] = {}
        self._server = ThreadedCameraPreviewServer(
            host=self.config.bind,
            port=self.config.port,
            fps=self.config.fps,
            max_age_s=self.max_source_age_s,
            poll_streams=self._poll_streams,
            role_aliases={"front": "agent"},
            unknown_snapshot_status=int(HTTPStatus.NOT_FOUND),
            server_version="A1CameraWeb/1",
            thread_name="camera-web-encoder",
            extra_get_handler=self._extra_get,
            extra_stream_health=self._extra_stream_health,
            monotonic=time.perf_counter,
        )

    def camera_roles(self) -> tuple[str, ...]:
        return self._server.camera_roles()

    def latest_jpeg(self, role: str) -> CameraFrame | None:
        return self._server.latest_jpeg(role)

    def register_reader(
        self,
        name: str,
        reader: Any,
        *,
        extract: Callable[[Any], np.ndarray],
        source: str,
        overlay_roi: ImageRoi | None = None,
        overlay_label: str = "",
    ) -> None:
        if name not in {"agent", "wrist"}:
            raise ValueError(f"unsupported preview stream {name!r}")
        self._server.register_role(name)
        self._configs[name] = _StreamConfig(
            reader=reader,
            extract=extract,
            source=source,
            overlay_roi=overlay_roi,
            overlay_label=overlay_label,
        )

    def start(self) -> None:
        if not self.config.enabled:
            return
        if set(self._configs) != {"agent", "wrist"}:
            raise RuntimeError(
                "web preview requires registered 'agent' and 'wrist' readers"
            )
        self._server.start()
        info(f"Camera Web listening on http://{self.config.bind}:{self.config.port}")

    def close(self) -> None:
        self._server.close()

    def health(self) -> dict[str, Any]:
        return self._server.health()

    def _extra_stream_health(
        self, role: str, state: PreviewStreamState
    ) -> dict[str, Any]:
        cfg = self._configs.get(role)
        if cfg is None:
            return {}
        return {
            "source": cfg.source,
            "source_seq": state.last_source_seq,
            "overlay_roi_xywh": (
                None if cfg.overlay_roi is None else list(cfg.overlay_roi.xywh)
            ),
        }

    def _extra_get(
        self, path: str, _query: dict[str, list[str]]
    ) -> tuple[int, str, bytes, dict[str, str]] | None:
        if path == "/":
            return (
                int(HTTPStatus.OK),
                "text/html; charset=utf-8",
                _DASHBOARD_HTML.encode(),
                {
                    "X-Content-Type-Options": "nosniff",
                    "X-Frame-Options": "DENY",
                    "Content-Security-Policy": (
                        "default-src 'self'; img-src 'self'; "
                        "script-src 'unsafe-inline'; style-src 'unsafe-inline'"
                    ),
                },
            )
        return None

    def _poll_streams(self, last_seqs: dict[str, int]) -> list[PreviewUpdate]:
        jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality]
        updates: list[PreviewUpdate] = []
        for name, cfg in self._configs.items():
            reader_error = _reader_exception(cfg.reader)
            if reader_error is not None:
                updates.append(
                    PreviewErrorUpdate(
                        role=name,
                        error=f"{type(reader_error).__name__}: {reader_error}",
                    )
                )
                continue
            sample = cfg.reader.latest()
            if sample is None or sample.seq == last_seqs.get(name, -1):
                continue
            try:
                image = cfg.extract(sample.value)
                if (
                    not isinstance(image, np.ndarray)
                    or image.ndim != 3
                    or image.shape[2] != 3
                ):
                    raise ValueError(
                        "preview image must be a HxWx3 numpy array, got "
                        f"{type(image).__name__} shape={getattr(image, 'shape', None)}"
                    )
                if cfg.overlay_roi is not None:
                    image = draw_image_roi(
                        image,
                        cfg.overlay_roi,
                        label=cfg.overlay_label,
                    )
                ok, encoded = cv2.imencode(".jpg", image, jpeg_params)
            except Exception as exc:
                updates.append(
                    PreviewErrorUpdate(
                        role=name,
                        error=f"{type(exc).__name__}: {exc}",
                        source_seq=sample.seq,
                    )
                )
                continue
            if not ok:
                updates.append(
                    PreviewErrorUpdate(
                        role=name,
                        error="RuntimeError: OpenCV JPEG encoder returned failure",
                        source_seq=sample.seq,
                    )
                )
                continue
            updates.append(
                PreviewFrameUpdate(
                    role=name,
                    source_seq=sample.seq,
                    source_monotonic_s=sample.monotonic_s,
                    jpeg=encoded.tobytes(),
                )
            )
        return updates


def color_from_frameset(value: Any) -> np.ndarray:
    return value.color_bgr


def color_from_bgr(value: Any) -> np.ndarray:
    return value


def _reader_exception(reader: Any) -> BaseException | None:
    getter = getattr(reader, "exception", None)
    return getter() if callable(getter) else None


_DASHBOARD_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>A1 Cameras</title><style>
html,body{margin:0;min-height:100%;background:#000}main{min-height:100vh;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:2px}
img{display:block;width:100%;height:100vh;object-fit:contain;background:#000}@media(max-width:800px){main{grid-template-columns:1fr}img{height:50vh}}
</style></head><body><main><img data-stream="agent" alt=""><img data-stream="wrist" alt=""></main><script>
const images=[...document.querySelectorAll('img[data-stream]')];let retryTimer=null;
function connect(){retryTimer=null;for(const image of images){image.src=`/${image.dataset.stream}.mjpg?t=${Date.now()}`;}}
function retry(){if(retryTimer===null)retryTimer=setTimeout(connect,1000);}
for(const image of images)image.addEventListener('error',retry);
async function probe(){try{const response=await fetch('/healthz',{cache:'no-store'});if(!response.ok)throw new Error();}catch(error){retry();}}
connect();setInterval(probe,2000);</script></body></html>"""
