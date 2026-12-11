"""Read-only LAN MJPEG preview for already-open camera readers."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

import cv2
import numpy as np
from embodied_ops.runtime import CameraFrame, CameraPreviewHttpServer

from galaxea_a1_runtime.configuration.image import ImageRoi
from galaxea_a1_runtime.configuration.web_preview import WebPreviewConfig
from galaxea_a1_runtime.console import info
from galaxea_a1_runtime.hardware.image_geometry import draw_image_roi


@dataclass
class _StreamState:
    reader: Any
    extract: Callable[[Any], np.ndarray]
    source: str
    overlay_roi: ImageRoi | None = None
    overlay_label: str = ""
    last_source_seq: int = -1
    encoded_source_seq: int = -1
    jpeg: bytes | None = None
    encoded_seq: int = -1
    source_monotonic_s: float | None = None
    encode_times: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    last_error: str | None = None


class CameraWebPreview:
    """Serve latest frames without opening cameras or touching ROS.

    Implements ``embodied_ops.runtime.CameraReader`` and delegates HTTP/MJPEG/snapshot/healthz
    serving to ``embodied_ops.runtime.CameraPreviewHttpServer``.
    """

    def __init__(self, config: WebPreviewConfig, *, max_source_age_s: float):
        config.validate()
        if max_source_age_s <= 0:
            raise ValueError("max_source_age_s must be positive")
        self.config = config
        self.max_source_age_s = max_source_age_s
        self._streams: dict[str, _StreamState] = {}
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._stop = threading.Event()
        self._http: CameraPreviewHttpServer | None = None
        self._encoder_thread: threading.Thread | None = None

    def camera_roles(self) -> tuple[str, ...]:
        return tuple(self._streams.keys())

    def latest_jpeg(self, role: str) -> CameraFrame | None:
        resolved = "agent" if role == "front" else role
        with self._lock:
            state = self._streams.get(resolved)
            if (
                state is None
                or state.jpeg is None
                or state.source_monotonic_s is None
                or state.encoded_source_seq < 0
            ):
                return None
            return CameraFrame(
                role=role,
                jpeg_bytes=state.jpeg,
                seq=state.encoded_source_seq,
                monotonic_s=state.source_monotonic_s,
            )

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
        if self._http is not None:
            raise RuntimeError(
                "cannot register camera streams after web preview starts"
            )
        if name not in {"agent", "wrist"}:
            raise ValueError(f"unsupported preview stream {name!r}")
        self._streams[name] = _StreamState(
            reader=reader,
            extract=extract,
            source=source,
            overlay_roi=overlay_roi,
            overlay_label=overlay_label,
        )

    def start(self) -> None:
        if not self.config.enabled:
            return
        with self._lifecycle_lock:
            if self._http is not None:
                raise RuntimeError("web preview is already running")
            if self._encoder_thread is not None and self._encoder_thread.is_alive():
                raise RuntimeError(
                    "previous web preview encoder thread is still running"
                )
            if set(self._streams) != {"agent", "wrist"}:
                raise RuntimeError(
                    "web preview requires registered 'agent' and 'wrist' readers"
                )
            self._stop.clear()
            http_server = CameraPreviewHttpServer(
                self,
                host=self.config.bind,
                port=self.config.port,
                max_age_s=self.max_source_age_s,
                mjpeg_fps=self.config.fps,
                role_aliases={"front": "agent"},
                unknown_snapshot_status=int(HTTPStatus.NOT_FOUND),
                server_version="A1CameraWeb/1",
                health_provider=self.health,
                extra_get_handler=self._extra_get,
                monotonic=time.perf_counter,
            )
            encoder_thread = threading.Thread(
                target=self._encode_loop,
                name="camera-web-encoder",
                daemon=True,
            )
            try:
                encoder_thread.start()
                http_server.start()
            except BaseException:
                self._stop.set()
                try:
                    http_server.close(timeout_s=2.0)
                finally:
                    if encoder_thread.ident is not None:
                        encoder_thread.join(timeout=2.0)
                    self._http = None
                    self._encoder_thread = (
                        encoder_thread if encoder_thread.is_alive() else None
                    )
                raise
            self._http = http_server
            self._encoder_thread = encoder_thread
        info(f"Camera Web listening on http://{self.config.bind}:{self.config.port}")

    def close(self) -> None:
        with self._lifecycle_lock:
            http_server = self._http
            encoder_thread = self._encoder_thread
            if http_server is None and (
                encoder_thread is None or not encoder_thread.is_alive()
            ):
                return
            self._stop.set()
            http_err: BaseException | None = None
            try:
                if http_server is not None:
                    http_server.close(timeout_s=2.0)
            except BaseException as exc:
                http_err = exc
            finally:
                if encoder_thread is not None and encoder_thread.ident is not None:
                    encoder_thread.join(timeout=2.0)
                enc_alive = encoder_thread is not None and encoder_thread.is_alive()
                if http_err is None:
                    self._http = None
                if not enc_alive:
                    self._encoder_thread = None
            if http_err is not None:
                raise http_err
            if enc_alive and encoder_thread is not None:
                raise RuntimeError(
                    f"web preview threads did not stop: {[encoder_thread.name]}"
                )

    def health(self) -> dict[str, Any]:
        now = time.perf_counter()
        streams: dict[str, Any] = {}
        with self._lock:
            for name, state in self._streams.items():
                age = (
                    None
                    if state.source_monotonic_s is None
                    else max(0.0, now - state.source_monotonic_s)
                )
                times = list(state.encode_times)
                fps = 0.0
                if len(times) >= 2 and times[-1] > times[0]:
                    fps = (len(times) - 1) / (times[-1] - times[0])
                streams[name] = {
                    "source": state.source,
                    "ready": state.jpeg is not None,
                    "fresh": age is not None and age <= self.max_source_age_s,
                    "age_s": None if age is None else round(age, 3),
                    "preview_fps": round(fps, 2),
                    "source_seq": state.last_source_seq,
                    "error": state.last_error,
                    "overlay_roi_xywh": (
                        None
                        if state.overlay_roi is None
                        else list(state.overlay_roi.xywh)
                    ),
                }
        ok = all(
            item["ready"] and item["fresh"] and item["error"] is None
            for item in streams.values()
        )
        return {"ok": ok, "streams": streams}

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

    def _encode_loop(self) -> None:
        interval = 1.0 / self.config.fps
        jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality]
        while not self._stop.is_set():
            started = time.perf_counter()
            updates: list[tuple[str, int, float, bytes, float]] = []
            for name, state in self._streams.items():
                reader_error = _reader_exception(state.reader)
                if reader_error is not None:
                    self._set_stream_error(name, reader_error)
                    continue
                sample = state.reader.latest()
                if sample is None or sample.seq == state.last_source_seq:
                    continue
                try:
                    image = state.extract(sample.value)
                    if (
                        not isinstance(image, np.ndarray)
                        or image.ndim != 3
                        or image.shape[2] != 3
                    ):
                        raise ValueError(
                            "preview image must be a HxWx3 numpy array, got "
                            f"{type(image).__name__} shape={getattr(image, 'shape', None)}"
                        )
                    if state.overlay_roi is not None:
                        image = draw_image_roi(
                            image,
                            state.overlay_roi,
                            label=state.overlay_label,
                        )
                    ok, encoded = cv2.imencode(".jpg", image, jpeg_params)
                except Exception as exc:
                    self._set_stream_error(name, exc, source_seq=sample.seq)
                    continue
                if not ok:
                    self._set_stream_error(
                        name,
                        RuntimeError("OpenCV JPEG encoder returned failure"),
                        source_seq=sample.seq,
                    )
                    continue
                now = time.perf_counter()
                updates.append(
                    (name, sample.seq, sample.monotonic_s, encoded.tobytes(), now)
                )
            if updates:
                with self._lock:
                    for name, source_seq, source_time, jpeg, now in updates:
                        state = self._streams[name]
                        state.last_source_seq = source_seq
                        state.encoded_source_seq = source_seq
                        state.source_monotonic_s = source_time
                        state.jpeg = jpeg
                        state.encoded_seq += 1
                        state.encode_times.append(now)
                        state.last_error = None
                if self._http is not None:
                    self._http.notify_frame()
            remaining = interval - (time.perf_counter() - started)
            self._stop.wait(max(0.001, remaining))

    def _set_stream_error(
        self, name: str, error: BaseException, *, source_seq: int | None = None
    ) -> None:
        with self._lock:
            state = self._streams[name]
            if source_seq is not None:
                state.last_source_seq = source_seq
            state.last_error = f"{type(error).__name__}: {error}"
        if self._http is not None:
            self._http.notify_frame()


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
