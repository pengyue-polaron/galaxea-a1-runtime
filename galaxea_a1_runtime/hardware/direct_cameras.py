"""ROS-free direct camera service implementing ``embodied_ops.runtime.CameraReader``.

Wraps A1's existing ``hardware/cameras.py`` (RealSense + V4L2/OpenCV) with one
exclusive capture owner per camera role so skills, web previews, and direct
recording do not require the ROS 2 camera container or ROS 1-to-ROS 2 bridge.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from embodied_ops.runtime import CameraFrame

from galaxea_a1_runtime.configuration.system import SystemConfig


def _bgr_to_jpeg(frame_bgr: Any, *, quality: int = 80) -> bytes:
    import cv2

    ok, buf = cv2.imencode(
        ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise RuntimeError("OpenCV JPEG encoding failed")
    return bytes(buf)


class DirectCameraService:
    """Single-owner ROS-free background camera reader implementing ``CameraReader``."""

    def __init__(
        self,
        system: SystemConfig,
        *,
        camera_opener: Callable[[str, Any], Any] | None = None,
        jpeg_quality: int = 80,
        enable_depth: bool = False,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.system = system
        self._jpeg_quality = int(jpeg_quality)
        self._enable_depth = bool(enable_depth)
        self._camera_opener = camera_opener
        self._monotonic = monotonic
        self._lifecycle_lock = threading.Lock()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._frames: dict[str, CameraFrame] = {}
        self._errors: dict[str, str] = {}
        self._seq: dict[str, int] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._cameras: dict[str, Any] = {}
        self._roles: tuple[str, ...] = tuple(self._configured_devices().keys())

    def _configured_devices(self) -> Mapping[str, Any]:
        cams = self.system.cameras
        out: dict[str, Any] = {}
        for role in ("front", "wrist"):
            dev = getattr(cams, role, None)
            if dev is not None:
                out[role] = dev
        return out

    def camera_roles(self) -> tuple[str, ...]:
        return self._roles

    def _default_open(self, _role: str, cfg: Any) -> Any:
        from galaxea_a1_runtime.hardware.cameras import open_configured_camera

        use_depth = self._enable_depth and bool(getattr(cfg, "depth", False))
        return open_configured_camera(
            cfg,
            warmup_frames=self.system.cameras.warmup_frames,
            enable_depth=use_depth,
        )

    def start(self) -> None:
        """Open each configured camera once (atomic rollback on partial failure)."""
        with self._lifecycle_lock:
            alive_workers = [r for r, t in self._threads.items() if t.is_alive()]
            if alive_workers:
                raise RuntimeError(
                    f"DirectCameraService already has active workers: {alive_workers}"
                )
            self._threads.clear()
            self._stop_event = threading.Event()
            opener = self._camera_opener or self._default_open

            opened: dict[str, Any] = {}
            try:
                for role, cfg in self._configured_devices().items():
                    self._seq.setdefault(role, 0)
                    opened[role] = opener(role, cfg)
            except BaseException:
                for cam in opened.values():
                    close_fn = getattr(cam, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:  # noqa: BLE001
                            pass
                raise

            self._cameras = opened
            stop_ev = self._stop_event
            for role, cam in opened.items():
                t = threading.Thread(
                    target=self._capture_loop,
                    args=(role, cam, stop_ev),
                    name=f"a1-direct-cam-{role}",
                    daemon=True,
                )
                self._threads[role] = t
                t.start()

    def _capture_loop(self, role: str, cam: Any, stop_ev: threading.Event) -> None:
        while not stop_ev.is_set():
            try:
                read_bgr = getattr(cam, "read_bgr", None)
                sample = read_bgr() if callable(read_bgr) else cam.read()
                if sample is None:
                    with self._lock:
                        self._errors[role] = "camera returned empty frame"
                    time.sleep(0.05)
                    continue
                now = self._monotonic()
                if isinstance(sample, CameraFrame):
                    frame = sample
                else:
                    bgr = getattr(sample, "color_bgr", sample)
                    h, w = int(bgr.shape[0]), int(bgr.shape[1])
                    jpg = _bgr_to_jpeg(bgr, quality=self._jpeg_quality)
                    with self._lock:
                        seq = self._seq.get(role, 0) + 1
                        self._seq[role] = seq
                    frame = CameraFrame(
                        role=role,
                        jpeg_bytes=jpg,
                        seq=seq,
                        monotonic_s=now,
                        width=w,
                        height=h,
                    )
                with self._lock:
                    self._frames[role] = frame
                    self._errors.pop(role, None)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._errors[role] = str(exc)
                time.sleep(0.1)

    def inject_frame(self, frame: CameraFrame) -> None:
        """Inject a synthetic or recorded frame (for dry-run / offline tests)."""
        with self._lock:
            self._frames[frame.role] = frame
            self._errors.pop(frame.role, None)

    def latest_jpeg(
        self, role: str, *, max_age_s: float | None = None
    ) -> CameraFrame | None:
        """Return latest fresh JPEG frame for ``role``, or ``None`` if absent or stale."""
        limit = float(self.system.cameras.max_age_s if max_age_s is None else max_age_s)
        now = self._monotonic()
        with self._lock:
            frame = self._frames.get(role)
        if frame is None:
            return None
        age = now - frame.monotonic_s
        if age < 0.0 or age > limit:
            return None
        return frame

    def health(self, *, now_s: float | None = None) -> dict[str, Any]:
        now = self._monotonic() if now_s is None else float(now_s)
        max_age = float(self.system.cameras.max_age_s)
        cameras: dict[str, Any] = {}
        all_ok = bool(self._roles)
        with self._lock:
            for role in self._roles:
                frame = self._frames.get(role)
                err = self._errors.get(role)
                if frame is None:
                    all_ok = False
                    cameras[role] = {"ok": False, "reason": err or "no_frame_yet"}
                else:
                    age = now - frame.monotonic_s
                    fresh = 0.0 <= age <= max_age
                    role_ok = fresh and err is None
                    if not role_ok:
                        all_ok = False
                    cameras[role] = {
                        "ok": role_ok,
                        "seq": frame.seq,
                        "age_s": round(age, 4),
                        "width": frame.width,
                        "height": frame.height,
                        "error": err,
                    }
        return {"ok": all_ok, "transport": "direct_python", "cameras": cameras}

    def close(self, *, timeout_s: float = 2.0) -> bool:
        with self._lifecycle_lock:
            self._stop_event.set()
            still_alive: dict[str, threading.Thread] = {}
            for role, t in self._threads.items():
                t.join(timeout=timeout_s)
                if t.is_alive():
                    still_alive[role] = t
            self._threads = still_alive
            for role, cam in list(self._cameras.items()):
                if role in still_alive:
                    continue
                close_fn = getattr(cam, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:  # noqa: BLE001
                        pass
                self._cameras.pop(role, None)
            return not still_alive


def serve_direct_camera_preview(
    service: DirectCameraService,
    *,
    bind: str = "127.0.0.1",
    port: int = 8088,
) -> ThreadingHTTPServer:
    """Create a minimal ROS-free HTTP server exposing ``/health`` and ``/<role>.jpg``."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps(service.health(), allow_nan=False).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/") and self.path.endswith(".jpg"):
                role = self.path[1:-4]
                frame = service.latest_jpeg(role)
                if frame is None:
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(frame.jpeg_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(frame.jpeg_bytes)
                return
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

    httpd = ThreadingHTTPServer((bind, int(port)), _Handler)
    httpd.daemon_threads = True
    return httpd
