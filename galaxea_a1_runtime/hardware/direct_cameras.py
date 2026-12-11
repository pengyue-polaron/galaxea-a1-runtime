"""ROS-free direct camera service and read-only HTTP camera reader for Galaxea A1.

Provides two ``embodied_ops.runtime.CameraReader`` implementations:

- :func:`make_a1_http_camera_reader`: connects read-only to the live
  ``CameraWebPreview`` HTTP server (mapping ``front`` -> ``agent``) without
  opening hardware camera devices.
- :class:`DirectCameraService`: opt-in single-owner ROS-free capture service
  wrapping ``hardware/cameras.py`` (RealSense + V4L2/OpenCV). Shares the
  host daemon's ownership lock.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping
from typing import Any, BinaryIO

from embodied_ops.runtime import (
    CameraFrame,
    CameraPreviewHttpServer,
    HttpCameraReader,
)

from galaxea_a1_runtime.configuration.system import SystemConfig

DEFAULT_A1_CAMERA_PREVIEW_URL = "http://127.0.0.1:8088"


def default_a1_camera_preview_url(system: SystemConfig) -> str:
    """Derive the local camera preview HTTP URL from ``system.web_preview``."""
    preview = getattr(system, "web_preview", None)
    if preview is None:
        return DEFAULT_A1_CAMERA_PREVIEW_URL
    bind = str(getattr(preview, "bind", "127.0.0.1") or "127.0.0.1")
    host = "127.0.0.1" if bind in ("0.0.0.0", "::", "") else bind
    port = int(getattr(preview, "port", 8088))
    return f"http://{host}:{port}"


def make_a1_http_camera_reader(
    preview_url: str = DEFAULT_A1_CAMERA_PREVIEW_URL,
    *,
    timeout_s: float = 1.0,
) -> HttpCameraReader:
    """Create a strict read-only ``CameraReader`` targeting A1's live preview server."""
    return HttpCameraReader(
        preview_url,
        roles=("front", "agent", "wrist"),
        role_aliases={"front": "agent"},
        timeout_s=timeout_s,
    )


def _bgr_to_jpeg(frame_bgr: Any, *, quality: int = 80) -> bytes:
    import cv2

    ok, buf = cv2.imencode(
        ".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise RuntimeError("OpenCV JPEG encoding failed")
    return bytes(buf)


class DirectCameraService:
    """Opt-in single-owner ROS-free background camera reader implementing ``CameraReader``."""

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
        self._ownership: BinaryIO | None = None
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

    def _close_cameras_locked(
        self,
        cameras: dict[str, Any],
        *,
        skip_roles: set[str] | frozenset[str] = frozenset(),
    ) -> list[str]:
        """Close non-skipped camera handles; retain any handle whose ``close()`` raises."""
        failed: list[str] = []
        for role, cam in list(cameras.items()):
            if role in skip_roles:
                continue
            close_fn = getattr(cam, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:  # noqa: BLE001
                    failed.append(role)
                    continue
            cameras.pop(role, None)
        return failed

    def start(self) -> None:
        """Open each configured camera once (atomic rollback on partial failure)."""
        from galaxea_a1_runtime.hardware.cameras import acquire_camera_ownership

        with self._lifecycle_lock:
            alive_workers = [r for r, t in self._threads.items() if t.is_alive()]
            if alive_workers:
                raise RuntimeError(
                    f"DirectCameraService already has active workers: {alive_workers}"
                )
            self._threads.clear()
            if self._cameras:
                # Finish releasing any retained devices from a prior timed-out close/rollback.
                failed_release = self._close_cameras_locked(self._cameras)
                if failed_release:
                    raise RuntimeError(
                        f"DirectCameraService failed to release retained cameras: {failed_release}"
                    )
            self._stop_event = threading.Event()
            opener = self._camera_opener or self._default_open
            if self._ownership is None:
                self._ownership = acquire_camera_ownership()

            opened: dict[str, Any] = {}
            try:
                for role, cfg in self._configured_devices().items():
                    self._seq.setdefault(role, 0)
                    opened[role] = opener(role, cfg)
            except BaseException:
                self._close_cameras_locked(opened)
                self._cameras = opened
                self._release_unused_ownership()
                raise

            self._cameras = opened
            stop_ev = self._stop_event
            started_threads: dict[str, threading.Thread] = {}
            try:
                for role, cam in opened.items():
                    t = threading.Thread(
                        target=self._capture_loop,
                        args=(role, cam, stop_ev),
                        name=f"a1-direct-cam-{role}",
                        daemon=True,
                    )
                    t.start()
                    started_threads[role] = t
            except BaseException:
                stop_ev.set()
                still_alive: dict[str, threading.Thread] = {}
                for role, t in started_threads.items():
                    t.join(timeout=2.0)
                    if t.is_alive():
                        still_alive[role] = t
                self._close_cameras_locked(opened, skip_roles=set(still_alive))
                self._threads = still_alive
                self._cameras = opened
                self._release_unused_ownership()
                raise
            self._threads = started_threads

    def _release_unused_ownership(self) -> None:
        if self._ownership is not None and not self._cameras and not self._threads:
            self._ownership.close()
            self._ownership = None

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
        resolved = "front" if role == "agent" and "front" in self._roles else role
        limit = float(self.system.cameras.max_age_s if max_age_s is None else max_age_s)
        now = self._monotonic()
        with self._lock:
            frame = self._frames.get(resolved)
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
                if t.ident is not None:
                    t.join(timeout=timeout_s)
                if t.is_alive():
                    still_alive[role] = t
            self._threads = still_alive
            failed_close = self._close_cameras_locked(
                self._cameras, skip_roles=set(still_alive)
            )
            self._release_unused_ownership()
            return not still_alive and not failed_close


def create_direct_camera_preview_server(
    service: DirectCameraService,
    *,
    bind: str = "127.0.0.1",
    port: int = 8088,
) -> CameraPreviewHttpServer:
    """Expose ``DirectCameraService`` over the unified ``CameraPreviewHttpServer``."""
    return CameraPreviewHttpServer(
        service,
        host=bind,
        port=int(port),
        max_age_s=float(service.system.cameras.max_age_s),
        role_aliases={"agent": "front"},
        server_version="A1DirectCameraPreview/1",
        health_provider=service.health,
    )
