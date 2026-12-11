"""Own the A1 cameras on the host and serve raw pairs and HTTP previews."""

from __future__ import annotations

import json
import math
import signal
import tempfile
import threading
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.console import ArgumentParser, failure, success
from galaxea_a1_runtime.hardware.camera_bridge import (
    HOST_CAMERA_CLOCK,
    CameraBridgeReaders,
    CameraBridgeServer,
)
from galaxea_a1_runtime.hardware.camera_reader import CameraSample
from galaxea_a1_runtime.hardware.cameras import (
    RealSenseColorCamera,
    acquire_camera_ownership,
    open_configured_camera,
)
from galaxea_a1_runtime.runtime.local_ipc import process_state_root

if TYPE_CHECKING:
    from galaxea_a1_runtime.configuration.system import (
        SystemCamerasConfig,
        SystemConfig,
    )
    from galaxea_a1_runtime.hardware.cameras import RealSenseFrameSet

_ROLES = ("front", "wrist")
_CAPTURE_IDLE_S = 0.002
_RATE_WINDOW_S = 1.0


class _PairSynchronizer:
    def __init__(self, config: SystemCamerasConfig) -> None:
        self._max_age = config.max_age_s
        self._max_skew = config.max_pair_skew_s
        self._pending: dict[str, deque[CameraSample]] = {
            role: deque(maxlen=math.ceil(camera.fps * self._max_age) + 1)
            for role, camera in zip(_ROLES, (config.front, config.wrist), strict=True)
        }
        self._last_stamp = dict.fromkeys(_ROLES, 0.0)
        self._lock = threading.Lock()
        self._pair: tuple[CameraSample, CameraSample] | None = None
        self._seq = 0

    def submit(self, role: str, sample: CameraSample) -> bool:
        with self._lock:
            now = time.monotonic()
            stamp = sample.monotonic_s
            if not (
                stamp > self._last_stamp[role] and 0 <= now - stamp <= self._max_age
            ):
                return False
            self._last_stamp[role] = stamp
            self._pending[role].append(sample)
            for queue in self._pending.values():
                while queue and now - queue[0].monotonic_s > self._max_age:
                    queue.popleft()
            front, wrist = (self._pending[role] for role in _ROLES)
            while front and wrist:
                skew = front[0].monotonic_s - wrist[0].monotonic_s
                # An older head outside the window cannot match a later frame.
                if skew < -self._max_skew:
                    front.popleft()
                elif skew > self._max_skew:
                    wrist.popleft()
                else:
                    self._pair = (
                        replace(front.popleft(), seq=self._seq),
                        replace(wrist.popleft(), seq=self._seq),
                    )
                    self._seq += 1
            return True

    def latest_pair(self) -> tuple[CameraSample, CameraSample] | None:
        with self._lock:
            now = time.monotonic()
            if self._pair is not None and all(
                0 <= now - sample.monotonic_s <= self._max_age for sample in self._pair
            ):
                return self._pair
            return None


class _CameraCapture:
    def __init__(
        self,
        role: str,
        camera: RealSenseColorCamera,
        synchronizer: _PairSynchronizer,
        stop: threading.Event,
    ) -> None:
        self.name = role
        self._camera = camera
        self._synchronizer = synchronizer
        self._stop = stop
        self._lock = threading.Lock()
        self._latest: CameraSample | None = None
        self._error: Exception | None = None
        self._recent: deque[float] = deque()
        self.thread = threading.Thread(target=self._run, name=f"a1-capture-{role}")

    def latest(self) -> CameraSample | None:
        with self._lock:
            return self._latest

    def latest_seq(self) -> int:
        sample = self.latest()
        return -1 if sample is None else sample.seq

    def frame_count(self) -> int:
        return self.latest_seq() + 1

    def exception(self) -> Exception | None:
        with self._lock:
            return self._error

    def health(self, max_age_s: float) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            age = None if self._latest is None else now - self._latest.monotonic_s
            online = self._error is None and age is not None and 0 <= age <= max_age_s
            self._trim_rate_window(now)
            fps = (
                (len(self._recent) - 1) / (self._recent[-1] - self._recent[0])
                if online and len(self._recent) >= 2
                else 0.0
            )
            return {"online": online, "capture_fps": fps, "capture_age_s": age}

    def _trim_rate_window(self, now: float) -> None:
        while self._recent and now - self._recent[0] > _RATE_WINDOW_S:
            self._recent.popleft()

    def _run(self) -> None:
        seq = 0
        try:
            while not self._stop.is_set():
                frames = self._camera.read_frameset()
                if frames is None:
                    self._stop.wait(_CAPTURE_IDLE_S)
                    continue
                if self._submit(seq, frames):
                    seq += 1
        except Exception as exc:
            with self._lock:
                self._error = exc

    def _submit(self, seq: int, frames: RealSenseFrameSet) -> bool:
        monotonic_s, wall_s = frames.capture_monotonic_s, frames.capture_wall_s
        if (
            monotonic_s is None
            or wall_s is None
            or not (math.isfinite(wall_s) and wall_s > 0)
        ):
            return False
        sample = CameraSample(
            seq=seq,
            monotonic_s=monotonic_s,
            value=frames if self.name == "front" else frames.color_bgr,
            source_stamp_ns=round(wall_s * 1e9),
            source_clock=HOST_CAMERA_CLOCK,
        )
        if not self._synchronizer.submit(self.name, sample):
            return False
        with self._lock:
            self._latest = sample
            self._recent.append(monotonic_s)
            self._trim_rate_window(monotonic_s)
        return True


def _write_camera_info(camera_info: dict[str, dict[str, Any]]) -> None:
    path = process_state_root() / "a1-camera-info.json"
    record = {**camera_info["front"], "wrist": camera_info["wrist"]}
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(record, stream, allow_nan=False, indent=2)
            stream.write("\n")
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def run_service(system: SystemConfig, stop: threading.Event) -> None:
    from embodied_ops.runtime import PreviewStreamState

    from galaxea_a1_runtime.hardware.web_preview import (
        CameraWebPreview,
        color_from_bgr,
        color_from_frameset,
    )

    cameras = system.cameras
    synchronizer = _PairSynchronizer(cameras)
    depth_enabled = bool(getattr(cameras.front, "depth", False))
    captures: dict[str, _CameraCapture] = {}
    opened: dict[str, RealSenseColorCamera] = {}
    calibration: dict[str, dict[str, Any]] = {}

    class _Preview(CameraWebPreview):
        def _extra_stream_health(
            self, role: str, state: PreviewStreamState
        ) -> dict[str, Any]:
            camera = captures["front" if role == "agent" else role]
            return {
                **super()._extra_stream_health(role, state),
                **camera.health(cameras.max_age_s),
            }

    def stop_captures() -> None:
        stop.set()
        for capture in captures.values():
            if capture.thread.ident is not None:
                capture.thread.join()

    with ExitStack() as resources:
        resources.enter_context(acquire_camera_ownership())
        for role, config in zip(_ROLES, (cameras.front, cameras.wrist), strict=True):
            if stop.is_set():
                return
            # System requires two RealSense devices with distinct serials.
            camera = cast(
                RealSenseColorCamera,
                open_configured_camera(
                    config,
                    warmup_frames=cameras.warmup_frames,
                    enable_depth=role == "front" and depth_enabled,
                ),
            )
            resources.callback(camera.close)
            opened[role] = camera
            calibration[role] = {
                **camera.intrinsics_dict(),
                "frame_id": f"{role}_color_optical_frame",
                "serial": camera.serial,
            }
            captures[role] = _CameraCapture(role, camera, synchronizer, stop)
        if stop.is_set():
            return
        resources.callback(stop_captures)

        front, wrist = opened["front"], opened["wrist"]
        preview = _Preview(system.web_preview, max_source_age_s=cameras.max_age_s)
        resources.callback(preview.close)
        preview.register_reader(
            "agent", captures["front"], extract=color_from_frameset, source=front.label
        )
        preview.register_reader(
            "wrist", captures["wrist"], extract=color_from_bgr, source=wrist.label
        )
        bridge = CameraBridgeServer(
            cameras,
            front_reader=captures["front"],
            wrist_reader=captures["wrist"],
            read_pair=synchronizer.latest_pair,
            front_source=front.label,
            wrist_source=wrist.label,
            front_usb_type=front.usb_type,
            camera_info=calibration,
        )
        resources.callback(bridge.close)
        _write_camera_info(calibration)
        for capture in captures.values():
            capture.thread.start()
        preview.start()
        bridge.start()
        success(f"Camera Bridge listening at {bridge.socket_path}")
        while not stop.wait(0.2):
            if (error := bridge.exception()) is not None:
                raise RuntimeError("Camera Bridge server failed") from error


def check_collection_ready(system: SystemConfig) -> None:
    """Check two advancing, digest-matched host pairs with fresh aligned depth."""
    readers = CameraBridgeReaders(system.cameras)
    timeout_s = system.camera_diagnostics.frame_timeout_s
    deadline = time.monotonic() + timeout_s
    try:
        readers.start(timeout_s=timeout_s)
        pair = readers.wait_for_pair(deadline=deadline)
        for current in (
            pair,
            readers.wait_for_pair(deadline=deadline, after_seq=pair[0].seq),
        ):
            if any(sample.source_clock != HOST_CAMERA_CLOCK for sample in current):
                raise RuntimeError("Camera Bridge is not using host monotonic capture")
            if readers.metadata.depth_enabled and current[0].value.depth_mm is None:
                raise RuntimeError("Camera Bridge returned no configured aligned depth")
    finally:
        readers.close()


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--check-collection-ready",
        action="store_true",
        help="Check fresh advancing raw pairs through the existing Camera Bridge.",
    )
    args = parser.parse_args(argv)
    try:
        system = load_system_config(args.config)
        if args.check_collection_ready:
            check_collection_ready(system)
        else:
            stop = threading.Event()
            signal.signal(signal.SIGTERM, lambda *_: stop.set())
            signal.signal(signal.SIGINT, lambda *_: stop.set())
            run_service(system, stop)
    except (RuntimeError, OSError, ValueError) as exc:
        failure(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
