"""Subscribe to A1 display telemetry and serve the unified Web Workspace."""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from collections import deque
from dataclasses import asdict
from functools import partial
from http.client import HTTPException
from math import isfinite
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, time_ns

from embodied_ops.operator_panel import sanitize_workflow_status
from embodied_ops.runtime import CameraFrame

from galaxea_a1_runtime.apps.observability.ipc import (
    TelemetryIpcClient,
    TelemetrySnapshot,
    Transform,
    VectorSample,
)
from galaxea_a1_runtime.apps.teleop.leader_feedback import LeaderFeedback
from galaxea_a1_runtime.apps.teleop.twin import A1TwinManager
from galaxea_a1_runtime.configuration.system import SystemConfig, load_system_config
from galaxea_a1_runtime.hardware.direct_cameras import (
    default_a1_camera_preview_url,
    make_a1_http_camera_reader,
)
from galaxea_a1_runtime.observability import (
    DIAGNOSTIC_ERROR,
    DiagnosticFinding,
    camera_diagnostic,
    operator_panel_diagnostic,
)
from galaxea_a1_runtime.runtime.operator_session import (
    OperatorSessionClient,
    OperatorSessionUnavailable,
)

_PLOT_SAMPLES = 300
_TELEMETRY_PERIOD_S = 0.05
_CAMERA_HEALTH_MAX_BYTES = 16 * 1024
_CAMERA_ROLES = {"front": "agent", "wrist": "wrist"}
_ARM_SIGNALS = ("measured_joints", "staged_joints", "forwarded_joints")
_GRIPPER_SIGNALS = ("measured_gripper", "requested_gripper", "forwarded_gripper")
_DEFAULT_SKILL_URL = os.environ.get("A1_SKILL_SERVER_URL", "http://127.0.0.1:8780")


class _SkillProbe:
    def __init__(self, url: str) -> None:
        self._url = url.rstrip("/")
        self._lock = Lock()
        self._at = 0.0
        self._cached: dict = {"online": False, "backend": None, "url": self._url}

    def snapshot(self) -> dict:
        now = monotonic()
        with self._lock:
            if now - self._at < 1.5:
                return dict(self._cached)
        result: dict = {"online": False, "backend": None, "url": self._url}
        try:
            with urllib.request.urlopen(f"{self._url}/health", timeout=0.6) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    result = {
                        "online": bool(payload.get("ok", True)),
                        "backend": payload.get("backend"),
                        "url": self._url,
                    }
        except Exception:
            pass
        with self._lock:
            self._at = now
            self._cached = result
            return dict(result)


class TeleopTelemetry:
    def __init__(self, system: SystemConfig) -> None:
        self.system = system
        self.twin = A1TwinManager(system)
        self._skill_probe = _SkillProbe(_DEFAULT_SKILL_URL)
        self._session_client = OperatorSessionClient(
            timeout_s=system.observability.operator_session_timeout_s
        )
        self._telemetry_client = TelemetryIpcClient()
        self._camera_url = default_a1_camera_preview_url(system)
        self._camera_reader = make_a1_http_camera_reader(
            self._camera_url, timeout_s=system.observability.camera_connect_timeout_s
        )
        self._stop = Event()
        self.control_enabled = bool(system.operator_panel.control_enabled)
        self.clock_start = monotonic()
        self.lock = Lock()
        self.frames: dict[str, CameraFrame] = {}
        self.frame_times = {role: deque(maxlen=60) for role in _CAMERA_ROLES}
        self.camera_stamps: dict[str, float] = {}
        self._camera_health_at: float | None = None
        self._capture_fps: dict[str, float] = {}
        self.leader_feedback = LeaderFeedback()
        self.signals: dict[str, VectorSample] = {}
        self.events = deque(maxlen=80)
        self.transforms: list[Transform] = []
        self.samples = deque(maxlen=_PLOT_SAMPLES)
        self.sequence = 0
        self._sample_at = 0.0
        self.diagnostic_at: float | None = None
        self.diagnostics: list[dict] = []
        self.eef_pose = None
        self.workflow = sanitize_workflow_status(None)
        self.workflow_at = 0.0
        self.joint_names = tuple(system.joint_safety.names)

        observation = system.observability
        self._workers = (
            Thread(
                target=partial(self._loop, self._poll_telemetry, _TELEMETRY_PERIOD_S),
                name="a1-telemetry-poll",
                daemon=True,
            ),
            Thread(
                target=partial(
                    self._loop, self._poll_cameras, 1 / observation.image_rate_hz
                ),
                name="a1-preview-poll",
                daemon=True,
            ),
            Thread(
                target=partial(
                    self._loop,
                    self._poll_workflow,
                    1 / observation.operator_panel_poll_rate_hz,
                ),
                name="a1-workflow-poll",
                daemon=True,
            ),
        )

    def start(self) -> None:
        for worker in self._workers:
            worker.start()

    def close(self) -> None:
        self._stop.set()
        for worker in self._workers:
            if worker.ident is not None:
                worker.join()

    def _loop(self, update, period_s: float) -> None:
        while not self._stop.is_set():
            started = monotonic()
            update()
            self._stop.wait(max(0.0, period_s - (monotonic() - started)))

    def current_frame(self, camera: str, now: float) -> CameraFrame | None:
        with self.lock:
            return self._fresh_frame(camera, now)

    def _fresh_frame(self, camera: str, now: float) -> CameraFrame | None:
        frame = self.frames.get(camera)
        if (
            frame is not None
            and 0 <= now - frame.monotonic_s <= self.system.cameras.max_age_s
        ):
            return frame
        return None

    def status(self) -> dict:
        leader_positions = self.leader_feedback.sample(
            max_age_s=self.system.joint_safety.max_feedback_age_s
        )
        skill_info = self._skill_probe.snapshot()
        observation = self.system.observability
        lifetime = 2 / observation.diagnostics_rate_hz
        with self.lock:
            now = monotonic()
            measured = self._signal("measured_joints", now)
            workflow = self.workflow
            if now - self.workflow_at > 2 / observation.operator_panel_poll_rate_hz:
                workflow = sanitize_workflow_status(
                    None, error="Collection status unavailable"
                )
            telemetry_live = (
                self.diagnostic_at is not None and now - self.diagnostic_at <= lifetime
            )
            diagnostics = (
                self.diagnostics
                if telemetry_live
                else [
                    _finding_dict(
                        DiagnosticFinding(
                            "A1/Telemetry",
                            DIAGNOSTIC_ERROR,
                            "Noetic telemetry unavailable or stale",
                        )
                    )
                ]
            )
            diagnostics = [
                *diagnostics,
                _finding_dict(self._camera_diagnostic(now)),
                _finding_dict(operator_panel_diagnostic(workflow)),
            ]
            leader_live = leader_positions is not None
            follower_live = measured is not None
            transforms = {
                item["child"]: item
                for item in self.transforms
                if item["static"] or self._fresh_sample(item, now)
            }
            status_groups = [
                {
                    "label": "SO Leader",
                    "badges": [
                        {
                            "text": "Live feedback" if leader_live else "No feedback",
                            "tone": "ok" if leader_live else "neutral",
                        }
                    ],
                },
                {
                    "label": "A1 Follower",
                    "badges": [
                        {
                            "text": "Live feedback" if follower_live else "No feedback",
                            "tone": "ok" if follower_live else "neutral",
                        }
                    ],
                },
                {
                    "label": "Skill Server",
                    "badges": [
                        {
                            "text": (
                                f"Online ({skill_info.get('backend') or 'ready'})"
                                if skill_info["online"]
                                else "Offline"
                            ),
                            "tone": "ok" if skill_info["online"] else "neutral",
                        }
                    ],
                },
            ]
            return {
                "status_groups": status_groups,
                "workflow": workflow,
                "control_enabled": self.control_enabled,
                "cameras": {
                    name: self._camera_state(name, now) for name in ("front", "wrist")
                },
                "devices": {
                    "front": self._camera_online("front", now),
                    "wrist": self._camera_online("wrist", now),
                    "leader": leader_live,
                    "follower": follower_live,
                },
                "robot_live": follower_live,
                "leader_positions": leader_positions,
                "skill_server": skill_info,
                "twin": self.twin.evaluate(),
                "diagnostics": diagnostics,
                "telemetry_online": telemetry_live,
                "requested_joints": self._signal("requested_joints", now),
                "eef_pose": self.eef_pose
                if self._fresh_sample(self.eef_pose, now)
                else None,
                "logs": list(self.events),
                "transforms": [transforms[child] for child in sorted(transforms)],
            }

    def signal_samples(self, after: int) -> dict:
        with self.lock:
            return {
                "joints": self.joint_names,
                "latest": self.sequence,
                "oldest": self.samples[0][0] if self.samples else 0,
                "samples": [
                    sample
                    for sample in self.samples
                    if after < sample[0] or after > self.sequence
                ],
            }

    def _poll_cameras(self) -> None:
        started = monotonic()
        try:
            try:
                response = urllib.request.urlopen(
                    f"{self._camera_url}/healthz", timeout=self._camera_reader.timeout_s
                )
            except urllib.error.HTTPError as exc:
                if exc.code != 503:
                    exc.close()
                    raise
                # Health is aggregate, so a 503 can still report one live camera.
                response = exc
            with response:
                payload = response.read(_CAMERA_HEALTH_MAX_BYTES + 1)
            if len(payload) > _CAMERA_HEALTH_MAX_BYTES:
                raise ValueError("camera health response exceeds size limit")
            streams = json.loads(payload)["streams"]
            if not isinstance(streams, dict):
                raise ValueError("invalid camera health streams")
        except (OSError, HTTPException, ValueError, KeyError, TypeError):
            with self.lock:
                self._camera_health_at = None
                self.camera_stamps.clear()
                self._capture_fps.clear()
            return

        with self.lock:
            self._camera_health_at = started
            for role, remote in _CAMERA_ROLES.items():
                stream = streams.get(remote)
                stream = stream if isinstance(stream, dict) else {}
                age = _camera_number(stream.get("capture_age_s"))
                fps = _camera_number(stream.get("capture_fps"))
                if stream.get("online") is True and age is not None:
                    self.camera_stamps[role] = started - age
                else:
                    self.camera_stamps.pop(role, None)
                if fps is not None:
                    self._capture_fps[role] = fps
                else:
                    self._capture_fps.pop(role, None)

        for role, remote in _CAMERA_ROLES.items():
            stream = streams.get(remote)
            if not isinstance(stream, dict) or stream.get("fresh") is not True:
                continue
            frame = self._camera_reader.latest_jpeg(role)
            if frame is not None:
                self._update_camera_frame(role, frame)

    def _update_camera_frame(self, role: str, frame: CameraFrame) -> None:
        now = monotonic()
        if (
            not 0 <= now - frame.monotonic_s <= self.system.cameras.max_age_s
            or not frame.jpeg_bytes.startswith(b"\xff\xd8")
            or not frame.jpeg_bytes.endswith(b"\xff\xd9")
        ):
            return
        with self.lock:
            previous = self.frames.get(role)
            if (
                previous is not None
                and previous.seq == frame.seq
                and (now - previous.monotonic_s <= self.system.cameras.max_age_s)
            ):
                return
            self.frames[role] = frame
            self.frame_times[role].append(now)

    def _camera_online(self, camera: str, now: float) -> bool:
        stamp = self.camera_stamps.get(camera)
        return stamp is not None and 0 <= now - stamp <= self.system.cameras.max_age_s

    def _camera_state(self, camera: str, now: float) -> dict:
        entry = self.frames.get(camera)
        age_s = (
            round(max(0.0, now - entry.monotonic_s), 3) if entry is not None else None
        )
        live = self._fresh_frame(camera, now) is not None
        online = self._camera_online(camera, now)
        times = self.frame_times[camera]
        while times and times[0] < now - 2.0:
            times.popleft()
        preview_fps = None
        if live and len(times) >= 2:
            span = times[-1] - times[0]
            if span > 0.05:
                preview_fps = round((len(times) - 1) / span, 2)
        return {
            "live": live,
            "online": online,
            "preview_fps": preview_fps,
            "age_s": age_s,
            "capture_fps": self._capture_fps.get(camera) if online else None,
            "capture_age_s": (
                round(now - self.camera_stamps[camera], 3)
                if camera in self.camera_stamps
                else None
            ),
        }

    def _camera_diagnostic(self, now: float) -> DiagnosticFinding:
        front, wrist = (self.frames.get(role) for role in _CAMERA_ROLES)
        front_at = front.monotonic_s if front is not None else None
        wrist_at = wrist.monotonic_s if wrist is not None else None
        cameras = self.system.cameras
        return camera_diagnostic(
            connected=self._camera_health_at is not None
            and now - self._camera_health_at
            <= (
                self.system.observability.camera_connect_timeout_s
                + 1 / self.system.observability.image_rate_hz
            ),
            front_age_s=None if front_at is None else max(0.0, now - front_at),
            wrist_age_s=None if wrist_at is None else max(0.0, now - wrist_at),
            pair_skew_s=None
            if front_at is None or wrist_at is None
            else abs(front_at - wrist_at),
            max_age_s=cameras.max_age_s,
            max_pair_skew_s=cameras.max_pair_skew_s,
            error="Camera preview unavailable",
        )

    def _poll_telemetry(self) -> None:
        self._update_telemetry(self._telemetry_client.poll())

    def _update_telemetry(self, snapshot: TelemetrySnapshot | None) -> None:
        now = monotonic()
        if snapshot is not None and tuple(snapshot["joint_names"]) != self.joint_names:
            snapshot = None
        with self.lock:
            if (self.diagnostic_at is None) != (snapshot is None):
                self.events.append(
                    {
                        "name": "a1-telemetry",
                        "level": 20 if snapshot is not None else 30,
                        "message": "Noetic telemetry connected"
                        if snapshot is not None
                        else "Noetic telemetry offline",
                        "seconds": time_ns() / 1e9,
                    }
                )
            if snapshot is None:
                self.signals = {}
                self.eef_pose = None
                self.transforms = [item for item in self.transforms if item["static"]]
                self.diagnostic_at = None
            else:
                self.signals = snapshot["signals"]
                self.eef_pose = snapshot["eef_pose"]
                self.transforms = snapshot["transforms"]
                self.diagnostic_at = snapshot["captured_at_s"]
                self.diagnostics = snapshot["diagnostics"]

            arms = tuple(self._signal(key, now) for key in _ARM_SIGNALS)
            self.twin.update_live_joints(arms[0])
            if (
                now - self._sample_at
                >= 1 / self.system.observability.diagnostics_rate_hz
            ):
                self._sample_at = now
                grippers = tuple(self._signal(key, now) for key in _GRIPPER_SIGNALS)
                self.sequence += 1
                self.samples.append(
                    (self.sequence, now - self.clock_start, arms, grippers)
                )

    def _fresh_sample(self, sample, now: float) -> bool:
        return sample is not None and (
            0
            <= now - sample["received_at_s"]
            <= self.system.joint_safety.max_feedback_age_s
        )

    def _signal(self, key: str, now: float):
        sample = self.signals.get(key)
        return sample["values"] if self._fresh_sample(sample, now) else None

    def _poll_workflow(self) -> None:
        try:
            snapshot = self._session_client.status()
            workflow = sanitize_workflow_status(snapshot)
        except (OperatorSessionUnavailable, RuntimeError, ValueError):
            workflow = sanitize_workflow_status(
                None, error="Collection session unavailable"
            )
        with self.lock:
            self.workflow = workflow
            self.workflow_at = monotonic()


def _camera_number(value) -> float | None:
    if type(value) in (int, float) and isfinite(value) and value >= 0:
        return float(value)
    return None


def _finding_dict(finding: DiagnosticFinding) -> dict:
    return {**asdict(finding), "values": dict(finding.values)}


def main() -> int:
    from galaxea_a1_runtime.apps.teleop.viser_workspace import serve_workspace

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    system = load_system_config(parser.parse_args().config)
    if not system.observability.enabled:
        parser.error("System observability is disabled")

    telemetry = TeleopTelemetry(system)
    try:
        telemetry.start()
        serve_workspace(system, telemetry)
    finally:
        telemetry.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
