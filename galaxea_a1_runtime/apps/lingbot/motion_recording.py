"""Read-only rollout telemetry journal; never creates a command publisher."""

from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from collections import Counter
from pathlib import Path


from galaxea_a1_runtime.runtime.telemetry_ipc import TelemetrySnapshot

_SCHEMA_VERSION = 2
_SIGNAL_EVENTS = {
    "measured_joints": "measured_joints",
    "requested_joints": "joint_target",
    "staged_joints": "staged_command",
    "forwarded_joints": "forwarded_command",
    "measured_gripper": "measured_gripper",
    "requested_gripper": "gripper_target",
    "forwarded_gripper": "forwarded_gripper",
}


class MotionRecording:
    """Write policy events and sampled driver telemetry in arrival order."""

    def __init__(self, directory: Path, *, run_id: str, joint_names: tuple[str, ...]):
        directory.mkdir()
        self.directory = directory
        self.run_id = run_id
        self.joint_names = joint_names
        self._queue: queue.Queue[dict] = queue.Queue(maxsize=8192)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._closed = False
        self._error: BaseException | None = None
        self._sequence = 0
        self._counts: Counter[str] = Counter()
        self._received: Counter[str] = Counter()
        self._sample_stamps: dict[str, float] = {}
        self._stream = (directory / "events.jsonl").open("x", buffering=1)
        self._thread = threading.Thread(target=self._write, name="motion-recording")
        self._thread.start()
        self.record("recording_started", {"run_id": run_id, "joint_names": joint_names})

    def snapshot(self, source: Path, filename: str) -> None:
        data = source.read_bytes()
        (self.directory / filename).write_bytes(data)
        self.record(
            "source_snapshot",
            {
                "source": str(source),
                "file": filename,
                "sha256": hashlib.sha256(data).hexdigest(),
            },
        )

    def record(self, kind: str, data: dict) -> None:
        with self._lock:
            self.check()
            if self._closed:
                raise RuntimeError("Motion recording is already closed")
            event = {
                "schema_version": _SCHEMA_VERSION,
                "sequence": self._sequence,
                "monotonic_ns": time.monotonic_ns(),
                "wall_time_ns": time.time_ns(),
                "kind": kind,
                "data": data,
            }
            try:
                self._queue.put_nowait(event)
            except queue.Full as exc:
                self._error = RuntimeError(
                    "Motion recording queue overflow; recording incomplete"
                )
                raise self._error from exc
            self._sequence += 1
            self._received[kind] += 1

    def capture_snapshot(self, snapshot: TelemetrySnapshot) -> None:
        signals = snapshot["signals"]
        samples = {kind: signals.get(name) for name, kind in _SIGNAL_EVENTS.items()}
        samples["measured_eef"] = snapshot["eef_pose"]
        samples["relay_status"] = snapshot["relay_status"]
        for kind, sample in samples.items():
            if sample is None:
                continue
            stamp = sample["received_at_s"]
            if self._sample_stamps.get(kind) == stamp:
                continue
            data = dict(sample)
            if kind in {
                "measured_joints",
                "joint_target",
                "staged_command",
                "forwarded_command",
            }:
                data["joint_names"] = snapshot["joint_names"]
            self.record(kind, data)
            self._sample_stamps[kind] = stamp

    def check(self) -> None:
        if self._error is not None:
            raise RuntimeError("Motion recording failed") from self._error

    def require_streams(self, kinds: tuple[str, ...]) -> None:
        self.check()
        with self._lock:
            missing = [kind for kind in kinds if not self._received[kind]]
        if missing:
            raise RuntimeError(
                f"Motion recording has not received required streams: {missing}"
            )

    def _write(self) -> None:
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    event = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                self._stream.write(
                    json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n"
                )
                self._counts[event["kind"]] += 1
            self._stream.flush()
            os.fsync(self._stream.fileno())
        except Exception as exc:
            self._error = exc
        finally:
            self._stream.close()

    def close(self) -> None:
        if self._closed:
            return
        with self._lock:
            self._closed = True
        self._stop.set()
        self._thread.join()
        metadata = {
            "schema_version": _SCHEMA_VERSION,
            "run_id": self.run_id,
            "joint_names": self.joint_names,
            "complete": self._error is None
            and sum(self._counts.values()) == self._sequence,
            "error": None if self._error is None else str(self._error),
            "received_events": self._sequence,
            "written_counts": dict(self._counts),
            "completion_meaning": "All queued events were written",
            "scope": "bridge startup after batch reset through rollout shutdown",
            "clock": "monotonic_ns / 1e9 and telemetry received_at_s share the camera timeline clock",
            "telemetry": "Sampled A1 runtime snapshots, recording each observed timestamp once per signal",
        }
        (self.directory / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        self.check()
