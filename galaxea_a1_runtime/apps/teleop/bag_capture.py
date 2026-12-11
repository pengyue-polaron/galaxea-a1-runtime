"""Host-native capture from the read-only camera and telemetry sockets."""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
import zlib
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from math import isfinite, hypot
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

from embodied_ops.artifacts import atomic_write_json

from galaxea_a1_runtime.apps.observability.ipc import TelemetryIpcClient
from galaxea_a1_runtime.apps.teleop.bag_contract import (
    CAPTURE_CLOCK,
    CAPTURE_CONTRACT,
    MANIFEST_NAME,
    STATE_ROLES,
    TELEMETRY_SIGNALS,
    capture_lock,
    config_fingerprint,
    part_stem,
    source_topics,
    sync_path,
)
from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.gripper import normalize_stroke
from galaxea_a1_runtime.hardware.camera_bridge import (
    CameraBridgeReaders,
    CameraSample,
    camera_contract_digest,
)

PART_DURATION_S = 30
PREFLIGHT_TIMEOUT_S = 6.0
TELEMETRY_POLL_S = 1 / 100
JPEG_QUALITY = 90
QUEUE_BATCHES = 256
NS_PER_SECOND = 1_000_000_000


def _camera_pair(readers, system, *, deadline, after_seq=-1):
    pair = readers.wait_for_pair(deadline=deadline, after_seq=after_seq)
    if readers.metadata.contract_digest != camera_contract_digest(system.cameras):
        raise ValueError("camera bridge configuration differs from the collection")
    depth = pair[0].value.depth_mm
    if system.cameras.front.depth and (
        depth is None
        or depth.dtype.name != "uint16"
        or depth.shape != pair[0].value.color_bgr.shape[:2]
    ):
        raise ValueError("camera bridge did not provide aligned uint16 front depth")
    return pair


def _fresh_sample(sample, *, now, max_age, size):
    if not isinstance(sample, dict):
        return False
    received = sample.get("received_at_s")
    stamp = sample.get("source_stamp_ns")
    values = sample.get("values")
    return (
        type(received) in (int, float)
        and 0 <= now - received <= max_age
        and type(stamp) is int
        and stamp >= 0
        and isinstance(values, (tuple, list))
        and len(values) == size
        and all(type(v) in (int, float) and isfinite(v) for v in values)
    )


def _telemetry_records(client, system):
    joint_names = tuple(system.joint_safety.names)
    age = system.joint_safety.max_feedback_age_s
    snapshot = client.poll(max_age_s=min(age, system.eef.max_feedback_age_s))
    if snapshot is None or tuple(snapshot["joint_names"]) != joint_names:
        return {}
    now = time.monotonic()
    records = {}
    for role, key in TELEMETRY_SIGNALS.items():
        names = ("gripper_stroke_mm",) if key.endswith("_gripper") else joint_names
        sample = snapshot["signals"].get(key)
        if _fresh_sample(sample, now=now, max_age=age, size=len(names)):
            if key.endswith("_gripper") and not (
                system.gripper.stroke_min_mm
                <= sample["values"][0]
                <= system.gripper.stroke_max_mm
            ):
                continue
            records[role] = {**_telemetry_row(role, sample), "names": names}

    pose = snapshot["eef_pose"]
    if isinstance(pose, dict):
        position, quat = pose.get("position"), pose.get("quaternion")
        if (
            isinstance(position, (list, tuple))
            and len(position) == 3
            and isinstance(quat, (list, tuple))
            and len(quat) == 4
        ):
            sample = {**pose, "values": (*position, *quat)}
            if (
                _fresh_sample(
                    sample, now=now, max_age=system.eef.max_feedback_age_s, size=7
                )
                and hypot(*quat) >= system.eef.min_quat_norm
            ):
                records["eef"] = {
                    **_telemetry_row("eef", sample),
                    "frame_id": pose.get("frame_id", ""),
                }
    return records


def _telemetry_row(role, sample):
    return {
        "role": role,
        "receive_ns": round(sample["received_at_s"] * NS_PER_SECOND),
        "source_ns": 0,
        "source_stamp_ns": sample["source_stamp_ns"],
        "values": sample["values"],
    }


def _require_telemetry(client, system, *, deadline):
    first = {}
    advanced = set()
    required = {*TELEMETRY_SIGNALS, "eef"}
    while time.monotonic() < deadline:
        for role, item in _telemetry_records(client, system).items():
            received = item["receive_ns"]
            if received > first.setdefault(role, received):
                advanced.add(role)
        if required <= advanced:
            return
        time.sleep(TELEMETRY_POLL_S)
    missing = ", ".join(sorted(required - advanced))
    raise RuntimeError(
        f"telemetry socket did not deliver fresh advancing samples: {missing}"
    )


def require_source_topics_delivered(
    system, *, readers=None, timeout_s=PREFLIGHT_TIMEOUT_S
):
    """Check advancing camera and robot samples from the live host services."""
    require_camera_topics_delivered(system, readers=readers, timeout_s=timeout_s)
    _require_telemetry(
        TelemetryIpcClient(), system, deadline=time.monotonic() + timeout_s
    )


def require_camera_topics_delivered(
    system, *, readers=None, timeout_s=PREFLIGHT_TIMEOUT_S
):
    """Check camera IPC without starting robot processes."""
    with ExitStack() as resources:
        if readers is None:
            readers = CameraBridgeReaders(system.cameras)
            readers.start(timeout_s=timeout_s)
            resources.callback(readers.close)
        deadline = time.monotonic() + timeout_s
        front, _ = _camera_pair(readers, system, deadline=deadline)
        _camera_pair(readers, system, deadline=deadline, after_seq=front.seq)


def movement_sample(client, system) -> tuple[float, ...] | None:
    records = _telemetry_records(client, system)
    if "joints" not in records or "gripper" not in records:
        return None
    return (
        *records["joints"]["values"],
        normalize_stroke(
            records["gripper"]["values"][0],
            stroke_min_mm=system.gripper.stroke_min_mm,
            stroke_max_mm=system.gripper.stroke_max_mm,
        ),
    )


def _camera_rows(pair: tuple[CameraSample, CameraSample], received_ns: int):
    import cv2

    front, wrist = pair
    for role, sample, image in (
        ("front", front, front.value.color_bgr),
        ("wrist", wrist, wrist.value),
    ):
        ok, encoded = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
        )
        if not ok:
            raise RuntimeError(f"JPEG encoding failed for {role}")
        yield (
            {
                "role": role,
                "source_ns": round(sample.monotonic_s * NS_PER_SECOND),
                "source_stamp_ns": sample.source_stamp_ns,
                "source_clock": sample.source_clock,
                "pair_seq": sample.seq,
                "receive_ns": received_ns,
                "encoding": "jpeg",
                "height": image.shape[0],
                "width": image.shape[1],
            },
            encoded.tobytes(),
        )
    if (depth := front.value.depth_mm) is not None:
        height, width = depth.shape
        yield (
            {
                "role": "depth",
                "source_ns": round(front.monotonic_s * NS_PER_SECOND),
                "source_stamp_ns": front.source_stamp_ns,
                "source_clock": front.source_clock,
                "pair_seq": front.seq,
                "receive_ns": received_ns,
                "encoding": "16UC1",
                "height": height,
                "width": width,
                "step": width * 2,
                "bigendian": 0,
            },
            zlib.compress(depth.astype("<u2", copy=False).tobytes(), level=1),
        )


class RawBagRecorder:
    """Collect independently of the operator loop and publish closed part pairs."""

    def __init__(self, config, *, experiment: str, task: str, readers=None):
        self.config = config
        self.run_id = uuid.uuid4().hex
        self.root = (
            config.collection.dataset_root.parent
            / "recordings"
            / experiment
            / self.run_id
        )
        self.readers = readers
        self.telemetry = TelemetryIpcClient()
        self.manifest = {
            "capture_contract": CAPTURE_CONTRACT,
            "bag_id": self.run_id,
            "experiment": experiment,
            "task": task,
            "config_sha256": config_fingerprint(config),
            "config_snapshots": {
                "teleop": config.path.read_text(),
                "system": config.system.path.read_text(),
            },
            "topics": source_topics(config.system),
            "clock": CAPTURE_CLOCK,
            "automatic_export": True,
            "status": "preparing",
            "disposition": "interrupted",
        }
        self._queue = Queue(maxsize=QUEUE_BATCHES)
        self._stop_capture = Event()
        self._finish = Event()
        self._ready = Event()
        self._manifest_lock = Lock()
        self._stop_request = None
        self._worker = None
        self._error = None
        self._indices = defaultdict(int)
        self._latest = {}
        self._parts = []
        self._resources = ExitStack()

    def _write_manifest(self):
        path = self.root / MANIFEST_NAME
        atomic_write_json(path, self.manifest)
        sync_path(path)
        sync_path(self.root)

    def start(self):
        self.root.mkdir(parents=True, exist_ok=False)
        self._resources.enter_context(capture_lock(self.root))
        self._write_manifest()
        sync_path(self.root.parent)
        sync_path(self.root.parent.parent)
        timeout = self.config.collection.ready_timeout_s
        if self.readers is None:
            self.readers = CameraBridgeReaders(self.config.system.cameras)
            self.readers.start(timeout_s=timeout)
            self._resources.callback(self.readers.close)
        self.manifest["camera_metadata"] = asdict(self.readers.metadata)
        self.manifest["camera_info"] = self.readers.camera_info()
        self._worker = Thread(target=self._run, name="raw-part-writer")
        self._worker.start()
        if not self._ready.wait(timeout):
            self.check()
            raise RuntimeError(
                "raw recorder did not receive advancing camera and telemetry streams"
            )
        self.check()

    def begin(self):
        with self._manifest_lock:
            self.check()
            self.manifest.update(status="recording", start_ns=time.monotonic_ns())
            self._write_manifest()

    def check(self):
        if self._error is not None:
            raise RuntimeError(
                f"raw capture failed; files retained at {self.root}: {self._error}"
            ) from self._error
        if self._worker is None or not self._worker.is_alive():
            raise RuntimeError(f"raw recorder stopped; files retained at {self.root}")

    def request_stop(self, disposition="interrupted"):
        """Mark the operator boundary immediately; the writer drains and syncs."""
        if self._stop_request is None:
            self._stop_request = time.monotonic_ns(), str(disposition)

    def stop(self, disposition="interrupted"):
        self.request_stop(disposition)
        try:
            if self._worker is not None:
                self._worker.join()
            if self._error is not None:
                raise RuntimeError(
                    f"raw recorder did not finalize; files retained at {self.root}"
                ) from self._error
        finally:
            self._resources.close()

    def _enqueue(self, records):
        try:
            self._queue.put_nowait(records)
        except Full as exc:
            raise RuntimeError("native raw writer fell behind capture") from exc

    def _collect_cameras(self):
        reader = self.readers
        max_age = self.config.system.cameras.max_age_s
        seq, last_pair = -1, time.monotonic()
        while not self._stop_capture.is_set():
            if (error := reader.exception()) is not None:
                raise RuntimeError("camera bridge stopped during capture") from error
            pair = reader.latest_pair()
            now = time.monotonic()
            if pair is None or not all(
                sample.seq > seq and 0 <= now - sample.monotonic_s <= max_age
                for sample in pair
            ):
                if now - last_pair > max_age:
                    raise RuntimeError(
                        "camera bridge did not deliver a fresh advancing pair"
                    )
                self._stop_capture.wait(0.005)
                continue
            seq = pair[0].seq
            last_pair = min(sample.monotonic_s for sample in pair)
            self._enqueue(tuple(_camera_rows(pair, round(now * NS_PER_SECOND))))

    def _collect_telemetry(self):
        system = self.config.system
        required = {*TELEMETRY_SIGNALS, "eef"}
        ages = {role: system.joint_safety.max_feedback_age_s for role in required}
        ages["eef"] = system.eef.max_feedback_age_s
        start = time.monotonic_ns()
        previous = {}
        while not self._stop_capture.is_set():
            tick = time.monotonic()
            records = _telemetry_records(self.telemetry, system)
            batch = []
            for role, item in records.items():
                received = item["receive_ns"]
                if received <= previous.get(role, 0):
                    continue
                previous[role] = received
                batch.append((item, None))
            now = time.monotonic_ns()
            stale = [
                role
                for role in required
                if now - previous.get(role, start) > round(ages[role] * NS_PER_SECOND)
            ]
            if stale:
                raise RuntimeError(
                    f"stale or missing telemetry: {', '.join(sorted(stale))}"
                )
            if batch:
                self._enqueue(batch)
            self._stop_capture.wait(
                max(0.0, tick + TELEMETRY_POLL_S - time.monotonic())
            )

    def _producer(self, collect):
        try:
            collect()
        except Exception as exc:
            if not self._stop_capture.is_set():
                self._error = exc
                self._ready.set()

    def _run(self):
        producers = [
            Thread(target=self._producer, args=(collect,), name=collect.__name__)
            for collect in (self._collect_cameras, self._collect_telemetry)
        ]
        started = []
        try:
            for thread in producers:
                thread.start()
                started.append(thread)
            while not self._finish.is_set():
                self._write_part(part_stem(len(self._parts)), started)
        except Exception as exc:
            self._error = exc
        finally:
            self._stop_capture.set()
            for thread in started:
                thread.join()
            try:
                with self._manifest_lock:
                    if self._stop_request is not None:
                        end_ns, disposition = self._stop_request
                        self.manifest.update(end_ns=end_ns, disposition=disposition)
                    self.manifest.update(
                        parts=self._parts,
                        status="finalized"
                        if self._parts and self._error is None
                        else "incomplete",
                    )
                    self._write_manifest()
            except Exception as exc:
                if self._error is None:
                    self._error = exc
            finally:
                self._ready.set()

    def _write_part(self, stem, producers):
        binary_path = self.root / f"{stem}.bin"
        index_path = self.root / f"{stem}.jsonl"
        binary_open = binary_path.with_suffix(".bin.tmp")
        index_open = index_path.with_suffix(".jsonl.tmp")
        count = 0
        deadline = time.monotonic() + PART_DURATION_S
        with (
            binary_open.open("xb") as binary,
            index_open.open("x", encoding="utf-8") as index,
        ):
            while time.monotonic() < deadline or count == 0 or self._finish.is_set():
                if not self._finish.is_set() and self._should_finish():
                    self._stop_capture.set()
                    for thread in producers:
                        thread.join()
                    self._finish.set()
                try:
                    batch = self._queue.get(
                        timeout=0 if self._finish.is_set() else TELEMETRY_POLL_S
                    )
                except Empty:
                    if self._finish.is_set():
                        break
                    continue
                for row, data in batch:
                    role = row["role"]
                    if data is not None:
                        row.update(
                            offset=binary.tell(), size=len(data), crc32=zlib.crc32(data)
                        )
                        binary.write(data)
                    row["index"] = self._indices[role]
                    index.write(
                        json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                    )
                    self._latest[role] = row["source_ns"] or row["receive_ns"]
                    self._indices[role] += 1
                    count += 1
                if all(self._indices[role] >= 2 for role in self.manifest["topics"]):
                    self._ready.set()
            if count:
                index.write(
                    json.dumps({"records": count, "binary_bytes": binary.tell()}) + "\n"
                )
                for stream in (binary, index):
                    stream.flush()
                    os.fsync(stream.fileno())
        if count:
            binary_open.rename(binary_path)
            sync_path(self.root)
            index_open.rename(index_path)
            sync_path(self.root)
            self._parts.append(stem)
        else:
            binary_open.unlink()
            index_open.unlink()

    def _should_finish(self):
        if self._error is not None:
            return True
        if self._stop_request is None:
            return False
        end, disposition = self._stop_request
        if disposition != "save" or "start_ns" not in self.manifest:
            return True
        system = self.config.system
        tail_s = max(
            system.joint_safety.max_feedback_age_s, system.eef.max_feedback_age_s
        )
        start = self.manifest["start_ns"]
        fps = int(self.config.collection.fps)
        # Match the final grid point strictly before the operator boundary.
        final_index = ((end - start) * fps - 1) // NS_PER_SECOND
        final_sample = start + final_index * NS_PER_SECOND // fps
        if all(self._latest.get(role, 0) >= final_sample for role in STATE_ROLES):
            return True
        if time.monotonic_ns() >= end + round(tail_s * NS_PER_SECOND):
            self._error = RuntimeError(
                "capture has no fresh post-save interpolation boundary"
            )
            return True
        return False


BagCapture = RawBagRecorder


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the collection camera streams.")
    parser.add_argument("--system-config", required=True, type=Path)
    args = parser.parse_args()
    try:
        require_camera_topics_delivered(load_system_config(args.system_config))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
