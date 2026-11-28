"""Publish and read recent SO-Leader samples without opening another serial bus."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import monotonic_ns

from embodied_ops.artifacts import atomic_write_json

from galaxea_a1_runtime.runtime.local_ipc import process_state_root

_BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
_STATUS_FILE = "a1-teleop-leader-feedback.json"
_LOGGER = logging.getLogger(__name__)


def _boot_id() -> str:
    try:
        return _BOOT_ID.read_text(encoding="ascii").strip()
    except OSError:
        return ""


class LeaderFeedback:
    """Read telemetry written by the single running SO-Leader owner."""

    def __init__(self) -> None:
        self.path = process_state_root() / _STATUS_FILE
        self.boot_id = _boot_id()

    def online(self, *, max_age_s: float) -> bool:
        if not self.boot_id:
            return False
        try:
            sample = json.loads(self.path.read_text(encoding="ascii"))
        except (OSError, ValueError):
            return False
        if not isinstance(sample, dict) or sample.get("boot_id") != self.boot_id:
            return False
        read_at = sample.get("read_at_ns")
        if type(read_at) is not int:
            return False
        return 0 <= monotonic_ns() - read_at <= max_age_s * 1e9


@contextmanager
def report_leader_feedback(
    *, enabled: bool, interval_s: float
) -> Iterator[Callable[[], None]]:
    """Record successful reads in memory and write telemetry off the control loop."""

    if not enabled:
        yield lambda: None
        return
    status = LeaderFeedback()
    stop = Event()
    latest_read = 0

    def mark_read() -> None:
        nonlocal latest_read
        latest_read = monotonic_ns()

    def report() -> None:
        written = 0
        reported_error = False
        while not stop.wait(interval_s):
            read_at = latest_read
            if read_at == written:
                continue
            try:
                atomic_write_json(
                    status.path, {"boot_id": status.boot_id, "read_at_ns": read_at}
                )
            except (OSError, RuntimeError) as exc:
                if not reported_error:
                    _LOGGER.warning("Could not report SO-Leader feedback: %s", exc)
                reported_error = True
                continue
            written = read_at
            reported_error = False

    worker = Thread(target=report, name="a1-leader-feedback", daemon=True)
    try:
        if status.boot_id:
            try:
                worker.start()
            except RuntimeError as exc:
                _LOGGER.warning("Could not start SO-Leader telemetry: %s", exc)
        yield mark_read
    finally:
        stop.set()
