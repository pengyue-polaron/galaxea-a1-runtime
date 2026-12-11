"""Read-only, same-host telemetry snapshots over length-prefixed MessagePack.

Timestamps named received_at_s or captured_at_s use the host monotonic clock.
Source stamps are ROS header nanoseconds (zero when absent). Joint vectors are
in joint_names order and radians. Gripper vectors contain one stroke in mm.
Poses and transforms use metres and XYZW quaternions.
"""

from __future__ import annotations

import socket
import socketserver
from collections.abc import Callable
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import TypedDict

from msgpack import PackValueError, UnpackException

from galaxea_a1_runtime.runtime.local_ipc import (
    PACKET_LENGTH,
    prepare_unix_socket,
    process_socket_path,
    receive_packet,
    send_packet,
)

TELEMETRY_PROTOCOL_VERSION = 1
_SOCKET_NAME = "a1-telemetry.sock"
_MAX_REQUEST_BYTES = 128
_MAX_SNAPSHOT_BYTES = 256 * 1024
_IO_TIMEOUT_S = 0.2
_REQUEST = {"schema_version": TELEMETRY_PROTOCOL_VERSION, "operation": "snapshot"}


class VectorSample(TypedDict):
    received_at_s: float
    source_stamp_ns: int
    values: tuple[float, ...]


class PoseSample(TypedDict):
    received_at_s: float
    source_stamp_ns: int
    frame_id: str
    position: tuple[float, ...]
    quaternion: tuple[float, ...]


class Transform(TypedDict):
    received_at_s: float
    source_stamp_ns: int
    parent: str
    child: str
    static: bool
    position: tuple[float, ...]
    quaternion: tuple[float, ...]


class TelemetrySnapshot(TypedDict):
    schema_version: int
    captured_at_s: float
    joint_names: tuple[str, ...]
    signals: dict[str, VectorSample]
    eef_pose: PoseSample | None
    transforms: list[Transform]
    relay_status: dict | None
    motor_status: dict | None
    diagnostics: list[dict]


class TelemetryIpcClient:
    """Poll independently of ROS. Unavailable, stale or incompatible replies yield None."""

    def __init__(
        self,
        *,
        socket_path: Path | None = None,
        timeout_s: float = _IO_TIMEOUT_S,
    ) -> None:
        self.socket_path = socket_path or process_socket_path(_SOCKET_NAME)
        self.timeout_s = timeout_s

    def poll(self, *, max_age_s: float = 0.5) -> TelemetrySnapshot | None:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(self.timeout_s)
                client.connect(str(self.socket_path))
                send_packet(client, _REQUEST)
                snapshot = receive_packet(client, max_bytes=_MAX_SNAPSHOT_BYTES)
        except (OSError, ValueError, UnpackException):
            return None

        if not isinstance(snapshot, dict):
            return None
        captured = snapshot.get("captured_at_s")
        if (
            type(snapshot.get("schema_version")) is not int
            or snapshot["schema_version"] != TELEMETRY_PROTOCOL_VERSION
            or type(captured) not in (int, float)
            or not isfinite(captured)
            or not 0 <= monotonic() - captured <= max_age_s
            or not TelemetrySnapshot.__required_keys__ <= snapshot.keys()
            or not isinstance(snapshot["joint_names"], list)
            or not isinstance(snapshot["signals"], dict)
            or not isinstance(snapshot["transforms"], list)
            or not isinstance(snapshot["diagnostics"], list)
        ):
            return None
        return snapshot


class _SnapshotHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        self.request.settimeout(_IO_TIMEOUT_S)
        try:
            request = receive_packet(self.request, max_bytes=_MAX_REQUEST_BYTES)
            if request != _REQUEST or type(request["schema_version"]) is not int:
                return
            send_packet(self, self.server.snapshot())
        except (OSError, PackValueError, UnpackException):
            return

    def sendall(self, packet: bytes) -> None:
        if len(packet) > PACKET_LENGTH.size + _MAX_SNAPSHOT_BYTES:
            raise ValueError("telemetry snapshot exceeds protocol size limit")
        self.request.sendall(packet)


class TelemetryIpcServer(socketserver.UnixStreamServer):
    """One bounded request per connection, with no write operations."""

    timeout = _IO_TIMEOUT_S

    def __init__(
        self,
        snapshot: Callable[[], TelemetrySnapshot],
        *,
        socket_path: Path | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.socket_path = socket_path or process_socket_path(_SOCKET_NAME)
        prepare_unix_socket(self.socket_path)
        super().__init__(
            str(self.socket_path), _SnapshotHandler, bind_and_activate=False
        )
        self._identity: tuple[int, int] | None = None
        try:
            self.server_bind()
            bound = self.socket_path.stat()
            self._identity = (bound.st_dev, bound.st_ino)
            self.socket_path.chmod(0o600)
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def server_close(self) -> None:
        super().server_close()
        try:
            current = self.socket_path.lstat()
            if self._identity == (current.st_dev, current.st_ino):
                self.socket_path.unlink()
        except FileNotFoundError:
            pass
