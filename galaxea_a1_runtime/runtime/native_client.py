"""Client for the native driver's local control socket."""

from __future__ import annotations

import math
import os
import socket
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from msgpack import UnpackException

from galaxea_a1_runtime.runtime.local_ipc import (
    process_socket_path,
    receive_packet,
    send_packet,
)

_CONTROL_SOCKET = "a1-native-control.sock"
_MAX_RESPONSE_BYTES = 256 * 1024
_IO_TIMEOUT_S = 0.2


def uses_native_a1_driver() -> bool:
    return os.environ.get("A1_DRIVER_BACKEND", "native").strip().lower() != "ros1"


class NativeA1Error(RuntimeError):
    """A native A1 control request failed."""


class NativeA1TimeoutError(NativeA1Error):
    """The control request timed out."""


class NativeA1UnavailableError(NativeA1Error):
    """The control socket could not be reached or closed early."""


class NativeA1RejectedError(NativeA1Error):
    """The driver rejected the request."""


class NativeA1ProtocolError(NativeA1Error):
    """The control socket returned an invalid response."""


class NativeA1Client:
    """Send one request per Unix connection. The driver leases by peer PID."""

    def __init__(
        self, *, socket_path: Path | None = None, timeout_s: float = _IO_TIMEOUT_S
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("native A1 socket timeout must be finite and positive")
        self.socket_path = socket_path or process_socket_path(_CONTROL_SOCKET)
        self.timeout_s = timeout_s

    def status(self) -> dict[str, Any]:
        return self._request("status")

    def set_profile(self, profile: str) -> dict[str, Any]:
        return self._request("set_profile", profile=profile)

    def arm(self, enable: bool) -> dict[str, Any]:
        return self._request("arm", enable=enable)

    def command(
        self, joints: Sequence[float], gripper_mm: float | None = None
    ) -> dict[str, Any]:
        return self._request("command", joints=list(joints), gripper_mm=gripper_mm)

    def function(self, code: int) -> dict[str, Any]:
        return self._request("function", code=code)

    def _request(self, operation: str, **fields: Any) -> dict[str, Any]:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
                peer.settimeout(self.timeout_s)
                peer.connect(str(self.socket_path))
                send_packet(peer, {"op": operation, **fields})
                reply = receive_packet(peer, max_bytes=_MAX_RESPONSE_BYTES)
        except TimeoutError as exc:
            raise NativeA1TimeoutError(
                f"Native A1 {operation} timed out at {self.socket_path}"
            ) from exc
        except OSError as exc:
            raise NativeA1UnavailableError(
                f"Native A1 {operation} socket unavailable at {self.socket_path}: {exc}"
            ) from exc
        except (ValueError, UnpackException) as exc:
            raise NativeA1ProtocolError(
                f"Native A1 {operation} returned an invalid packet: {exc}"
            ) from exc
        if reply is None:
            raise NativeA1UnavailableError(
                f"Native A1 {operation} socket closed without a reply at {self.socket_path}"
            )
        if not isinstance(reply, dict) or type(reply.get("ok")) is not bool:
            raise NativeA1ProtocolError(f"Native A1 {operation} reply is missing ok")
        if not reply["ok"]:
            raise NativeA1RejectedError(
                f"Native A1 {operation} rejected: {reply.get('error', 'unspecified error')}"
            )
        return reply
