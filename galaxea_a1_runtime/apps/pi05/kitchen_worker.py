"""Local image and action exchange with the CUDA π0.5 Kitchen worker."""

from __future__ import annotations

import fcntl
import io
import os
import socket
import struct
import subprocess
import sys
import time
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from galaxea_a1_runtime.apps.pi05.kitchen_model import (
    KitchenActor,
    KitchenConfig,
)

LENGTH = struct.Struct("!I")
MAX_PAYLOAD = 8 * 1024 * 1024
STARTUP_TIMEOUT_S = 90.0


def send(sock: socket.socket, **arrays: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    payload = buffer.getbuffer()
    sock.sendall(LENGTH.pack(len(payload)))
    sock.sendall(payload)


def _read(sock: socket.socket, size: int) -> bytearray:
    data = bytearray(size)
    remaining = memoryview(data)
    while remaining:
        received = sock.recv_into(remaining)
        if received == 0:
            raise EOFError("Kitchen model process disconnected")
        remaining = remaining[received:]
    return data


def receive(sock: socket.socket) -> dict[str, np.ndarray]:
    (size,) = LENGTH.unpack(_read(sock, LENGTH.size))
    if size > MAX_PAYLOAD:
        raise ValueError("Oversize Kitchen inference message")
    with np.load(io.BytesIO(_read(sock, size)), allow_pickle=False) as message:
        return dict(message)


def receive_result(sock: socket.socket) -> dict[str, np.ndarray]:
    result = receive(sock)
    if "error" in result:
        raise RuntimeError(str(result["error"].item()))
    return result


@contextmanager
def open_worker(config: KitchenConfig, root: Path):
    """Connect one workflow to the private, lazily started actor cache."""
    from galaxea_a1_runtime.runtime.local_ipc import process_socket_path

    endpoint = process_socket_path("pi05-actor-cache.sock")
    endpoint.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    endpoint.parent.chmod(0o700)
    with (endpoint.parent / "pi05-actor-cache.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            try:
                connection.connect(str(endpoint))
            except (FileNotFoundError, ConnectionRefusedError):
                connection.close()
                log_path = endpoint.parent / "pi05-actor-cache.log"
                with log_path.open("a") as log:
                    process = subprocess.Popen(
                        [
                            str(config.python),
                            "-m",
                            "galaxea_a1_runtime.apps.pi05.kitchen_cache",
                            str(root),
                            str(endpoint),
                        ],
                        cwd=root,
                        env={
                            **os.environ,
                            "JAX_PLATFORMS": "cpu",
                            "OMP_NUM_THREADS": "4",
                            "OPENBLAS_NUM_THREADS": "1",
                            "PYTHONDONTWRITEBYTECODE": "1",
                            "PYTHONUNBUFFERED": "1",
                        },
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                deadline = time.monotonic() + STARTUP_TIMEOUT_S
                while True:
                    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    try:
                        connection.connect(str(endpoint))
                        break
                    except (FileNotFoundError, ConnectionRefusedError):
                        connection.close()
                        if process.poll() is not None:
                            raise RuntimeError(f"Actor cache exited; see {log_path}")
                        if time.monotonic() >= deadline:
                            process.terminate()
                            raise TimeoutError(
                                f"Actor cache failed to start; see {log_path}"
                            )
                        time.sleep(0.05)
            connection.settimeout(STARTUP_TIMEOUT_S)
            started = time.monotonic()
            send(
                connection,
                checkpoint=np.array(str(config.checkpoint)),
                sha256=np.array(config.sha256),
            )
            response = receive_result(connection)
            if not response["ready"].item():
                raise RuntimeError("Actor cache did not become ready")
            print(
                f"[INFO] Actor {'reused' if response['reused'].item() else 'loaded'} "
                f"in {time.monotonic() - started:.2f}s",
                flush=True,
            )
            yield connection
        finally:
            connection.close()
            fcntl.flock(lock, fcntl.LOCK_UN)


def main() -> None:
    root, checkpoint, sha256, fd = sys.argv[1:]
    with socket.socket(fileno=int(fd)) as connection:
        with tempfile.TemporaryDirectory(prefix="kitchen-openpi-") as scratch:
            actor = KitchenActor(Path(checkpoint), sha256, Path(root), Path(scratch))
            send(connection, ready=np.array(True))
            torch = actor.torch
            with (
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True),
            ):
                while True:
                    try:
                        payload = receive(connection)
                    except EOFError:
                        return
                    prompt = str(payload["prompt"].item())
                    actions, capped = actor.predict(
                        payload["front"],
                        payload["wrist"],
                        payload["state"],
                        prompt,
                    )
                    send(connection, actions=actions, capped=np.array(capped))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
