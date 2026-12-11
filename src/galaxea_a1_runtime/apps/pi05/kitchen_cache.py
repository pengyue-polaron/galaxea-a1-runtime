"""Keep one verified π0.5 actor warm between operator workflows."""

from __future__ import annotations

from contextlib import suppress
import gc
import os
from pathlib import Path
import socket
import stat
import sys
import tempfile

import numpy as np

from galaxea_a1_runtime.apps.pi05.kitchen_model import KitchenActor, load_verified_stats
from galaxea_a1_runtime.apps.pi05.kitchen_worker import receive, send

# A bounded idle period lets consecutive reset/inference runs reuse GPU memory.
IDLE_TIMEOUT_S = 600.0
CLIENT_TIMEOUT_S = 120.0


def main() -> None:
    import torch

    root, socket_name = map(Path, sys.argv[1:])
    socket_name.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    socket_name.parent.chmod(0o700)
    try:
        mode = socket_name.lstat().st_mode
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISSOCK(mode):
            raise RuntimeError(f"Actor cache path is not a socket: {socket_name}")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            try:
                probe.connect(str(socket_name))
            except (ConnectionRefusedError, FileNotFoundError):
                socket_name.unlink(missing_ok=True)
            else:
                raise RuntimeError(f"Actor cache is already listening: {socket_name}")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(socket_name))
        os.chmod(socket_name, 0o600)
        listener.listen(1)
        listener.settimeout(IDLE_TIMEOUT_S)
        identity = None
        actor = None
        scratch = None
        try:
            while True:
                try:
                    connection, _ = listener.accept()
                except TimeoutError:
                    return
                with connection:
                    connection.settimeout(CLIENT_TIMEOUT_S)
                    phase = "loading"
                    try:
                        request = receive(connection)
                        checkpoint = Path(str(request["checkpoint"].item())).resolve()
                        sha256 = str(request["sha256"].item())
                        receipt, _ = load_verified_stats(checkpoint, sha256)
                        requested = (str(checkpoint), sha256, receipt["stats_sha256"])
                        reused = actor is not None and requested == identity
                        if not reused:
                            if actor is not None:
                                actor.torch.clear_autocast_cache()
                                actor = None
                                gc.collect()
                                torch.cuda.empty_cache()
                                scratch.cleanup()
                            identity = None
                            scratch = tempfile.TemporaryDirectory(
                                prefix="kitchen-openpi-"
                            )
                            actor = KitchenActor(
                                checkpoint, sha256, root, Path(scratch.name)
                            )
                            identity = requested
                        send(connection, ready=np.array(True), reused=np.array(reused))
                        phase = "predicting"
                        # The A1 actor shares GPU memory with other policy services.
                        # Keep BF16 autocast without retaining converted weight copies.
                        with (
                            torch.inference_mode(),
                            torch.autocast(
                                "cuda", dtype=torch.bfloat16, cache_enabled=False
                            ),
                        ):
                            while True:
                                payload = receive(connection)
                                actions, capped = actor.predict(
                                    payload["front"],
                                    payload["wrist"],
                                    payload["state"],
                                    str(payload["prompt"].item()),
                                )
                                send(
                                    connection, actions=actions, capped=np.array(capped)
                                )
                    except torch.OutOfMemoryError:
                        with suppress(ConnectionError, TimeoutError):
                            send(
                                connection,
                                error=np.array(
                                    f"π0.5 CUDA out of memory while {phase}"
                                ),
                            )
                        raise
                    except (BrokenPipeError, ConnectionError, EOFError, TimeoutError):
                        continue
                    except (RuntimeError, ValueError) as error:
                        with suppress(ConnectionError, TimeoutError):
                            send(connection, error=np.array(str(error)))
                        raise
        finally:
            if scratch is not None:
                scratch.cleanup()
            socket_name.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
