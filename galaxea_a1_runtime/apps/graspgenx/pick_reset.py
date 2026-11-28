"""One tracked reset through the pick controller's exclusive guarded worker."""

from __future__ import annotations
import argparse
import ctypes
import os
from pathlib import Path
import signal

from .pick_config import load_pick_config
from .pick_motion import PickMotion
from .pick_protocol import status
from .pick_runtime import pick_runtime
from galaxea_a1_runtime.configuration.system import load_system_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    c = load_pick_config(args.config)
    job = args.job.resolve()
    if job.parent != c.spool / "jobs":
        raise ValueError("Reset job outside configured spool")
    s = load_system_config(c.paths["system"])

    def interrupt(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, interrupt)
    parent = os.getppid()
    if (
        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0
        or os.getppid() != parent
    ):
        raise RuntimeError("Cannot bind reset worker to its owner")
    with pick_runtime(c, s, job):
        try:
            status(job, "resetting", target="复位")
            motion = PickMotion(c, s, None)
            with motion.execution_session():
                motion.park()
            status(
                job,
                "completed",
                target="复位",
                detail="Returned to the tracked initial pose",
            )
        except BaseException as exc:
            status(
                job,
                "stopped" if isinstance(exc, KeyboardInterrupt) else "failed",
                target="复位",
                error=str(exc) or type(exc).__name__,
            )
            raise


if __name__ == "__main__":
    main()
