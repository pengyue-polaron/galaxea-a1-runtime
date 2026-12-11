"""Exclusive local pick/reset queue with frame-bound selections and owner cleanup."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from .pick_config import NUMERICAL_WORKER_ENV, load_pick_config
from .pick_protocol import status, write_json, process_identity

TERMINAL_PHASES = {"completed", "failed", "stopped", "cancelled", "empty_grasp"}
SERVICE_MAX_AGE_S = 3.0


def owner_alive(job):
    path = job / "request_owner.json"
    if not path.exists():
        return True
    owner = json.loads(path.read_text())
    try:
        return process_identity(owner["pid"]) == owner
    except (FileNotFoundError, ProcessLookupError):
        return False


def service_state(config):
    value = json.loads((config.spool / "service.json").read_text())
    if time.time() - value["heartbeat"] > SERVICE_MAX_AGE_S:
        raise RuntimeError("Pick service is not live")
    return value


def submit(config, *, target=None, destination=None, reset=False, owner_pid=None):
    if reset == (target is not None):
        raise ValueError("Submit exactly one pick target or reset action")
    if target is not None and (
        not isinstance(target, str) or not target.strip() or len(target) > 200
    ):
        raise ValueError("Expected a short nonempty target name")
    if destination is not None and (
        reset
        or not isinstance(destination, str)
        or not destination.strip()
        or len(destination) > 200
    ):
        raise ValueError("Expected a short explicit placement destination")
    with (config.spool / "submission.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = service_state(config)
        for candidate in (config.spool / "jobs").iterdir():
            if not (candidate / "request.json").exists():
                continue
            state_path = candidate / "status.json"
            if (
                not state_path.exists()
                or json.loads(state_path.read_text())["phase"] not in TERMINAL_PHASES
            ):
                raise RuntimeError("A robot action is already active")
        if current["job_id"]:
            raise RuntimeError("Previous robot action is still cleaning up")
        job = (
            config.spool
            / "jobs"
            / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
        )
        job.mkdir()
        if owner_pid is not None:
            write_json(
                job / "request_owner.json", process_identity(owner_pid), exclusive=True
            )
        write_json(
            job / "request.json",
            {"action": "reset"}
            if reset
            else {
                "target": target.strip(),
                **(
                    {"destination": destination.strip()}
                    if destination is not None
                    else {}
                ),
            },
            exclusive=True,
        )
        return job


def cancel(config, job_id):
    if Path(job_id).name != job_id:
        raise ValueError("Invalid job id")
    job = config.spool / "jobs" / job_id
    if not (job / "request.json").exists():
        raise ValueError("Unknown job")
    state = service_state(config)
    existing = (
        json.loads((job / "status.json").read_text())
        if (job / "status.json").exists()
        else {}
    )
    if state["job_id"] != job_id and existing.get("phase") in TERMINAL_PHASES:
        return
    if state["job_id"] not in (None, job_id):
        raise ValueError("Stop request belongs to another job")
    if not (job / "cancel.json").exists():
        write_json(
            job / "cancel.json",
            {"job_id": job_id, "requested_at": time.time()},
            exclusive=True,
        )


def select(config, job_id, request_id, image_sha256, box, *, place_box=None):
    if Path(job_id).name != job_id:
        raise ValueError("Invalid job id")
    job = config.spool / "jobs" / job_id
    request = json.loads((job / "selection_request.json").read_text())
    if (
        time.time() >= request["expires_at"]
        or json.loads((job / "status.json").read_text())["phase"]
        != "awaiting_target_box"
    ):
        raise ValueError("Selection expired or already consumed")
    response = {
        "job_id": job_id,
        "request_id": request_id,
        "image_sha256": image_sha256,
        "box": box,
    }
    if any(
        response[key] != request[key]
        for key in ("job_id", "request_id", "image_sha256")
    ):
        raise ValueError("Selection is not bound to this frame")
    if (
        not isinstance(box, list)
        or len(box) != 4
        or any(type(x) is not int for x in box)
    ):
        raise ValueError("Expected integer X Y W H")
    if request.get("destination"):
        if (
            not isinstance(place_box, list)
            or len(place_box) != 4
            or any(type(v) is not int for v in place_box)
        ):
            raise ValueError("Expected placement X Y W H for this request")
        response["place_box"] = place_box
    elif place_box is not None:
        raise ValueError("Unexpected placement for pick-only request")
    attempt = request.get("attempt", 1)
    response_path = job / (
        "selection.json" if attempt == 1 else f"selection_{attempt:02}.json"
    )
    write_json(response_path, response, exclusive=True)


def stop_owned_runtime(config, job):
    if (job / "runtime_owned.json").exists():
        subprocess.run(
            [str(config.root / "scripts/runtime/a1_joint_runtime.sh"), "stop"],
            check=True,
        )
        (config.spool / "runtime_owner.json").unlink(missing_ok=True)


def serve(config):
    config.spool.mkdir(parents=True, exist_ok=True)
    lock = (config.spool / "owner.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (config.spool / "jobs").mkdir(exist_ok=True)
    child = job = cancelled_at = None

    def interrupt(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, interrupt)
    try:
        for old in (config.spool / "jobs").iterdir():
            if (old / "request.json").exists() and not (old / "status.json").exists():
                status(old, "cancelled", detail="Controller restarted before execution")
        print(f"Pick/reset controller ready: {config.spool}", flush=True)
        while True:
            if child is not None and child.poll() is not None:
                previous = json.loads((job / "status.json").read_text())
                if previous["phase"] not in TERMINAL_PHASES:
                    status(
                        job,
                        "stopped" if cancelled_at else "failed",
                        detail="Worker exited",
                        exit_code=child.returncode,
                    )
                child = job = cancelled_at = None
            write_json(
                config.spool / "service.json",
                {
                    "pid": os.getpid(),
                    "heartbeat": time.time(),
                    "job_id": job.name if child else None,
                },
            )
            if child is not None:
                if cancelled_at is None and (
                    (job / "cancel.json").exists() or not owner_alive(job)
                ):
                    os.killpg(child.pid, signal.SIGINT)
                    cancelled_at = time.monotonic()
                if cancelled_at is not None and time.monotonic() - cancelled_at > 45:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                    stop_owned_runtime(config, job)
                    status(job, "stopped", detail="Worker required forced cleanup")
            else:
                for candidate in sorted((config.spool / "jobs").iterdir()):
                    if (
                        not (candidate / "request.json").is_file()
                        or (candidate / "status.json").exists()
                    ):
                        continue
                    job = candidate
                    if (job / "cancel.json").exists() or not owner_alive(job):
                        status(job, "stopped", detail="Requester is no longer active")
                        job = None
                        continue
                    request = json.loads((job / "request.json").read_text())
                    if set(request) in ({"target"}, {"target", "destination"}):
                        module = "pick_worker"
                    elif request == {"action": "reset"}:
                        module = "pick_reset"
                    else:
                        status(job, "failed", detail="Invalid workflow request")
                        job = None
                        continue
                    status(job, "accepted", target=request.get("target", "复位"))
                    import embodied_ops

                    emb_parent = Path(embodied_ops.__file__).resolve().parent.parent
                    env = {
                        **os.environ,
                        **NUMERICAL_WORKER_ENV,
                        "PYTHONPATH": os.pathsep.join(
                            (
                                str(config.root),
                                str(config.root / "external/graspgenx"),
                                str(emb_parent),
                            )
                        ),
                    }
                    with (job / "run.log").open("a") as log:
                        child = subprocess.Popen(
                            [
                                str(config.paths["model_python"]),
                                "-m",
                                "galaxea_a1_runtime.apps.graspgenx." + module,
                                "--config",
                                str(config.path),
                                "--job",
                                str(job),
                            ],
                            cwd=config.root,
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    break
            time.sleep(0.2)
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGINT)
            try:
                child.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                stop_owned_runtime(config, job)
        from .pick_runtime import stop_resident

        try:
            stop_resident(config, process_identity(os.getpid()))
        finally:
            (config.spool / "service.json").unlink(missing_ok=True)
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("serve", "status", "reset"):
        commands.add_parser(name)
    pick = commands.add_parser("pick")
    pick.add_argument("target")
    pick.add_argument("--destination")
    commands.add_parser("cancel").add_argument("job_id")
    choose = commands.add_parser("select")
    choose.add_argument("job_id")
    choose.add_argument("--request-id", required=True)
    choose.add_argument("--image-sha256", required=True)
    choose.add_argument("--box", nargs=4, type=int, required=True)
    choose.add_argument("--place-box", nargs=4, type=int)
    args = parser.parse_args()
    config = load_pick_config(args.config)
    if args.command == "serve":
        serve(config)
    elif args.command == "status":
        for name in ("service.json", "status.json"):
            path = config.spool / name
            print(path.read_text() if path.exists() else f"{name}: unavailable")
    elif args.command in ("pick", "reset"):
        print(
            submit(
                config,
                target=getattr(args, "target", None),
                destination=getattr(args, "destination", None),
                reset=args.command == "reset",
            )
        )
    elif args.command == "cancel":
        cancel(config, args.job_id)
    elif args.command == "select":
        select(
            config,
            args.job_id,
            args.request_id,
            args.image_sha256,
            args.box,
            place_box=args.place_box,
        )
        print("Target selected; live workflow continues")


if __name__ == "__main__":
    main()
