"""Local, frame-bound chat-agent selection and display-only job status."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import time
import uuid

from .calibration import sha256


def write_json(path: Path, value, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        if exclusive:
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def status(job, phase, **values):
    record = {"job_id": job.name, "phase": phase, "updated_at": time.time(), **values}
    write_json(job / "status.json", record)
    write_json(job.parent.parent / "status.json", record)
    print(json.dumps(record, ensure_ascii=False), file=sys.stderr, flush=True)


def select_target(
    job, target, capture, timeout_s, *, destination=None, attempt=1, feedback=None
):
    image = capture / "rgb.png"
    request = {
        "job_id": job.name,
        "request_id": uuid.uuid4().hex,
        "target": target,
        "image": str(image),
        "image_sha256": sha256(image),
        "expires_at": time.time() + timeout_s,
    }
    if destination:
        request["destination"] = destination
    request["attempt"] = attempt
    if feedback:
        request["feedback"] = feedback
    write_json(job / "selection_request.json", request)
    status(job, "awaiting_target_box", **request)
    response_path = job / (
        "selection.json" if attempt == 1 else f"selection_{attempt:02}.json"
    )
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if response_path.exists():
            response = json.loads(response_path.read_text())
            expected = {"job_id", "request_id", "image_sha256", "box"}
            if destination:
                expected.add("place_box")
            if set(response) != expected or any(
                response[key] != request[key]
                for key in ("job_id", "request_id", "image_sha256")
            ):
                raise ValueError("Stale or cross-run target selection")
            if sha256(image) != request["image_sha256"]:
                raise ValueError("Selection image changed")
            box = response["box"]
            if (
                not isinstance(box, list)
                or len(box) != 4
                or any(type(x) is not int for x in box)
            ):
                raise ValueError("Selection must supply integer X Y W H")
            if destination:
                place_box = response["place_box"]
                if (
                    not isinstance(place_box, list)
                    or len(place_box) != 4
                    or any(type(v) is not int for v in place_box)
                ):
                    raise ValueError("Placement requires integer X Y W H")
            return response
        time.sleep(0.2)
    raise TimeoutError("Target selection timed out; no grasp executed")


def process_identity(pid):
    stat = Path(f"/proc/{pid}/stat").read_text()
    return {"pid": pid, "start_ticks": stat.rsplit(")", 1)[1].split()[19]}
