"""Frame-bound GraspGenX operations for the single A1 arm."""

from __future__ import annotations

import base64
import fcntl
import io
import json
import time
import uuid
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from embodied_ops.inference import GraspCandidate
from embodied_ops.skills import (
    CancellationToken,
    SkillCancelledError,
    SkillExecutionGate,
)
from PIL import Image, ImageDraw

from galaxea_a1_runtime.apps.graspgenx.pick_config import (
    load_pick_config,
    validate_pick_artifacts,
)
from galaxea_a1_runtime.backend import (
    A1_ARM_ID,
    A1Backend,
    RealA1Backend,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)
from galaxea_a1_runtime.configuration.base import discover_repo_root

if TYPE_CHECKING:
    from galaxea_a1_runtime.apps.graspgenx.pick_planning import PickBatch, PlannedPick


FRAME_MAX_AGE_S = 30.0
PHASES = (
    "open",
    "approach",
    "close",
    "lift",
    "return",
    "release",
    "retreat",
    "park_closed",
)


def box_xywh(bbox_xyxy, width, height):
    x0, y0, x1, y1 = bbox_xyxy
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("bbox_xyxy must lie inside the original front image")
    return x0, y0, x1 - x0, y1 - y0


@dataclass
class GraspFrame:
    frame_id: str
    joints: tuple[float, ...]
    captured_at: float
    stop_generation: int
    capture: Path | None = None
    depth_m: np.ndarray | None = None
    box: tuple[int, ...] | None = None
    batch: PickBatch | None = None
    plan_id: str | None = None
    pick: PlannedPick | DryPick | None = None

    def check_fresh(self):
        if time.monotonic() - self.captured_at >= FRAME_MAX_AGE_S:
            raise ValueError("Grasp frame expired. Capture a new scene.")


@dataclass
class DryPick:
    candidate: GraspCandidate
    grasp: tuple[float, ...]
    lift: tuple[float, ...]


class A1Grasps:
    """One current observation and one single-use plan, serialized by the service gate."""

    def __init__(self, backend: A1Backend, gate: SkillExecutionGate):
        self.gate = gate
        self.backend = backend
        self.frame: GraspFrame | None = None

    def _current_frame(self) -> GraspFrame:
        frame = self.frame
        if frame is None:
            raise ValueError("No current grasp frame")
        if frame.stop_generation != self.gate.stop_generation:
            raise SkillCancelledError("Capture a new grasp frame after STOP")
        frame.check_fresh()
        return frame

    @cached_property
    def config(self):
        root = discover_repo_root(self.backend.system.path)
        return load_pick_config(root / "configs/graspgenx/agentview.toml")

    def health(self, *, direct_camera: bool):
        result = {
            "backend": self.backend.name,
            "model": "GraspGenX",
            "gripper": self.config["gripper"],
        }
        try:
            if self.backend.name != "dryrun":
                if direct_camera:
                    raise ValueError("Grasp capture requires the host camera bridge")
                if (
                    not isinstance(self.backend, RealA1Backend)
                    or self.backend.endpoint
                    != self.backend.system.robot_service.endpoint
                    or self.backend.system.path != self.config.paths["system"]
                ):
                    raise ValueError(
                        "GraspGenX requires the local pick System and endpoint"
                    )
                validate_pick_artifacts(self.config)
        except (OSError, ValueError, KeyError) as exc:
            return {
                **result,
                "ok": False,
                "ready": False,
                "reason": "GRASP_UNAVAILABLE",
                "detail": str(exc),
            }
        return {**result, "ok": True, "ready": True}

    def observe(self, token: CancellationToken):
        self.frame = None
        generation = self.gate.stop_generation
        frame_id = uuid.uuid4().hex
        front = self.backend.system.cameras.front
        w, h = front.width, front.height
        if self.backend.name == "dryrun":
            captured_at = time.monotonic()
            arm = self.backend.snapshot().arm(A1_ARM_ID)
            image = Image.new("RGB", (w, h), "#deded9")
            rect = (w * 2 // 5, h * 2 // 5, w * 3 // 5, h * 3 // 5)
            ImageDraw.Draw(image).rectangle(rect, fill="#ce6b27")
            depth = np.full((h, w), 0.6, dtype=np.float32)
            x, y, right, bottom = rect
            depth[y : bottom + 1, x : right + 1] = 0.56
            frame = GraspFrame(
                frame_id, arm.q_rad, captured_at, generation, depth_m=depth
            )
        else:
            from galaxea_a1_runtime.apps.graspgenx.pick_worker import capture

            initial = self.config.spool / "skills" / frame_id / "capture"
            capture(self.config, initial, token=token)
            report = json.loads((initial / "report.json").read_text())
            frame = GraspFrame(
                frame_id,
                tuple(report["joint_positions"]),
                report["camera_monotonic_s"],
                generation,
                capture=initial,
            )
            with Image.open(initial / "rgb.png") as rgb:
                image = rgb.convert("RGB")
        jpeg = io.BytesIO()
        image.save(jpeg, format="JPEG")
        token.raise_if_cancelled()
        frame.check_fresh()
        self.frame = frame
        return {
            "ok": True,
            "camera": "front",
            "backend": self.backend.name,
            "frame_id": frame_id,
            "width": image.width,
            "height": image.height,
            "image_available": True,
            "image_bytes": jpeg.tell(),
            "image_jpeg_b64": base64.b64encode(jpeg.getvalue()).decode("ascii"),
            "joint_positions": list(frame.joints),
        }

    def _target(self, frame_id, bbox_xyxy, token):
        frame = self._current_frame()
        if frame_id != frame.frame_id:
            raise ValueError("Unknown or superseded grasp frame")
        front = self.backend.system.cameras.front
        box = box_xywh(bbox_xyxy, front.width, front.height)
        if frame.depth_m is not None:
            x, y, w, h = box
            # Synthetic overhead view centred on the captured TCP.
            xyz, quat = self.backend.ik_solver.forward(frame.joints)
            px, py, pz = map(float, xyz)
            z = float(frame.depth_m[y + h // 2, x + w // 2])
            position = (
                px + (0.5 - (y + h / 2) / front.height) * self.config["approach_m"],
                py + (0.5 - (x + w / 2) / front.width) * self.config["approach_m"],
                pz - self.config["approach_m"] + float(frame.depth_m.max()) - z,
            )
            return GraspCandidate(
                position,
                xyzw_to_wxyz(quat),
                1.0,
                frame="base",
                candidate_id="dryrun",
                metadata={"synthetic": True},
            )

        from galaxea_a1_runtime.apps.graspgenx.pick_planning import infer_pick
        from galaxea_a1_runtime.apps.graspgenx.pick_worker import invoke, prepare_scene

        if frame.batch is None or frame.box != box:
            job = frame.capture.parent / uuid.uuid4().hex
            scene = job / "scene"
            prepare_scene(self.config, frame.capture, box, frame_id, scene, token=token)
            frame.batch = infer_pick(
                self.config,
                self.backend.system,
                self.backend.ik_solver,
                job,
                frame.capture,
                frame_id,
                invoke,
                token=token,
            )
            frame.check_fresh()
            frame.box = box
        return frame.batch

    def infer(self, token, *, frame_id, bbox_xyxy, topk):
        start = time.perf_counter()
        batch = self._target(frame_id, bbox_xyxy, token)
        candidates = (
            [batch]
            if isinstance(batch, GraspCandidate)
            else [batch.candidate(i) for i in batch.indices[:topk]]
        )
        return {
            "ok": True,
            "frame_id": frame_id,
            "candidates": [c.to_dict() for c in candidates],
            "candidate_count": len(candidates),
            "infer_ms": (time.perf_counter() - start) * 1000,
        }

    def plan(self, token, *, frame_id, bbox_xyxy):
        batch = self._target(frame_id, bbox_xyxy, token)
        frame = self.frame
        solver = self.backend.ik_solver
        if isinstance(batch, GraspCandidate):
            quat = wxyz_to_xyzw(batch.quat_wxyz)
            x, y, z = batch.position_m
            grasp = solver.solve(frame.joints, batch.position_m, quat).joint_positions
            lift = solver.solve(
                grasp, (x, y, z + self.config["lift_m"]), quat
            ).joint_positions
            pick = DryPick(batch, grasp, lift)
            duration = (
                self.backend.move_duration(frame.joints, grasp) * 2
                + self.backend.move_duration(grasp, lift) * 2
                + 4 * self.backend.gripper_duration_s
            )
        else:
            from galaxea_a1_runtime.apps.graspgenx.pick_motion import PickRoutes
            from galaxea_a1_runtime.apps.graspgenx.pick_planning import plan_pick
            from galaxea_a1_runtime.apps.graspgenx.pick_worker import invoke

            routes = PickRoutes(self.config, self.backend.system, solver)
            job = batch.directory.parent
            frame.batch = None
            pick = plan_pick(
                self.config,
                self.backend.system,
                solver,
                routes,
                job,
                frame.capture,
                frame_id,
                invoke,
                start_joints=frame.joints,
                first_batch=batch,
                token=token,
            )
            duration = (
                pick.approach.duration
                + pick.carry.duration
                + pick.retreat.duration
                + 4 * routes.pose.gripper.publish_s
                + 7 * routes.pose.motion.hold_s
            )
        token.raise_if_cancelled()
        frame.check_fresh()
        frame.plan_id = uuid.uuid4().hex
        frame.pick = pick
        return {
            "ok": True,
            "plan_id": frame.plan_id,
            "selected_candidate": pick.candidate.to_dict(),
            "phases": list(PHASES),
            "duration_s": duration,
        }

    def execute(self, token, *, plan_id):
        frame = self._current_frame()
        if frame.pick is None or plan_id != frame.plan_id:
            raise ValueError("Unknown or consumed grasp plan")
        pick = frame.pick
        self.frame = None
        token.raise_if_cancelled()
        phases = list(PHASES)
        held = None
        if isinstance(pick, DryPick):
            if self.backend.snapshot().arm(A1_ARM_ID).q_rad != frame.joints:
                raise RuntimeError("Arm moved since grasp capture")
            grip, move = self.backend.set_gripper, self.backend.move_joints
            for command, target in (
                (grip, 1.0),
                (move, pick.grasp),
                (grip, 0.0),
                (move, pick.lift),
                (move, pick.grasp),
                (grip, 1.0),
                (move, frame.joints),
                (grip, 0.0),
            ):
                token.raise_if_cancelled()
                result = command(target, token=token)
                token.raise_if_cancelled()
                if not result.ok:
                    return result.to_dict()
        else:
            from galaxea_a1_runtime.apps.graspgenx.pick_motion import PickMotion
            from galaxea_a1_runtime.apps.graspgenx.pick_worker import execute_pick

            # The CLI holds owner.lock through stop_resident(). Keep it until disarm.
            with (self.config.spool / "owner.lock").open("a+") as owner:
                try:
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {
                        "ok": False,
                        "reason": "DRIVER_OWNERSHIP_CONFLICT",
                        "detail": "Another pick controller holds owner.lock",
                    }
                if (self.config.spool / "runtime_owner.json").exists():
                    return {
                        "ok": False,
                        "reason": "DRIVER_OWNERSHIP_CONFLICT",
                        "detail": "CLI resident driver ownership recorded in runtime_owner.json",
                    }
                motion = PickMotion(
                    self.config,
                    self.backend.system,
                    self.backend.ik_solver,
                    arm=self.backend.grasp_motion_client(token),
                    token=token,
                )
                if not execute_pick(motion, pick, before_arm=frame.check_fresh):
                    held = False
                    phases.remove("lift")
                    phases.remove("return")
        return {
            "ok": True,
            "executed": True,
            "backend": self.backend.name,
            "phases": phases,
            "grasp_held": held,
            "object_lift_verified": False,
        }
