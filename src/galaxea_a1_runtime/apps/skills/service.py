"""Unified Guarded Skill Service & HTTP Server for Galaxea A1.

Mirrors OpenArm's skill & MCP paradigm over ``embodied_ops.skills`` so VLM/LLM
agents, GraspGen pipelines, and evaluation harnesses control both OpenArm and
Galaxea A1 through the same HTTP and MCP contracts.
"""

from __future__ import annotations

import argparse
import base64
import math
from pathlib import Path
from typing import Any

from embodied_ops.runtime import CameraReader, FreshCameraReader
from embodied_ops.skills import (
    CancellationToken,
    SkillExecutionGate,
    SkillHttpServer,
    SkillRegistry,
    run_skill_http_server,
)

from galaxea_a1_runtime.backend import (
    A1_ARM_ID,
    DEFAULT_PARK_POSE_RAD,
    DEFAULT_READY_POSE_RAD,
    A1Backend,
    DryRunA1Backend,
    RealA1Backend,
    wxyz_to_xyzw,
)
from galaxea_a1_runtime.configuration.paths import SYSTEM_CONFIG
from galaxea_a1_runtime.configuration.system import SystemConfig, load_system_config

from .grasp import A1Grasps
from .registry import a1_http_routes, build_a1_skill_registry

DEFAULT_A1_SKILL_HOST = "127.0.0.1"
DEFAULT_A1_SKILL_PORT = 8780


class A1SkillService:
    """Thread-safe guarded manipulation skill executor for Galaxea A1."""

    def __init__(
        self,
        backend: A1Backend,
        *,
        camera_reader: CameraReader | None = None,
        owned_camera_service: Any | None = None,
        ready_pose_rad: tuple[float, ...] = DEFAULT_READY_POSE_RAD,
        park_pose_rad: tuple[float, ...] = DEFAULT_PARK_POSE_RAD,
    ) -> None:
        self.backend = backend
        self.camera_reader = camera_reader
        self._owned_camera_service = owned_camera_service
        self.ready_pose_rad = ready_pose_rad
        self.park_pose_rad = park_pose_rad
        self.gate = SkillExecutionGate()
        self.grasps = A1Grasps(backend, self.gate)
        self._last_action: dict[str, Any] = {"action": "idle", "ok": True}
        self._registry: SkillRegistry | None = None

    def close(self) -> None:
        self.gate.begin_close("service_close")
        self.gate.wait_until_idle()
        backend_err: BaseException | None = None
        try:
            self.backend.close()
        except BaseException as exc:
            backend_err = exc
        cam_closed = True
        if self._owned_camera_service is not None:
            cam_closed = bool(self._owned_camera_service.close())
        if backend_err is not None:
            raise backend_err
        if not cam_closed:
            raise RuntimeError(
                "DirectCameraService worker threads did not stop cleanly"
            )

    def stop(self, reason: str = "stop_requested") -> dict[str, Any]:
        outcome = self.gate.cancel_active(reason)
        return {
            "ok": True,
            "reason": "STOP_SIGNALLED",
            "busy": outcome.was_active,
            **outcome.to_dict(),
        }

    def get_state(self) -> dict[str, Any]:
        snap = self.backend.snapshot()
        specs = self.backend.arm_specs()
        return {
            "ok": True,
            "robot_id": snap.robot_id,
            "backend": snap.mode,
            "live": snap.live,
            "busy": self.gate.is_busy,
            "arm_specs": [s.to_dict() for s in specs],
            "snapshot": snap.to_dict(),
            "arm": snap.arm(A1_ARM_ID).to_dict(),
            "last_action": dict(self._last_action),
        }

    def observe_scene(
        self,
        *,
        camera: str = "front",
        include_image_b64: bool = False,
        for_grasp: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(for_grasp, bool):
            raise ValueError("for_grasp must be a boolean")
        if for_grasp:
            if camera != "front":
                raise ValueError("Grasp capture requires the front camera")
            return self._grasp_call("observe_scene", self.grasps.observe)
        state = self.get_state()
        frame = (
            self.camera_reader.latest_jpeg(camera)
            if self.camera_reader is not None
            else None
        )
        payload: dict[str, Any] = {
            "ok": True,
            "camera": camera,
            "available_cameras": (
                list(self.camera_reader.camera_roles())
                if self.camera_reader is not None
                else []
            ),
            "image_available": frame is not None,
            "image_bytes": 0 if frame is None else len(frame.jpeg_bytes),
            "robot_state": state,
        }
        if frame is not None:
            payload["frame_seq"] = frame.seq
            payload["frame_monotonic_s"] = round(frame.monotonic_s, 6)
            if include_image_b64:
                payload["image_jpeg_b64"] = base64.b64encode(frame.jpeg_bytes).decode(
                    "ascii"
                )
        return payload

    def grasp_health(self) -> dict[str, Any]:
        return self.grasps.health(direct_camera=self._owned_camera_service is not None)

    def _grasp_call(self, name, fn, *, token=None, **params):
        # Serialize the frame/plan pair with motion, even for read-only CUDA work.
        def run(active):
            active.raise_if_cancelled()
            health = self.grasp_health()
            if not health["ready"]:
                return health
            result = fn(active, **params)
            active.raise_if_cancelled()
            if name == "execute_grasp":
                self._last_action = {"action": name, **result}
            return result

        return self._run_exclusive(name, run, token=token)

    def grasp_infer(self, *, frame_id, bbox_xyxy, topk):
        return self._grasp_call(
            "grasp_infer",
            self.grasps.infer,
            frame_id=frame_id,
            bbox_xyxy=bbox_xyxy,
            topk=topk,
        )

    def plan_grasp(self, *, frame_id, bbox_xyxy):
        return self._grasp_call(
            "plan_grasp", self.grasps.plan, frame_id=frame_id, bbox_xyxy=bbox_xyxy
        )

    def execute_grasp(self, *, plan_id, token: CancellationToken | None = None):
        return self._grasp_call(
            "execute_grasp", self.grasps.execute, plan_id=plan_id, token=token
        )

    def plan_move_eef(self, params: dict[str, Any]) -> dict[str, Any]:
        pos = params["position"]
        if not isinstance(pos, (list, tuple)) or len(pos) != 3:
            raise ValueError("position must be a 3-element [x, y, z] list in meters")
        snap = self.backend.snapshot()
        arm = snap.arm(A1_ARM_ID)
        if "quat_wxyz" in params and params["quat_wxyz"] is not None:
            quat_xyzw = wxyz_to_xyzw(params["quat_wxyz"])
        elif "quat_xyzw" in params and params["quat_xyzw"] is not None:
            q_in = params["quat_xyzw"]
            if len(q_in) != 4:
                raise ValueError("quat_xyzw must have 4 elements")
            quat_xyzw = tuple(float(v) for v in q_in)
        elif arm.tcp_quat_wxyz is not None:
            quat_xyzw = wxyz_to_xyzw(arm.tcp_quat_wxyz)
        else:
            quat_xyzw = (0.0, 0.0, 0.0, 1.0)

        max_delta = params.get("max_joint_delta_rad")
        sol = self.backend.ik_solver.solve(
            arm.q_rad,
            [float(v) for v in pos],
            quat_xyzw,
            max_joint_delta_rad=None if max_delta is None else float(max_delta),
        )
        return {
            "ok": True,
            "reason": "OK",
            "ik_backend": sol.backend,
            "target_q_rad": [round(float(v), 6) for v in sol.joint_positions],
            "position_error_m": round(float(sol.position_error_m), 6),
            "orientation_error_rad": round(float(sol.orientation_error_rad), 6),
            "max_joint_delta_rad": round(float(sol.max_joint_delta_rad), 6),
            "solve_time_s": round(float(sol.solve_time_s), 5),
        }

    def _run_exclusive(
        self,
        action_name: str,
        fn: Any,
        *,
        token: CancellationToken | None = None,
    ) -> dict[str, Any]:
        return self.gate.run_exclusive(action_name, fn, token=token)

    def move_eef(
        self, params: dict[str, Any], *, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        def _do(tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            plan = self.plan_move_eef(params)
            if not plan.get("ok"):
                return {**plan, "executed": False}
            res = self.backend.move_joints(
                plan["target_q_rad"],
                speed_scale=float(params.get("speed_scale", 0.8)),
                token=tok,
            )
            self._last_action = {
                "action": "move_eef",
                "ok": res.ok,
                "reason": res.reason,
            }
            return {
                **res.to_dict(),
                "action": "move_eef",
                "plan": plan,
                "state": self.get_state(),
            }

        return self._run_exclusive("move_eef", _do, token=token)

    def move_joints(
        self, params: dict[str, Any], *, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        if "q_rad" in params and params["q_rad"] is not None:
            q_goal = [float(v) for v in params["q_rad"]]
        elif "q_deg" in params and params["q_deg"] is not None:
            q_goal = [math.radians(float(v)) for v in params["q_deg"]]
        else:
            raise ValueError("move_joints requires 'q_rad' or 'q_deg' (6 values)")

        def _do(tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            res = self.backend.move_joints(
                q_goal,
                speed_scale=float(params.get("speed_scale", 0.8)),
                token=tok,
            )
            self._last_action = {
                "action": "move_joints",
                "ok": res.ok,
                "reason": res.reason,
            }
            return {**res.to_dict(), "action": "move_joints", "state": self.get_state()}

        return self._run_exclusive("move_joints", _do, token=token)

    def set_gripper(
        self, params: dict[str, Any], *, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        if "open_frac" not in params or params["open_frac"] is None:
            raise ValueError("set_gripper requires 'open_frac' within [0, 1]")
        open_frac = float(params["open_frac"])

        def _do(tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            res = self.backend.set_gripper(open_frac, token=tok)
            self._last_action = {
                "action": "set_gripper",
                "ok": res.ok,
                "reason": res.reason,
            }
            return {**res.to_dict(), "action": "set_gripper", "state": self.get_state()}

        return self._run_exclusive("set_gripper", _do, token=token)

    def go_ready(
        self, *, speed_scale: float = 0.8, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        def _do(tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            res = self.backend.move_joints(
                self.ready_pose_rad,
                gripper_open_fraction=1.0,
                speed_scale=speed_scale,
                token=tok,
            )
            self._last_action = {
                "action": "go_ready",
                "ok": res.ok,
                "reason": res.reason,
            }
            return {**res.to_dict(), "action": "go_ready", "state": self.get_state()}

        return self._run_exclusive("go_ready", _do, token=token)

    def go_park(
        self, *, speed_scale: float = 0.6, token: CancellationToken | None = None
    ) -> dict[str, Any]:
        def _do(tok: CancellationToken) -> dict[str, Any]:
            tok.raise_if_cancelled()
            res = self.backend.move_joints(
                self.park_pose_rad,
                gripper_open_fraction=0.0,
                speed_scale=speed_scale,
                token=tok,
            )
            self._last_action = {
                "action": "go_park",
                "ok": res.ok,
                "reason": res.reason,
            }
            return {**res.to_dict(), "action": "go_park", "state": self.get_state()}

        return self._run_exclusive("go_park", _do, token=token)

    def build_registry(self) -> SkillRegistry:
        """Build (and cache) the single-source ``embodied_ops.skills.SkillRegistry``."""
        if self._registry is None:
            self._registry = build_a1_skill_registry(self)
        return self._registry


def build_a1_skill_service(
    backend_name: str = "dryrun",
    *,
    system_config: SystemConfig | Path = SYSTEM_CONFIG,
    camera_reader: CameraReader | None = None,
    camera_preview_url: str | None = None,
    direct_cameras: bool = False,
    endpoint: str | None = None,
) -> A1SkillService:
    """Construct ``A1SkillService`` for ``dryrun`` or ``real``.

    Camera observation precedence:
    1. Explicit ``camera_reader`` if provided.
    2. ``direct_cameras=True`` -> starts opt-in ``DirectCameraService``
       (exclusive device owner, available while the host camera daemon is stopped).
    3. ``camera_preview_url`` (or live ``real`` backend default from
       ``system.web_preview``, typically ``http://127.0.0.1:8088``, when neither
       ``camera_reader`` nor ``direct_cameras`` is set) -> read-only
       ``HttpCameraReader`` wrapped with ``system.cameras.max_age_s`` freshness
       checks, without opening camera devices.
    """
    if camera_reader is not None and (direct_cameras or camera_preview_url):
        raise ValueError(
            "Provide at most one of camera_reader, camera_preview_url, or direct_cameras"
        )
    if direct_cameras and camera_preview_url:
        raise ValueError("Cannot enable both direct_cameras and camera_preview_url")

    system = (
        system_config
        if isinstance(system_config, SystemConfig)
        else load_system_config(system_config)
    )
    if backend_name == "dryrun":
        backend: A1Backend = DryRunA1Backend(system)
    elif backend_name == "real":
        backend = RealA1Backend(system, endpoint=endpoint)
    else:
        raise ValueError(
            f"Unknown backend {backend_name!r}; expected 'dryrun' or 'real'"
        )

    owned_cam = None
    resolved_reader = camera_reader
    try:
        if resolved_reader is None and direct_cameras:
            from galaxea_a1_runtime.hardware.direct_cameras import DirectCameraService

            owned_cam = DirectCameraService(system)
            owned_cam.start()
            resolved_reader = owned_cam
        elif resolved_reader is None and (camera_preview_url or backend_name == "real"):
            from galaxea_a1_runtime.hardware.direct_cameras import (
                default_a1_camera_preview_url,
                make_a1_http_camera_reader,
            )

            preview_url = camera_preview_url or default_a1_camera_preview_url(system)
            resolved_reader = FreshCameraReader(
                make_a1_http_camera_reader(preview_url),
                max_age_s=float(system.cameras.max_age_s),
            )
    except BaseException:
        backend.close()
        if owned_cam is not None:
            owned_cam.close()
        raise

    return A1SkillService(
        backend,
        camera_reader=resolved_reader,
        owned_camera_service=owned_cam,
    )


def create_a1_skill_http_server(
    service: A1SkillService,
    *,
    host: str = DEFAULT_A1_SKILL_HOST,
    port: int = DEFAULT_A1_SKILL_PORT,
) -> SkillHttpServer:
    """Create unified ``embodied_ops.skills.SkillHttpServer`` for Galaxea A1."""
    registry = service.build_registry()

    def _health() -> dict[str, Any]:
        snap = service.backend.snapshot()
        return {
            "ok": True,
            "robot_id": snap.robot_id,
            "backend": snap.mode,
            "live": snap.live,
            "gate": service.gate.snapshot(),
        }

    return SkillHttpServer(
        registry,
        host=host,
        port=port,
        routes=a1_http_routes(),
        health_provider=_health,
        camera_reader=lambda: service.camera_reader,
    )


def serve_a1_skill_server(
    *,
    backend: str = "dryrun",
    host: str = DEFAULT_A1_SKILL_HOST,
    port: int = DEFAULT_A1_SKILL_PORT,
    system_config: Path = SYSTEM_CONFIG,
    camera_preview_url: str | None = None,
    direct_cameras: bool = False,
) -> int:
    service = build_a1_skill_service(
        backend,
        system_config=system_config,
        camera_preview_url=camera_preview_url,
        direct_cameras=direct_cameras,
    )
    return run_skill_http_server(
        lambda: create_a1_skill_http_server(service, host=host, port=port),
        on_stop=service.stop,
        on_close=service.close,
        ready_message=f"[PASS] Galaxea A1 Skill Server ready (backend={backend}) -> http://{host}:{port}",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Galaxea A1 unified HTTP Skill Server")
    parser.add_argument("--backend", default="dryrun", choices=("dryrun", "real"))
    parser.add_argument("--host", default=DEFAULT_A1_SKILL_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_A1_SKILL_PORT)
    parser.add_argument("--system-config", type=Path, default=SYSTEM_CONFIG)
    parser.add_argument(
        "--camera-preview-url",
        default=None,
        help="Read-only HTTP camera preview URL (default for real: system.web_preview, e.g. http://127.0.0.1:8088)",
    )
    parser.add_argument(
        "--direct-cameras",
        action="store_true",
        help="Use exclusive SDK capture while the host camera daemon is stopped",
    )
    args = parser.parse_args(argv)
    return serve_a1_skill_server(
        backend=args.backend,
        host=args.host,
        port=args.port,
        system_config=args.system_config,
        camera_preview_url=args.camera_preview_url,
        direct_cameras=args.direct_cameras,
    )


if __name__ == "__main__":
    raise SystemExit(main())
