"""Unified ROS-free Guarded Skill Service & HTTP Server for Galaxea A1.

Mirrors OpenArm's skill & MCP paradigm over ``embodied_ops.skills`` so VLM/LLM
agents, GraspGen pipelines, and evaluation harnesses control both OpenArm and
Galaxea A1 through the exact same HTTP and MCP contracts with zero ROS imports.
"""

from __future__ import annotations

import argparse
import base64
import math
import signal
import threading
import time
from pathlib import Path
from typing import Any

from embodied_ops.runtime import CameraFrame, CameraReader
from embodied_ops.skills import (
    CancellationToken,
    RouteBinding,
    SkillExecutionGate,
    SkillHttpServer,
    SkillRegistry,
    SkillSpec,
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

DEFAULT_A1_SKILL_HOST = "127.0.0.1"
DEFAULT_A1_SKILL_PORT = 8780


class _FreshCameraReader:
    """Enforces A1's configured ``max_age_s`` freshness bound on any ``CameraReader``."""

    def __init__(self, inner: CameraReader, *, max_age_s: float) -> None:
        self._inner = inner
        self._max_age_s = float(max_age_s)

    def camera_roles(self) -> tuple[str, ...]:
        return self._inner.camera_roles()

    def latest_jpeg(self, role: str) -> CameraFrame | None:
        frame = self._inner.latest_jpeg(role)
        if frame is None:
            return None
        age = time.monotonic() - float(frame.monotonic_s)
        if age < 0.0 or age > self._max_age_s:
            return None
        return frame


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
        self._last_action: dict[str, Any] = {"action": "idle", "ok": True}
        self._registry: SkillRegistry | None = None

    def close(self) -> None:
        self.gate.begin_close("service_close")
        self.gate.wait_until_idle(timeout_s=5.0)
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
    ) -> dict[str, Any]:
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
        if self._registry is not None:
            return self._registry
        reg = SkillRegistry(robot_id="galaxea_a1", gate=self.gate)
        pos_schema = {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
        }
        quat_schema = {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 4,
            "maxItems": 4,
        }

        reg.register(
            SkillSpec(
                name="get_state",
                description="Read Galaxea A1 6-DoF joint angles, TCP pose, normalized gripper state, and safety status.",
                access="read",
            ),
            lambda _a, _c: self.get_state(),
        )
        reg.register(
            SkillSpec(
                name="observe_scene",
                description="Observe Galaxea A1 state and optionally capture a JPEG snapshot from a ROS-free direct camera.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "camera": {"type": "string", "default": "front"},
                        "include_image_b64": {"type": "boolean", "default": False},
                    },
                },
                access="read",
            ),
            lambda a, _c: self.observe_scene(
                camera=str(a.get("camera", "front")),
                include_image_b64=bool(a.get("include_image_b64", False)),
            ),
        )
        reg.register(
            SkillSpec(
                name="plan_move_eef",
                description="Dry-run 6-DoF analytical LM IK with URDF FK verification without moving Galaxea A1.",
                input_schema={
                    "type": "object",
                    "required": ["position"],
                    "properties": {
                        "position": pos_schema,
                        "quat_wxyz": quat_schema,
                        "quat_xyzw": quat_schema,
                        "max_joint_delta_rad": {"type": "number"},
                    },
                },
                access="read",
            ),
            lambda a, _c: self.plan_move_eef(a),
        )
        reg.register(
            SkillSpec(
                name="move_eef",
                description="Solve verified 6-DoF IK and execute a guarded end-effector motion on Galaxea A1.",
                input_schema={
                    "type": "object",
                    "required": ["position"],
                    "properties": {
                        "position": pos_schema,
                        "quat_wxyz": quat_schema,
                        "quat_xyzw": quat_schema,
                        "speed_scale": {"type": "number", "default": 0.8},
                        "max_joint_delta_rad": {"type": "number"},
                    },
                },
                access="mutate",
            ),
            lambda a, c: self.move_eef(a, token=c.token),
        )
        reg.register(
            SkillSpec(
                name="move_joints",
                description="Execute a guarded 6-DoF joint-space move on Galaxea A1 (radians or degrees).",
                input_schema={
                    "type": "object",
                    "properties": {
                        "q_rad": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 6,
                            "maxItems": 6,
                        },
                        "q_deg": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 6,
                            "maxItems": 6,
                        },
                        "speed_scale": {"type": "number", "default": 0.8},
                    },
                },
                access="mutate",
            ),
            lambda a, c: self.move_joints(a, token=c.token),
        )
        reg.register(
            SkillSpec(
                name="set_gripper",
                description="Set Galaxea A1 gripper open fraction in [0.0, 1.0].",
                input_schema={
                    "type": "object",
                    "required": ["open_frac"],
                    "properties": {"open_frac": {"type": "number"}},
                },
                access="mutate",
            ),
            lambda a, c: self.set_gripper(a, token=c.token),
        )
        reg.register(
            SkillSpec(
                name="go_ready",
                description="Move Galaxea A1 to its tracked ready hover pose with open gripper.",
                input_schema={
                    "type": "object",
                    "properties": {"speed_scale": {"type": "number", "default": 0.8}},
                },
                access="mutate",
            ),
            lambda a, c: self.go_ready(
                speed_scale=float(a.get("speed_scale", 0.8)), token=c.token
            ),
        )
        reg.register(
            SkillSpec(
                name="go_park",
                description="Return Galaxea A1 to its tracked park pose with closed gripper.",
                input_schema={
                    "type": "object",
                    "properties": {"speed_scale": {"type": "number", "default": 0.6}},
                },
                access="mutate",
            ),
            lambda a, c: self.go_park(
                speed_scale=float(a.get("speed_scale", 0.6)), token=c.token
            ),
        )
        reg.register(
            SkillSpec(
                name="stop",
                description="Immediately cancel any executing Galaxea A1 skill.",
                access="control",
            ),
            lambda a, _c: self.stop(str(a.get("reason", "stop_requested"))),
        )
        self._registry = reg
        return reg


def build_a1_skill_service(
    backend_name: str = "dryrun",
    *,
    system_config: SystemConfig | Path = SYSTEM_CONFIG,
    camera_reader: CameraReader | None = None,
    camera_preview_url: str | None = None,
    direct_cameras: bool = False,
    endpoint: str | None = None,
) -> A1SkillService:
    """Construct ``A1SkillService`` for ``dryrun`` or ``real`` without importing ROS.

    Camera observation precedence:
    1. Explicit ``camera_reader`` if provided.
    2. ``direct_cameras=True`` -> starts opt-in ROS-free ``DirectCameraService``
       (exclusive device owner; do not combine with the ROS 2 camera container).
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
            resolved_reader = _FreshCameraReader(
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
    routes = (
        RouteBinding("GET", "/api/state", "get_state"),
        RouteBinding(
            "GET",
            "/api/scene",
            "observe_scene",
            arg_builder=lambda _b, qs: {
                "camera": qs.get("camera", ["front"])[0],
                "include_image_b64": qs.get("include_image", ["0"])[0]
                in ("1", "true", "yes"),
            },
        ),
        RouteBinding("POST", "/api/plan/move_eef", "plan_move_eef"),
        RouteBinding("POST", "/api/skill/move_eef", "move_eef"),
        RouteBinding("POST", "/api/skill/move_joints", "move_joints"),
        RouteBinding("POST", "/api/skill/gripper", "set_gripper"),
        RouteBinding("POST", "/api/skill/ready", "go_ready"),
        RouteBinding("POST", "/api/skill/park", "go_park"),
        RouteBinding("POST", "/api/skill/stop", "stop"),
    )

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
        routes=routes,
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
    server: SkillHttpServer | None = None
    prev_term = signal.getsignal(signal.SIGTERM)
    installed_sigterm = False
    try:
        server = create_a1_skill_http_server(service, host=host, port=port)
        print(
            f"[PASS] Galaxea A1 Skill Server ready (backend={backend}) -> http://{host}:{port}",
            flush=True,
        )

        def _on_term(_signum: int, _frame: Any) -> None:
            service.stop("sigterm")
            if server is not None:
                server.request_stop()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, _on_term)
            installed_sigterm = True
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, prev_term)
        try:
            if server is not None:
                server.close(timeout_s=5.0)
        finally:
            service.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Galaxea A1 unified HTTP Skill Server (ROS-free)"
    )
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
        help="Opt-in ROS-free DirectCameraService (do not run with ROS 2 cameras)",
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
