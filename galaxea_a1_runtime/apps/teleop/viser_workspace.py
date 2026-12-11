"""HTTP workspace for Galaxea A1 powered by ``embodied_ops.workspace``."""

from __future__ import annotations

import asyncio
import os
from importlib.metadata import version
from pathlib import Path

from aiohttp import web
from embodied_ops.runtime import CameraFrame
from embodied_ops.workspace import (
    CameraDescriptor,
    PasswordCookieAuth,
    WorkspaceCapabilities,
    WorkspaceConfig,
    require_same_origin,
    run_workspace,
)

from galaxea_a1_runtime.apps.pi05.kitchen_preview import camera_preview
from galaxea_a1_runtime.apps.teleop.workflow_portal import add_workflow_routes
from galaxea_a1_runtime.runtime.operator_session import (
    OperatorSessionClient,
    OperatorSessionUnavailable,
)
from galaxea_a1_runtime.runtime.web_access import WEB_MOUNT

DEFAULT_A1_SKILL_SERVER_URL = os.environ.get(
    "A1_SKILL_SERVER_URL", "http://127.0.0.1:8780"
)


class _A1TelemetryProvider:
    def __init__(self, telemetry) -> None:
        self._telemetry = telemetry

    def state(self) -> dict:
        return self._telemetry.status()

    def signals(self, after: int) -> dict:
        return self._telemetry.signal_samples(after)


class _A1CameraStreamProvider:
    def __init__(self, telemetry) -> None:
        self._telemetry = telemetry

    def roles(self) -> tuple[str, ...]:
        return ("front", "wrist")

    def latest_frame(self, role: str, now_s: float) -> CameraFrame | None:
        current = self._telemetry.current_frame(role, now_s)
        if current is None:
            return None
        seq, jpeg = current
        return CameraFrame(role=role, jpeg_bytes=jpeg, seq=int(seq), monotonic_s=now_s)


def serve_workspace(system, telemetry, collection, model_port: int) -> None:
    cfg = system.observability
    repo_root = Path(__file__).resolve().parents[3]
    auth = PasswordCookieAuth(
        WEB_MOUNT,
        cookie_name="a1-workspace",
        workspace_label="A1 workspace",
    )

    def _extra_routes(app: web.Application, _active_auth) -> None:
        add_workflow_routes(app, system, repo_root=repo_root)

        async def action(request: web.Request) -> web.Response:
            require_same_origin(request, strict=True)
            if request.content_type != "application/json":
                raise web.HTTPUnsupportedMediaType()
            try:
                payload = await request.json()
                if not isinstance(payload, dict) or set(payload) != {
                    "action",
                    "run_id",
                    "revision",
                }:
                    raise ValueError("Expected action, run_id and revision")
                name, run_id, revision = (
                    payload["action"],
                    payload["run_id"],
                    payload["revision"],
                )
                if (
                    not isinstance(name, str)
                    or not isinstance(run_id, str)
                    or not run_id
                ):
                    raise ValueError("Invalid action or run id")
                if type(revision) is not int or revision < 0:
                    raise ValueError("Invalid input revision")
                await asyncio.to_thread(collection.perform, name, run_id, revision)
            except (OperatorSessionUnavailable, RuntimeError, ValueError) as exc:
                return web.json_response({"error": str(exc)}, status=409)
            return web.json_response({"accepted": True})

        async def inference_cameras(request: web.Request) -> web.Response:
            view = request.match_info["view"]
            if view not in {"raw", "dataset", "model"}:
                raise web.HTTPNotFound()
            try:
                frames = await asyncio.to_thread(camera_preview, system, view)
            except (OSError, RuntimeError, ValueError):
                return web.json_response(
                    {"error": "Kitchen camera preview is unavailable."}, status=503
                )
            return web.json_response(frames, headers={"Cache-Control": "no-store"})

        async def reference_frame(request: web.Request) -> web.Response:
            query = request.query
            try:
                dataset = query.get("dataset")
                episode = int(query["episode"]) if "episode" in query else None
                frame = int(query["frame"]) if "frame" in query else None
                client = OperatorSessionClient(timeout_s=6)
                payload = await asyncio.to_thread(
                    client.reference, dataset, episode, frame
                )
            except OperatorSessionUnavailable:
                return web.json_response(
                    {"error": "Reference frames are unavailable."}, status=503
                )
            except (RuntimeError, ValueError) as exc:
                return web.json_response({"error": str(exc)}, status=400)
            return web.json_response(payload, headers={"Cache-Control": "no-store"})

        app.router.add_post("/api/action", action)
        app.router.add_get("/api/inference/cameras/{view}", inference_cameras)
        app.router.add_get("/api/reference-frame", reference_frame)

    workspace_cfg = WorkspaceConfig(
        capabilities=WorkspaceCapabilities(
            robot_id="galaxea_a1",
            title="Galaxea A1",
            subtitle="Teleop & Inference",
            auth_enabled=True,
            control_enabled=bool(system.operator_panel.control_enabled),
            features=(
                "collection",
                "devices",
                "leader_joints",
                "inference",
                "operations",
                "signals",
                "cameras",
                "skills",
            ),
            cameras=(
                CameraDescriptor("front", "Agent View"),
                CameraDescriptor("wrist", "Wrist View"),
            ),
            viewer_3d="viser",
            default_tab="overview",
        ),
        bind=cfg.viser_bind,
        port=int(cfg.viser_port),
        mjpeg_fps=float(cfg.image_rate_hz),
        skill_server_url=DEFAULT_A1_SKILL_SERVER_URL,
        viser_url=f"http://127.0.0.1:{model_port}",
        viser_protocol=f"viser-v{version('viser')}",
    )

    run_workspace(
        workspace_cfg,
        auth=auth,
        telemetry=_A1TelemetryProvider(telemetry),
        cameras=_A1CameraStreamProvider(telemetry),
        extra_routes=_extra_routes,
        on_startup_message=f"A1 Workspace (unified embodied_ops.workspace) ready at http://{cfg.viser_bind}:{cfg.viser_port}",
    )
