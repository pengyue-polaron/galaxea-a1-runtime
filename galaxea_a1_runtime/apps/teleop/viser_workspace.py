"""HTTP workspace for Galaxea A1 powered by ``embodied_ops.workspace``."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from aiohttp import web
from embodied_ops.runtime import CameraFrame
from embodied_ops.workspace import (
    CameraDescriptor,
    CatalogTaskLibraryProvider,
    NoAuth,
    WorkspaceCapabilities,
    WorkspaceConfig,
    run_workspace,
)

from galaxea_a1_runtime.apps.pi05.kitchen_preview import camera_preview
from galaxea_a1_runtime.apps.teleop.collection_task import task_library
from galaxea_a1_runtime.apps.teleop.export_queue import export_overview
from galaxea_a1_runtime.apps.teleop.workflow_portal import (
    A1WorkflowProvider,
    read_leader_reset,
)
from galaxea_a1_runtime.configuration.paths import TELEOP_CONFIG
from galaxea_a1_runtime.teleop.config import load_teleop_config
from galaxea_a1_runtime.runtime.operator_session import (
    OperatorSessionClient,
    OperatorSessionUnavailable,
)

DEFAULT_A1_SKILL_SERVER_URL = os.environ.get(
    "A1_SKILL_SERVER_URL", "http://127.0.0.1:8780"
)
DEFAULT_EXTRA_STATIC_DIR = Path(__file__).resolve().with_name("web_assets")


class _A1TelemetryProvider:
    def __init__(self, telemetry, workflow_provider: A1WorkflowProvider) -> None:
        self._telemetry = telemetry
        self._workflow = workflow_provider

    def state(self) -> dict:
        return self._telemetry.status()

    def signals(self, after: int) -> dict:
        return self._telemetry.signal_samples(after)

    def devices(self) -> dict:
        return self._workflow.devices()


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


def serve_workspace(system, telemetry) -> None:
    cfg = system.observability
    repo_root = Path(__file__).resolve().parents[3]
    auth = NoAuth()
    workflow_provider = A1WorkflowProvider(system, repo_root=repo_root)

    def _extra_routes(app: web.Application, _active_auth) -> None:
        async def leader_reset(_request: web.Request) -> web.Response:
            try:
                positions = await asyncio.to_thread(read_leader_reset, repo_root)
            except (OSError, RuntimeError, ValueError):
                return web.json_response(
                    {"error": "Leader reset positions are unavailable."}, status=503
                )
            return web.json_response(
                {"positions": positions}, headers={"Cache-Control": "no-store"}
            )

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

        app.router.add_get("/api/leader/reset", leader_reset)
        app.router.add_get("/api/inference/cameras/{view}", inference_cameras)
        app.router.add_get("/api/reference-frame", reference_frame)

    workspace_cfg = WorkspaceConfig(
        capabilities=WorkspaceCapabilities(
            robot_id="galaxea_a1",
            title="Galaxea A1",
            auth_enabled=False,
            control_enabled=bool(system.operator_panel.control_enabled),
            features=(
                "collection",
                "collection_exports",
                "devices",
                "leader_joints",
                "inference",
                "inference_framing",
                "operations",
                "signals",
                "cameras",
                "skills",
                "twin_3d",
            ),
            cameras=(
                CameraDescriptor("front", "Agent View"),
                CameraDescriptor("wrist", "Wrist View"),
            ),
            viewer_3d="three_glb",
            model_asset_url="/extra/galaxea_a1.glb",
            default_tab="collection",
        ),
        bind=cfg.viser_bind,
        port=int(cfg.viser_port),
        extra_static_dir=DEFAULT_EXTRA_STATIC_DIR,
        mjpeg_fps=float(cfg.image_rate_hz),
        skill_server_url=DEFAULT_A1_SKILL_SERVER_URL,
    )

    def _read_exports() -> dict:
        config = load_teleop_config(repo_root / TELEOP_CONFIG, repo_root=repo_root)
        return export_overview(config)

    run_workspace(
        workspace_cfg,
        auth=auth,
        workflow=workflow_provider,
        telemetry=_A1TelemetryProvider(telemetry, workflow_provider),
        cameras=_A1CameraStreamProvider(telemetry),
        task_library=CatalogTaskLibraryProvider(
            task_library(repo_root),
            control_enabled=bool(system.operator_panel.control_enabled),
        ),
        twin=telemetry.twin,
        export_overview=_read_exports,
        extra_routes=_extra_routes,
        on_startup_message=f"A1 Workspace ready at http://{cfg.viser_bind}:{cfg.viser_port}",
    )
