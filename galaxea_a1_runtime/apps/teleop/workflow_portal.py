"""Run workspace actions through the sole local workflow supervisor."""

from __future__ import annotations

import asyncio

from aiohttp import web

from galaxea_a1_runtime.apps.teleop.web_auth import require_origin
from galaxea_a1_runtime.runtime.operator_session import (
    OperatorSessionClient,
    OperatorSessionUnavailable,
)

_WORKFLOW_TIMEOUT_S = 10


def add_workflow_routes(app, system) -> None:
    client = OperatorSessionClient(timeout_s=_WORKFLOW_TIMEOUT_S)

    async def read(request):
        callback = client.catalog if request.path == "/api/catalog" else client.status
        try:
            payload = await asyncio.to_thread(callback)
        except (OperatorSessionUnavailable, RuntimeError, ValueError):
            return web.json_response(
                {"error": "Local Operator Session is unavailable."}, status=503
            )
        if request.path == "/api/status":
            payload.pop("command", None)
            payload["control_enabled"] = system.operator_panel.control_enabled
        return web.json_response(payload, headers={"Cache-Control": "no-store"})

    async def write(request):
        require_origin(request)
        if not system.operator_panel.control_enabled:
            raise web.HTTPForbidden(text="Workflow controls are disabled")
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        try:
            values = await request.json()
            if not isinstance(values, dict):
                raise ValueError("Expected a workflow object.")
            match request.path:
                case "/api/collect":
                    if set(values) != {"config", "experiment", "task"}:
                        raise ValueError("Select a config, experiment and task prompt.")
                    await asyncio.to_thread(client.start, "collect", values)
                case "/api/start":
                    if set(values) != {"workflow", "values"}:
                        raise ValueError("Select a workflow and its values.")
                    await asyncio.to_thread(
                        client.start, values["workflow"], values["values"]
                    )
                case "/api/input":
                    if set(values) != {"action", "run_id", "input_revision"}:
                        raise ValueError(
                            "Workflow input requires the displayed run and revision."
                        )
                    await asyncio.to_thread(client.input, **values)
                case "/api/stop":
                    if set(values) != {"run_id"}:
                        raise ValueError("Select the active workflow to stop.")
                    await asyncio.to_thread(client.stop, **values)
        except (OperatorSessionUnavailable, RuntimeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"accepted": True})

    for path in ("/api/catalog", "/api/status"):
        app.router.add_get(path, read)
    for path in ("/api/collect", "/api/start", "/api/input", "/api/stop"):
        app.router.add_post(path, write)
