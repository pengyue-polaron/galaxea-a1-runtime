"""Expose the existing local workflow owner through the authenticated workspace."""

from __future__ import annotations

import asyncio
from http import HTTPStatus

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from galaxea_a1_runtime.apps.teleop.web_auth import require_origin
from galaxea_a1_runtime.runtime.operator_session import (
    OperatorSessionClient,
    OperatorSessionUnavailable,
)

_WORKFLOW_TIMEOUT_S = 10


def add_workflow_routes(app, system) -> None:
    origin = f"http://{system.operator_panel.bind}:{system.operator_panel.port}"
    client = OperatorSessionClient(timeout_s=_WORKFLOW_TIMEOUT_S)

    async def collect(request):
        require_origin(request)
        if not system.operator_panel.control_enabled:
            raise web.HTTPForbidden(text="Collection controls are disabled")
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        try:
            values = await request.json()
            if (
                not isinstance(values, dict)
                or set(values) != {"config", "experiment", "task"}
                or any(
                    not isinstance(value, str) or not value.strip()
                    for value in values.values()
                )
            ):
                raise ValueError(
                    "Select a config and enter an experiment and task prompt."
                )
            await asyncio.to_thread(client.start, "collect", values)
        except (OperatorSessionUnavailable, RuntimeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"accepted": True})

    async def panel(request):
        path = "/" if request.path == "/operations" else request.path
        headers = {}
        body = None
        if request.method == "POST":
            require_origin(request)
            if not system.operator_panel.control_enabled:
                raise web.HTTPForbidden(text="Workflow controls are disabled")
            if request.content_type != "application/json":
                raise web.HTTPUnsupportedMediaType()
            body = await request.read()
            headers = {
                "Content-Type": "application/json",
                "X-Operator-Panel-Token": request.headers.get(
                    "X-Operator-Panel-Token", ""
                ),
            }
        async with ClientSession(
            timeout=ClientTimeout(total=_WORKFLOW_TIMEOUT_S)
        ) as http:
            try:
                async with http.request(
                    request.method,
                    origin + path,
                    data=body,
                    headers=headers,
                    allow_redirects=False,
                ) as response:
                    if path == "/api/catalog" and response.status == HTTPStatus.OK:
                        catalog = await response.json()
                        for camera in catalog.get("cameras", []):
                            camera["url"] = (
                                "/camera/front"
                                if camera["id"] == "agent"
                                else "/camera/wrist"
                            )
                        return web.json_response(
                            catalog, headers={"Cache-Control": "no-store"}
                        )
                    forwarded = {
                        key: response.headers[key]
                        for key in (
                            "Content-Type",
                            "Content-Security-Policy",
                            "X-Frame-Options",
                        )
                        if key in response.headers
                    }
                    forwarded["Cache-Control"] = "no-store"
                    return web.Response(
                        body=await response.read(),
                        status=response.status,
                        headers=forwarded,
                    )
            except (ClientError, TimeoutError):
                return web.json_response(
                    {"error": "Local Operator Session is unavailable."}, status=503
                )

    app.router.add_post("/api/collect", collect)
    for path in (
        "/operations",
        "/panel.css",
        "/panel.js",
        "/assets/{asset:.*}",
        "/api/catalog",
        "/api/status",
        "/api/camera-health",
    ):
        app.router.add_get(path, panel)
    for path in ("/api/start", "/api/input", "/api/stop"):
        app.router.add_post(path, panel)
