"""HTTP workspace for read-only Teleop telemetry, Viser, and collection actions."""

from __future__ import annotations

import asyncio
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web

from galaxea_a1_runtime.apps.pi05.kitchen_preview import camera_preview
from galaxea_a1_runtime.runtime.web_access import WEB_MOUNT
from galaxea_a1_runtime.apps.teleop.web_auth import WorkspaceAuth, require_origin
from galaxea_a1_runtime.apps.teleop.workflow_portal import add_workflow_routes
from galaxea_a1_runtime.runtime.operator_session import (
    OperatorSessionClient,
    OperatorSessionUnavailable,
)

_ASSETS = Path(__file__).with_name("viser_assets")
_BUILD = _ASSETS / "dist"
_MODEL_MESSAGE_BYTES = 64 * 1024 * 1024


def serve_workspace(system, telemetry, collection, model_port: int) -> None:
    cfg = system.observability
    model = f"http://127.0.0.1:{model_port}"
    model_protocol = f"viser-v{version('viser')}"
    index = _BUILD / "index.html"
    if not index.is_file() or not (_BUILD / "assets").is_dir():
        raise RuntimeError("A1 web workspace has not been built. Run just web-build.")
    auth = WorkspaceAuth(WEB_MOUNT)
    app = web.Application(client_max_size=16 * 1024, middlewares=[auth.protect])

    async def announce(_app):
        print(
            f"A1 Teleop Viser ready at http://{cfg.viser_bind}:{cfg.viser_port}",
            flush=True,
        )

    async def page(_request):
        return web.FileResponse(index, headers={"Cache-Control": "no-store"})

    async def state(_request):
        return web.json_response(
            telemetry.status(), headers={"Cache-Control": "no-store"}
        )

    async def signals(request):
        try:
            after = int(request.query.get("after", "0"))
            if after < 0:
                raise ValueError
        except ValueError as exc:
            raise web.HTTPBadRequest(text="Invalid sample cursor") from exc
        return web.json_response(
            telemetry.signal_samples(after), headers={"Cache-Control": "no-store"}
        )

    async def action(request):
        require_origin(request)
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
            if not isinstance(name, str) or not isinstance(run_id, str) or not run_id:
                raise ValueError("Invalid action or run id")
            if type(revision) is not int or revision < 0:
                raise ValueError("Invalid input revision")
            await asyncio.to_thread(collection.perform, name, run_id, revision)
        except (OperatorSessionUnavailable, RuntimeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"accepted": True})

    async def camera(request):
        name = request.match_info["camera"]
        if name not in {"front", "wrist"}:
            raise web.HTTPNotFound()
        stream = web.StreamResponse(
            headers={
                "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                "Cache-Control": "no-store",
            }
        )
        await stream.prepare(request)
        last = None
        try:
            while (
                request.transport is not None
                and not request.transport.is_closing()
                and auth.authenticated(request)
            ):
                current = telemetry.current_frame(name, monotonic())
                if current is not None and current[0] != last:
                    last, jpeg = current
                    length = f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    await stream.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + length
                        + jpeg
                        + b"\r\n"
                    )
                await asyncio.sleep(1 / cfg.image_rate_hz)
        except ConnectionResetError:
            pass
        return stream

    async def inference_cameras(request):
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

    async def reference_frame(request):
        query = request.query
        try:
            dataset = query.get("dataset")
            episode = int(query["episode"]) if "episode" in query else None
            frame = int(query["frame"]) if "frame" in query else None
            client = OperatorSessionClient(timeout_s=6)
            payload = await asyncio.to_thread(client.reference, dataset, episode, frame)
        except OperatorSessionUnavailable:
            return web.json_response(
                {"error": "Reference frames are unavailable."}, status=503
            )
        except (RuntimeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(payload, headers={"Cache-Control": "no-store"})

    async def model_page(_request):
        async with ClientSession(timeout=ClientTimeout(total=3)) as client:
            try:
                async with client.get(model) as response:
                    response.raise_for_status()
                    return web.Response(
                        body=await response.read(), content_type="text/html"
                    )
            except (ClientError, TimeoutError) as exc:
                raise web.HTTPBadGateway(text="Viser model unavailable") from exc

    async def model_socket(request):
        require_origin(request)
        async with ClientSession() as client:
            async with client.ws_connect(
                f"{model}/",
                protocols=(model_protocol,),
                max_msg_size=_MODEL_MESSAGE_BYTES,
            ) as source:
                browser = web.WebSocketResponse(
                    protocols=(model_protocol,), max_msg_size=_MODEL_MESSAGE_BYTES
                )
                await browser.prepare(request)
                tasks = (
                    asyncio.create_task(_relay_socket(browser, source)),
                    asyncio.create_task(_relay_socket(source, browser)),
                    asyncio.create_task(_watch_session(auth, request)),
                )
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    await browser.close()
                return browser

    app.on_startup.append(announce)
    app.router.add_get("/", page)
    app.router.add_get("/health", _health)
    app.router.add_get("/favicon.ico", _favicon)
    app.router.add_get("/login", auth.login_page(page))
    app.router.add_post("/login", auth.login)
    app.router.add_post("/logout", auth.logout)
    app.router.add_post("/api/password", auth.password)
    add_workflow_routes(app, system, repo_root=Path(__file__).resolve().parents[3])
    app.router.add_static("/workspace/assets/", _BUILD / "assets")
    app.router.add_get("/api/state", state)
    app.router.add_get("/api/signals", signals)
    app.router.add_post("/api/action", action)
    app.router.add_get("/camera/{camera}", camera)
    app.router.add_get("/api/inference/cameras/{view}", inference_cameras)
    app.router.add_get("/api/reference-frame", reference_frame)
    app.router.add_get("/model/", model_page)
    app.router.add_get("/model/socket", model_socket)
    web.run_app(
        app,
        host=cfg.viser_bind,
        port=cfg.viser_port,
        print=None,
        access_log=None,
        shutdown_timeout=2,
        handler_cancellation=True,
    )


async def _health(_request):
    return web.Response(text="ok", headers={"Cache-Control": "no-store"})


async def _favicon(_request):
    return web.FileResponse(_ASSETS / "favicon.ico")


async def _watch_session(auth, request) -> None:
    while auth.authenticated(request):
        await asyncio.sleep(1)


async def _relay_socket(source, target) -> None:
    async for message in source:
        if message.type is WSMsgType.BINARY:
            await target.send_bytes(message.data)
        elif message.type is WSMsgType.TEXT:
            await target.send_str(message.data)
