"""Run workspace actions through the sole local workflow supervisor."""

from __future__ import annotations

import asyncio
from pathlib import Path
import signal
from threading import Lock
from typing import Any

from aiohttp import web
from embodied_ops.operator_panel import validate_workflow_submission

from galaxea_a1_runtime.apps.teleop.collection_task import (
    collection_tasks,
    list_collection_task_sets,
    normalize_collection_task,
    register_collection_prompt,
    register_collection_task,
)
from galaxea_a1_runtime.apps.teleop.export_queue import export_overview
from galaxea_a1_runtime.apps.teleop.reset_config import (
    load_home_pose,
    require_guided_reset,
)
from embodied_ops.workspace.auth import require_same_origin as require_origin
from galaxea_a1_runtime.collection import validate_experiment_name
from galaxea_a1_runtime.configuration.paths import TELEOP_CONFIG
from galaxea_a1_runtime.runtime.operator_session import (
    OperatorSessionClient,
    OperatorSessionUnavailable,
)
from galaxea_a1_runtime.teleop.config import (
    load_teleop_config,
    validate_collection_config,
)

_WORKFLOW_TIMEOUT_S = 10
_DRIVER_STOP_TIMEOUT_S = 15
_COLLECTION_FIELDS = {"config", "experiment", "task"}


def add_workflow_routes(app, system, *, repo_root: Path) -> None:
    client = OperatorSessionClient(timeout_s=_WORKFLOW_TIMEOUT_S)
    driver_client = OperatorSessionClient(timeout_s=_DRIVER_STOP_TIMEOUT_S)
    collection_lock = Lock()

    def collect(values: dict[str, Any]) -> None:
        if not collection_lock.acquire(blocking=False):
            raise RuntimeError("A collection start is already in progress.")
        try:
            if set(values) in (
                {"config", "task_id"},
                {"config", "task_id", "driver_run_id"},
            ):
                task = next(
                    (
                        task
                        for task in collection_tasks(
                            list_collection_task_sets(repo_root)
                        )
                        if task["id"] == values["task_id"]
                    ),
                    None,
                )
                if task is None:
                    raise ValueError("Select a registered task.")
                values = {
                    **{key: value for key, value in values.items() if key != "task_id"},
                    "experiment": task["collection"],
                    "task": task["prompt"],
                }
                _start_collection(
                    client, driver_client, values, repo_root=repo_root, guided=True
                )
                return
            _start_collection(client, driver_client, values, repo_root=repo_root)
        finally:
            collection_lock.release()

    async def read(request):
        callback = {
            "/api/catalog": client.catalog,
            "/api/devices": client.devices,
            "/api/status": client.status,
        }[request.path]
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
                    await asyncio.to_thread(collect, values)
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
        except (OSError, RuntimeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        return web.json_response({"accepted": True})

    async def task_registry(request):
        try:
            if request.method == "POST":
                require_origin(request)
                if not system.operator_panel.control_enabled:
                    raise web.HTTPForbidden(text="Workflow controls are disabled")
                if request.content_type != "application/json":
                    raise web.HTTPUnsupportedMediaType()
                values = await request.json()
                if not isinstance(values, dict):
                    raise ValueError("Expected a prompt registration object.")
                if set(values) == {"task_name"}:
                    result = await asyncio.to_thread(
                        register_collection_task, repo_root, values["task_name"]
                    )
                else:
                    result = await asyncio.to_thread(
                        register_collection_prompt, repo_root, values
                    )
            else:
                sets = await asyncio.to_thread(list_collection_task_sets, repo_root)
                result = {"task_sets": sets, "tasks": collection_tasks(sets)}
        except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except OSError:
            return web.json_response(
                {"error": "The collection task registry is unavailable."}, status=503
            )
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    def read_leader_reset() -> dict[str, float] | None:
        config = load_teleop_config(repo_root / TELEOP_CONFIG, repo_root=repo_root)
        pose = load_home_pose(config.reset.config, teleop=config)
        return pose.leader.action if pose.leader.enabled else None

    async def leader_reset(_request):
        try:
            positions = await asyncio.to_thread(read_leader_reset)
        except (OSError, RuntimeError, ValueError):
            return web.json_response(
                {"error": "Leader reset positions are unavailable."}, status=503
            )
        return web.json_response(
            {"positions": positions}, headers={"Cache-Control": "no-store"}
        )

    def read_exports() -> dict:
        config = load_teleop_config(repo_root / TELEOP_CONFIG, repo_root=repo_root)
        return export_overview(config)

    async def exports(_request):
        try:
            payload = await asyncio.to_thread(read_exports)
        except (OSError, ValueError):
            return web.json_response(
                {"error": "Export status is unavailable."}, status=503
            )
        return web.json_response(payload, headers={"Cache-Control": "no-store"})

    app.router.add_get("/api/leader/reset", leader_reset)
    app.router.add_get("/api/collection/exports", exports)
    for path in ("/api/catalog", "/api/devices", "/api/status"):
        app.router.add_get(path, read)
    for path in ("/api/collect", "/api/start", "/api/input", "/api/stop"):
        app.router.add_post(path, write)
    app.router.add_get("/api/collection/tasks", task_registry)
    app.router.add_post("/api/collection/tasks", task_registry)


def _start_collection(
    client: OperatorSessionClient,
    driver_client: OperatorSessionClient,
    payload: dict[str, Any],
    *,
    repo_root: Path,
    guided: bool = False,
) -> None:
    fields = set(payload)
    if fields not in (_COLLECTION_FIELDS, _COLLECTION_FIELDS | {"driver_run_id"}):
        raise ValueError("Select a config, experiment and task prompt.")
    values = {key: payload[key] for key in _COLLECTION_FIELDS}
    if guided:
        values["guided"] = True
    if guided or "driver_run_id" in payload:
        # Validate before releasing an existing feedback driver.
        values = validate_workflow_submission(client.catalog(), "collect", values)
        validate_experiment_name(values["experiment"])
        normalize_collection_task(values["task"])
    if guided:
        config = load_teleop_config(repo_root / values["config"], repo_root=repo_root)
        validate_collection_config(config)
        require_guided_reset(config)
    if "driver_run_id" in payload:
        run_id = payload["driver_run_id"]
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("Select the standalone driver run shown in the workspace.")
        current = client.status()
        if (
            not current["active"]
            or current["state"] == "stopping"
            or current["workflow"] != "driver"
            or current["run_id"] != run_id
        ):
            raise RuntimeError(
                "Driver state changed. Review the device status and try again."
            )

        stopped = driver_client.stop(run_id=run_id)
        if (
            stopped["run_id"] != run_id
            or stopped["state"] != "stopped"
            or stopped["exit_code"] != 128 + signal.SIGINT
        ):
            raise RuntimeError(
                "The standalone driver did not stop cleanly. See the operation log."
            )

    client.start("collect", values)
