"""Galaxea A1 ``WorkflowProvider`` backed by the local Operator Session."""

from __future__ import annotations

from pathlib import Path
import signal
from threading import Lock
from typing import Any

from embodied_ops.operator_panel import validate_workflow_submission
from embodied_ops.workspace import ServiceUnavailable

from galaxea_a1_runtime.apps.teleop.collection_task import (
    collection_tasks,
    list_collection_task_sets,
    normalize_collection_task,
)
from galaxea_a1_runtime.apps.teleop.reset_config import (
    load_home_pose,
    require_guided_reset,
)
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


class A1WorkflowProvider:
    """Adapt A1's private Unix Operator Session to ``embodied_ops.workspace.WorkflowProvider``."""

    def __init__(self, system: Any, *, repo_root: Path) -> None:
        self._system = system
        self._repo_root = repo_root
        self._client = OperatorSessionClient(timeout_s=_WORKFLOW_TIMEOUT_S)
        self._driver_client = OperatorSessionClient(timeout_s=_DRIVER_STOP_TIMEOUT_S)
        self._collection_lock = Lock()

    def _require_control(self) -> None:
        if not self._system.operator_panel.control_enabled:
            raise PermissionError("Workflow controls are disabled")

    def _call_read(self, fn) -> dict[str, Any]:
        try:
            return fn()
        except (OperatorSessionUnavailable, OSError, RuntimeError, ValueError) as exc:
            raise ServiceUnavailable("Local Operator Session is unavailable.") from exc

    def catalog(self) -> dict[str, Any]:
        return self._call_read(self._client.catalog)

    def devices(self) -> dict[str, Any]:
        return self._call_read(self._client.devices)

    def status(self) -> dict[str, Any]:
        payload = self._call_read(self._client.status)
        payload.pop("command", None)
        payload["control_enabled"] = self._system.operator_panel.control_enabled
        return payload

    def start(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._require_control()
        if set(payload) != {"workflow", "values"}:
            raise ValueError("Select a workflow and its values.")
        workflow = payload["workflow"]
        values = payload["values"]
        if not self._collection_lock.acquire(blocking=False):
            raise RuntimeError("A workflow start is already in progress.")
        try:
            if (
                workflow == "collect"
                and isinstance(values, dict)
                and ("task_id" in values or "driver_run_id" in values)
            ):
                self._collect(values)
            else:
                self._client.start(workflow, values)
        except OperatorSessionUnavailable as exc:
            raise ServiceUnavailable("Local Operator Session is unavailable.") from exc
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise RuntimeError(str(exc)) from exc
        finally:
            self._collection_lock.release()
        return {"accepted": True}

    def send_input(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._require_control()
        if set(payload) != {"action", "run_id", "input_revision"}:
            raise ValueError("Workflow input requires the displayed run and revision.")
        try:
            self._client.input(**payload)
        except OperatorSessionUnavailable as exc:
            raise ServiceUnavailable("Local Operator Session is unavailable.") from exc
        except OSError as exc:
            raise RuntimeError(str(exc)) from exc
        return {"accepted": True}

    def stop(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._require_control()
        if set(payload) != {"run_id"}:
            raise ValueError("Select the active workflow to stop.")
        try:
            self._driver_client.stop(**payload)
        except OperatorSessionUnavailable as exc:
            raise ServiceUnavailable("Local Operator Session is unavailable.") from exc
        except OSError as exc:
            raise RuntimeError(str(exc)) from exc
        return {"accepted": True}

    def _collect(self, values: dict[str, Any]) -> None:
        if set(values) in (
            {"config", "task_id"},
            {"config", "task_id", "driver_run_id"},
        ):
            task = next(
                (
                    item
                    for item in collection_tasks(
                        list_collection_task_sets(self._repo_root)
                    )
                    if item["id"] == values["task_id"]
                ),
                None,
            )
            if task is None:
                raise ValueError("Select a registered task.")
            resolved = {
                **{k: v for k, v in values.items() if k != "task_id"},
                "experiment": task["collection"],
                "task": task["prompt"],
            }
            _start_collection(
                self._client,
                self._driver_client,
                resolved,
                repo_root=self._repo_root,
                guided=True,
            )
            return
        _start_collection(
            self._client,
            self._driver_client,
            values,
            repo_root=self._repo_root,
        )


def read_leader_reset(repo_root: Path) -> dict[str, float] | None:
    """Return configured SO-Leader reset target positions, if enabled."""
    config = load_teleop_config(repo_root / TELEOP_CONFIG, repo_root=repo_root)
    pose = load_home_pose(config.reset.config, teleop=config)
    return pose.leader.action if pose.leader.enabled else None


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
