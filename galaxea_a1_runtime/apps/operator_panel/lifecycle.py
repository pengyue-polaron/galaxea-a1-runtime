"""Shared lifecycle for terminal, Web, and Viser workflow surfaces."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

from embodied_ops.operator_panel import OperatorPanelApplication

from embodied_ops.operator_panel.terminal import WorkflowTerminal

from galaxea_a1_runtime.console import info, success
from galaxea_a1_runtime.apps.teleop.export_queue import IdleExportWorker
from galaxea_a1_runtime.apps.teleop.interaction import A1_COLLECTION_INTERACTION

from .adapter import A1OperatorPanelAdapter
from galaxea_a1_runtime.runtime.operator_session import (
    OperatorSessionClient,
    OperatorSessionServer,
    OperatorSessionUnavailable,
)


def serve_operator_session(repo_root: Path) -> int:
    """Supervise tracked workflows on the current-user Unix socket."""

    adapter = A1OperatorPanelAdapter(repo_root)
    application = OperatorPanelApplication(adapter)
    session = OperatorSessionServer(
        application, devices=adapter.devices, reference=adapter.reference
    )
    exports = IdleExportWorker(repo_root.resolve())
    session.start()
    success("Local Operator Session is ready.")
    try:
        while session.exception() is None:
            exports.tick(idle=not application.workflow.snapshot()["active"])
            time.sleep(0.2)
        raise RuntimeError(
            "Operator Session stopped unexpectedly"
        ) from session.exception()
    except KeyboardInterrupt:
        return 0
    finally:
        try:
            try:
                session.close()
            finally:
                exports.close()
        finally:
            snapshot = application.workflow.snapshot()
            if snapshot["active"]:
                application.workflow.stop(run_id=snapshot["run_id"])


def run_collection_session(
    repo_root: Path,
    *,
    config: Path,
    experiment: str,
    task: str,
    cli_mode: bool = False,
) -> int:
    """Start collection through the one shared session and follow its logs."""

    root = repo_root.resolve()
    adapter = A1OperatorPanelAdapter(root)
    values = {
        "config": _catalog_config_reference(root, config),
        "experiment": experiment,
        "task": task,
    }
    client = OperatorSessionClient(timeout_s=0.5)
    try:
        current = client.status()
    except OperatorSessionUnavailable:
        return _run_owned_collection(adapter, values, cli_mode=cli_mode)

    if current.get("active"):
        launch = adapter.build_launch("collect", values)
        if current.get("workflow") != "collect" or current.get("command") != list(
            launch.command
        ):
            raise RuntimeError(
                "A different workflow is active; stop it before starting collection"
            )
        status = current
        success("Attached to the existing collection; hardware was not restarted.")
    else:
        status = client.start("collect", values)
        success("Collection submitted to the active Operator Session.")
    return _follow_workflow(
        client.status,
        lambda run_id: client.stop(run_id=run_id),
        status,
        client.input,
        cli_mode=cli_mode,
    )


def _run_owned_collection(
    adapter: A1OperatorPanelAdapter,
    values: dict[str, str],
    *,
    cli_mode: bool,
) -> int:
    application = OperatorPanelApplication(adapter)
    session = OperatorSessionServer(
        application, devices=adapter.devices, reference=adapter.reference
    )
    try:
        session.start()
        status = application.start({"workflow": "collect", "values": values})
        success("Collection Operator Session ready for Viser control.")
        return _follow_workflow(
            application.workflow.snapshot,
            lambda run_id: application.workflow.stop(run_id=run_id),
            status,
            application.workflow.send,
            cli_mode=cli_mode,
        )
    finally:
        errors: list[str] = []
        status = application.workflow.snapshot()
        if status["active"]:
            try:
                application.workflow.stop(run_id=status["run_id"])
            except RuntimeError as exc:
                errors.append(f"workflow stop failed: {exc}")
        try:
            session.close()
        except RuntimeError as exc:
            errors.append(f"Operator Session close failed: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))


def _follow_workflow(
    status_reader: Callable[[], dict],
    stop: Callable[[str], dict],
    initial: dict,
    send_input: Callable[..., dict],
    *,
    cli_mode: bool,
) -> int:
    run_id = initial["run_id"]
    previous_logs: list[str] = []
    terminal = (
        WorkflowTerminal(A1_COLLECTION_INTERACTION.input_actions) if cli_mode else None
    )
    if cli_mode:
        info(
            "CLI mode: terminal and Viser share guarded controls; "
            "Ctrl+C stops the session."
        )
        if not sys.stdin.isatty():
            info("stdin is not a TTY; terminal input stays disabled, use Viser.")
    else:
        info(
            "Viser control mode: operate the episode gates in the Teleop view; terminal input is ignored and Ctrl+C stops the session."
        )
    try:
        while True:
            status = status_reader()
            if status.get("run_id") != run_id:
                raise RuntimeError("Operator Session switched to another workflow run")
            logs = status.get("logs")
            if isinstance(logs, list) and all(isinstance(line, str) for line in logs):
                _print_appended_logs(previous_logs, logs)
                previous_logs = list(logs)
            if not status.get("active"):
                exit_code = status.get("exit_code")
                return exit_code if isinstance(exit_code, int) else 1
            if terminal is None:
                time.sleep(0.2)
                continue
            action = terminal.poll(status, timeout=0.2)
            if action is not None:
                try:
                    send_input(
                        action,
                        run_id=run_id,
                        input_revision=status["input_revision"],
                    )
                except (RuntimeError, ValueError) as exc:
                    info(f"Terminal action rejected: {exc}")
    except KeyboardInterrupt:
        print()
        info("Interrupting the active collection through its Operator Session.")
        status = stop(run_id)
        exit_code = status.get("exit_code")
        return exit_code if isinstance(exit_code, int) else 130


def _print_appended_logs(previous: list[str], current: list[str]) -> None:
    overlap = min(len(previous), len(current))
    while overlap and previous[-overlap:] != current[:overlap]:
        overlap -= 1
    for line in current[overlap:]:
        print(line, flush=True)


def _catalog_config_reference(root: Path, config: Path) -> str:
    candidate = config if config.is_absolute() else root / config
    resolved = candidate.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return str(resolved)
