#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${ROOT}/scripts/runtime/a1_config.sh"
source "${ROOT}/scripts/runtime/a1_services.sh"
SYSTEM_CONFIG_PATH="${A1_SYSTEM_CONFIG_PATH:-}"
PYTHON_BIN="${ROOT}/.venv/bin/python"
if [[ "${1:-}" != "viser" ]]; then
  a1_fail "Expected viser"
  exit 2
fi
action="${2:-start}"

load_observability_config() {
  local args=(--repo-root "${ROOT}" --shell)
  if [[ -n "${SYSTEM_CONFIG_PATH}" ]]; then
    args+=("${SYSTEM_CONFIG_PATH}")
  fi
  a1_load_shell_config env PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}" "${PYTHON_BIN}" \
    -m galaxea_a1_runtime.configuration.system "${args[@]}"
}

start_observability() {
  if [[ "${OBSERVABILITY_ENABLED}" != "true" ]]; then
    a1_fail "Observability is disabled by System config."
    return 2
  fi
  _a1_start_viser || return
  a1_success "A1 Workspace is ready on ${VISER_BIND}:${VISER_PORT}."
}

stop_observability() {
  a1_process_stop "${A1_WORKSPACE_PROCESS}" "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S}"
}

restart_observability() {
  stop_observability && start_observability
}

status_observability() {
  local result=0
  a1_process_status "${A1_WORKSPACE_PROCESS}" || result=1
  if a1_workspace_is_ready; then
    a1_success "A1 Workspace HTTP is ready on ${VISER_BIND}:${VISER_PORT}."
  else
    a1_info "A1 Workspace HTTP is unavailable on ${VISER_BIND}:${VISER_PORT}."
    result=1
  fi
  if a1_telemetry_socket_ready; then
    a1_success "A1 telemetry IPC is ready."
  else
    a1_info "A1 telemetry IPC is unavailable."
    if [[ -c "${SERIAL}" ]]; then
      result=1
    fi
  fi
  return "${result}"
}

case "${action}" in
  start|restart|stop|stop-all|status|service) load_observability_config ;;
esac

case "${action}" in
  start) a1_observability_locked start_observability ;;
  restart) a1_observability_locked restart_observability ;;
  stop|stop-all) a1_observability_locked stop_observability ;;
  status) status_observability ;;
  service)
    # Start the managed child from ExecStart so systemd keeps it in the unit.
    a1_observability_locked start_observability
    export A1_PROCESS_STATE_ROOT
    exec "${PYTHON_BIN}" -m galaxea_a1_runtime.cli operator-session --repo-root "${ROOT}"
    ;;
  logs)
    a1_info "Logs for ${A1_WORKSPACE_PROCESS}"
    tail -n "${A1_LOG_TAIL:-120}" "${A1_WORKSPACE_LOG}" 2>/dev/null || true
    a1_info "Logs for ${A1_RUNTIME_PROCESS}"
    tail -n "${A1_LOG_TAIL:-120}" "${A1_RUNTIME_LOG}" 2>/dev/null || true
    ;;
  help|-h|--help) a1_usage "$0 viser <start|restart|stop|stop-all|status|logs>" ;;
  *) a1_fail "Unknown observability command: ${action}"; exit 2 ;;
esac
