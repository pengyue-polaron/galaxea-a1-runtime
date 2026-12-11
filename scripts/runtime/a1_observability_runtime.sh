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
  a1_load_shell_config env PYTHONPATH="${ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" \
    -m galaxea_a1_runtime.configuration.system "${args[@]}"
}

start_observability() {
  if [[ "${OBSERVABILITY_ENABLED}" != "true" ]]; then
    a1_fail "Observability is disabled by System config."
    return 2
  fi
  if [[ "${A1_DRIVER_BACKEND}" == ros1 ]]; then
    a1_preflight_container_host || return
  fi
  _a1_start_viser || return
  a1_success "A1 Workspace is ready on ${VISER_BIND}:${VISER_PORT}."
}

stop_observability() {
  local result=0
  a1_process_stop "${A1_WORKSPACE_PROCESS}" "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S}" || result=1
  if [[ "${A1_DRIVER_BACKEND}" != ros1 ]]; then
    return "${result}"
  fi
  if a1_container_is_running "${A1_OBSERVABILITY_TELEMETRY_CONTAINER}"; then
    docker stop --time "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S%.*}" \
      "${A1_OBSERVABILITY_TELEMETRY_CONTAINER}" >/dev/null || result=1
  fi
  a1_remove_runtime_containers "${A1_OBSERVABILITY_TELEMETRY_CONTAINER}"
  if a1_container_is_running "${A1_OBSERVABILITY_TELEMETRY_CONTAINER}"; then
    a1_fail "Noetic telemetry adapter is still running."
    result=1
  fi
  return "${result}"
}

restart_observability() {
  stop_observability && start_observability
}

stop_all_observability() {
  stop_observability || return
  if [[ "${A1_DRIVER_BACKEND}" == ros1 ]]; then
    a1_stop_observability_roscore_if_unused
  fi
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
  if a1_telemetry_is_ready; then
    a1_success "A1 telemetry IPC is ready."
  else
    a1_info "A1 telemetry IPC is unavailable."
    if [[ "${A1_DRIVER_BACKEND}" == ros1 || -c "${SERIAL}" ]]; then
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
  stop) a1_observability_locked stop_observability ;;
  stop-all) a1_observability_locked stop_all_observability ;;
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
    if [[ "${A1_DRIVER_BACKEND}" == ros1 ]]; then
      for name in "${A1_OBSERVABILITY_TELEMETRY_CONTAINER}" "${A1_OBSERVABILITY_ROSCORE_CONTAINER}"; do
        a1_info "Logs for ${name}"
        docker logs --tail "${A1_LOG_TAIL:-120}" "${name}" 2>&1 || true
      done
    else
      a1_info "Logs for ${A1_NATIVE_PROCESS}"
      tail -n "${A1_LOG_TAIL:-120}" "${A1_NATIVE_LOG}" 2>/dev/null || true
    fi
    ;;
  help|-h|--help) a1_usage "$0 viser <start|restart|stop|stop-all|status|logs>" ;;
  *) a1_fail "Unknown observability command: ${action}"; exit 2 ;;
esac
