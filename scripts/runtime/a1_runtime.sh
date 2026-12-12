#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${ROOT}/scripts/runtime/a1_config.sh"
a1_begin_workflow
source "${ROOT}/scripts/runtime/a1_services.sh"
SYSTEM_CONFIG_PATH="${A1_SYSTEM_CONFIG_PATH:-}"
PYTHON_BIN="${ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN=python3
fi
ROBOT_SERVICE="${ROOT}/scripts/runtime/a1_robot_service.sh"

load_system() {
  local args=(--repo-root "${ROOT}" --shell)
  if [[ -n "${SYSTEM_CONFIG_PATH}" ]]; then
    args+=("${SYSTEM_CONFIG_PATH}")
  fi
  a1_load_shell_config env PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}" "${PYTHON_BIN}" \
    -m galaxea_a1_runtime.configuration.system "${args[@]}"
  export A1_SYSTEM_CONFIG_PATH="${SYSTEM_CONFIG_PATH}"
}

doctor() {
  PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}" "${PYTHON_BIN}" \
    "${ROOT}/scripts/runtime/a1_runtime_doctor.py" --system-config "${SYSTEM_CONFIG_PATH}" "$@"
}

stop_runtime() {
  local status=0
  "${ROBOT_SERVICE}" stop || status=1
  a1_stop_runtime "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S:-5}" || status=1
  (( status == 0 )) || return "${status}"
  a1_success "A1 runtime stopped."
}

start_services() {
  a1_step "Starting A1 runtime"
  a1_ensure_runtime "${A1_SMOOTH_PROFILE:-normal}" || return
  if ! "${ROBOT_SERVICE}" start; then
    a1_cleanup_owned stop_runtime || true
    return 1
  fi
  a1_success "A1 runtime is ready."
}

driver_identity() {
  a1_process_is_running "${A1_RUNTIME_PROCESS}" || return 1
  local pid stat
  local fields
  pid="$(_a1_process_read_pid "${A1_RUNTIME_PROCESS}")" || return 1
  stat="$(<"/proc/${pid}/stat")" || return 1
  read -ra fields <<<"${stat##*) }"
  printf '%s %s\n' "${pid}" "${fields[19]}"
}

start_exclusive_driver() {
  if a1_process_is_running "${A1_RUNTIME_PROCESS}"; then
    local status readonly_mode relay_state
    status="$(a1_runtime_status_fields)" || return
    read -r readonly_mode relay_state _ <<<"${status}"
    if [[ "${readonly_mode}" != 1 || "${relay_state}" != LOCKED ]]; then
      a1_fail "A writable A1 runtime is already running."
      return 2
    fi
  elif a1_telemetry_socket_ready; then
    a1_fail "An A1 runtime is already running."
    return 2
  fi
  A1_READONLY=0 _a1_ensure_runtime "${A1_SMOOTH_PROFILE:-normal}" >&2 || return
  driver_identity
}

stop_owned_driver() {
  local current
  if [[ "$#" != 2 ]]; then
    a1_usage "$0 stop-owned-driver PID START_TICKS"
    return 2
  fi
  current="$(driver_identity)" || return 0
  if [[ "${current}" != "$1 $2" ]]; then
    a1_fail "The A1 runtime belongs to another owner."
    return 2
  fi
  _a1_stop_runtime "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S}"
}

_start_observation() {
  if a1_process_is_running "${A1_RUNTIME_PROCESS}" || a1_telemetry_socket_ready; then
    return 0
  fi
  _a1_ensure_telemetry >&2 || return
  _a1_process_read_pid "${A1_RUNTIME_PROCESS}"
}

_stop_observation() {
  local observed_pid="$1"
  local current_pid
  current_pid="$(_a1_process_read_pid "${A1_RUNTIME_PROCESS}")" || return 0
  if [[ "${current_pid}" == "${observed_pid}" ]]; then
    _a1_stop_runtime "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S}"
  fi
}

observe_driver() (
  a1_step "Starting A1 joint feedback"
  observed_pid="$(a1_with_driver_lock _start_observation)"
  if [[ -n "${observed_pid}" ]]; then
    trap 'a1_with_driver_lock _stop_observation "${observed_pid}"' EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
  fi
  a1_success "A1 telemetry is available."
  while a1_telemetry_socket_ready; do
    sleep 1
  done
  a1_fail "A1 telemetry is unavailable."
  return 1
)

case "${1:-help}" in
  start|services)
    load_system
    start_services
    ;;
  start-exclusive-driver)
    load_system
    a1_with_driver_lock start_exclusive_driver
    ;;
  driver-identity)
    driver_identity
    ;;
  stop-owned-driver)
    shift
    load_system
    a1_with_driver_lock stop_owned_driver "$@"
    ;;
  observe-driver)
    load_system
    observe_driver
    ;;
  stop)
    stop_runtime
    ;;
  doctor)
    shift
    load_system
    doctor "$@"
    ;;
  status)
    load_system
    a1_process_status "${A1_RUNTIME_PROCESS}" || true
    "${ROBOT_SERVICE}" status || true
    doctor
    ;;
  logs)
    a1_info "Logs: ${A1_RUNTIME_PROCESS}"
    tail -n "${A1_LOG_TAIL:-120}" "${A1_RUNTIME_LOG}" 2>/dev/null || true
    "${ROBOT_SERVICE}" logs
    ;;
  help|-h|--help)
    a1_usage "$0 <start|services|observe-driver|stop|doctor|status|logs>"
    ;;
  *)
    a1_fail "Unknown A1 runtime command: $1"
    exit 2
    ;;
esac
