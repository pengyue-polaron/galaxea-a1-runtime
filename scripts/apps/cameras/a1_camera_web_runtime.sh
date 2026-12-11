#!/usr/bin/env bash
set -eo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CONFIG_PATH=""
PROCESS_NAME="a1-camera-web"
source "${ROOT}/scripts/runtime/a1_config.sh"
source "${ROOT}/scripts/runtime/a1_processes.sh"

if [[ "${1:-}" == "--config" ]]; then
  if [[ -z "${2:-}" ]]; then
    a1_fail "--config requires a path."
    a1_usage "$0 [--config <path>] [start|collection-ready|stop|status|logs]" >&2
    exit 2
  fi
  CONFIG_PATH="$2"
  shift 2
fi

PYTHON_BIN="${ROOT}/.venv/bin/python"
SERVICE_MODULE="galaxea_a1_runtime.apps.cameras.service"
LOG_FILE="${A1_PROCESS_STATE_ROOT}/${PROCESS_NAME}.log"
CONFIG_STATE_FILE="${A1_PROCESS_STATE_ROOT}/${PROCESS_NAME}.config"
BRIDGE_SOCKET="${A1_PROCESS_STATE_ROOT}/a1-camera-bridge.sock"
export A1_PROCESS_STATE_ROOT

load_camera_config() {
  if [[ ! -x "${PYTHON_BIN}" ]]; then
    a1_fail "Host camera runtime requires ${PYTHON_BIN}. Run just setup."
    return 2
  fi
  local config_args=(--repo-root "${ROOT}" --shell)
  if [[ -n "${CONFIG_PATH}" ]]; then
    config_args+=("${CONFIG_PATH}")
  fi
  a1_load_shell_config env \
    PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}" "${PYTHON_BIN}" \
    -m galaxea_a1_runtime.configuration.system "${config_args[@]}"
}

probe_collection_pair() {
  PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}" "${PYTHON_BIN}" -m "${SERVICE_MODULE}" \
    --config "${SYSTEM_CONFIG_PATH}" --check-collection-ready
}

wait_for_bridge() {
  local deadline=$((SECONDS + ${WEB_PREVIEW_STARTUP_TIMEOUT_S%.*}))
  while (( SECONDS < deadline )); do
    if ! a1_process_is_running "${PROCESS_NAME}"; then
      return 1
    fi
    if [[ -S "${BRIDGE_SOCKET}" ]]; then
      probe_collection_pair && return 0
    fi
    sleep 0.2
  done
  return 1
}

lock_lifecycle() {
  mkdir -p "${A1_PROCESS_STATE_ROOT}"
  exec 9>"${A1_PROCESS_STATE_ROOT}/${PROCESS_NAME}.lifecycle.lock"
  flock -x 9
}

stop_viewer() {
  a1_process_stop "${PROCESS_NAME}" "${WEB_PREVIEW_SHUTDOWN_TIMEOUT_S}" || return
  rm -f "${CONFIG_STATE_FILE}"
  a1_success "Persistent camera monitor stopped."
}

ensure_viewer() {
  if a1_process_is_running "${PROCESS_NAME}"; then
    local active_config=""
    if [[ -f "${CONFIG_STATE_FILE}" ]]; then
      IFS= read -r active_config <"${CONFIG_STATE_FILE}" || true
    fi
    if [[ "${active_config}" != "${SYSTEM_CONFIG_PATH}" ]]; then
      a1_fail "Camera monitor config identity mismatch: active=${active_config:-missing}, requested=${SYSTEM_CONFIG_PATH}."
      return 2
    fi
    if wait_for_bridge; then
      a1_success "Persistent Camera Bridge already ready at ${BRIDGE_SOCKET}"
      return 0
    fi
    a1_warn "Marked camera monitor is unhealthy; restarting it."
    stop_viewer || return
  fi

  a1_process_start \
    "${PROCESS_NAME}" "${ROOT}" "${LOG_FILE}" \
    env PYTHONUNBUFFERED=1 "PYTHONPATH=${ROOT}/src:${PYTHONPATH:-}" \
    "${PYTHON_BIN}" -m "${SERVICE_MODULE}" --config "${SYSTEM_CONFIG_PATH}" 9>&-
  local config_state_tmp="${CONFIG_STATE_FILE}.tmp.$$"
  printf '%s\n' "${SYSTEM_CONFIG_PATH}" >"${config_state_tmp}"
  mv "${config_state_tmp}" "${CONFIG_STATE_FILE}"
  if ! wait_for_bridge; then
    tail -n 120 "${LOG_FILE}" >&2 || true
    stop_viewer || true
    a1_fail "Persistent Camera Bridge did not become healthy within ${WEB_PREVIEW_STARTUP_TIMEOUT_S}s."
    return 2
  fi
  a1_success "Persistent Camera Bridge ready at ${BRIDGE_SOCKET}"
}

show_status() {
  a1_process_status "${PROCESS_NAME}" || return
  probe_collection_pair
}

case "${1:-}" in
  ""|start|collection-ready) load_camera_config; lock_lifecycle; ensure_viewer ;;
  stop) load_camera_config; lock_lifecycle; stop_viewer ;;
  status) load_camera_config; show_status ;;
  logs)
    if [[ -f "${LOG_FILE}" ]]; then
      tail -n 160 "${LOG_FILE}"
    else
      a1_info "No persistent camera monitor log: ${LOG_FILE}"
    fi
    ;;
  help|-h|--help)
    a1_usage "$0 [--config <path>] [start|collection-ready|stop|status|logs]"
    ;;
  *)
    a1_fail "Unknown cameras command: ${1:-}"
    a1_usage "$0 [--config <path>] [start|collection-ready|stop|status|logs]" >&2
    exit 2
    ;;
esac
