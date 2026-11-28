#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${ROOT}/scripts/runtime/a1_config.sh"
source "${ROOT}/scripts/runtime/a1_services.sh"
SYSTEM_CONFIG_PATH="${A1_SYSTEM_CONFIG_PATH:-}"
PYTHON_BIN="${ROOT}/.venv/bin/python"
viewer="$1"
action="${2:-start}"
case "${viewer}" in
  foxglove) container="${A1_OBSERVABILITY_FOXGLOVE_CONTAINER}" ;;
  viser) container="${A1_OBSERVABILITY_VISER_CONTAINER}" ;;
  *) a1_fail "Expected foxglove or viser"; exit 2 ;;
esac

load_observability_config() {
  local args=(--repo-root "${ROOT}" --shell)
  if [[ -n "${SYSTEM_CONFIG_PATH}" ]]; then
    args+=("${SYSTEM_CONFIG_PATH}")
  fi
  a1_load_shell_config env PYTHONPATH="${ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" \
    -m galaxea_a1_runtime.configuration.system "${args[@]}"
  if [[ "${viewer}" == viser ]]; then
    bind="${VISER_BIND}"
    port="${VISER_PORT}"
    scheme=http
  else
    bind="${FOXGLOVE_BIND}"
    port="${FOXGLOVE_PORT}"
    scheme=ws
  fi
  if [[ "${bind}" == "0.0.0.0" ]]; then
    bind="127.0.0.1"
  fi
}

start_observability() {
  load_observability_config
  a1_preflight_container_host
  if [[ "${OBSERVABILITY_ENABLED}" != "true" ]]; then
    a1_fail "Observability is disabled by System config."
    return 2
  fi
  a1_ensure_roscore "${A1_OBSERVABILITY_ROSCORE_CONTAINER}"
  a1_start_observation_viewer "${viewer}" "${container}" "${bind}" "${port}"
  a1_success "${viewer} is ready at ${scheme}://${bind}:${port}"
}

stop_all_observability() {
  a1_remove_runtime_containers \
    "${A1_OBSERVABILITY_VISER_CONTAINER}" \
    "${A1_OBSERVABILITY_FOXGLOVE_CONTAINER}" \
    "${A1_OBSERVABILITY_NATIVE_CONTAINER}" \
    "${A1_OBSERVABILITY_BRIDGE_CONTAINER}" \
    "${A1_OBSERVABILITY_TELEMETRY_CONTAINER}"
  a1_stop_observability_roscore_if_unused
}

status_observability() {
  load_observability_config
  docker ps -a --format '{{.Names}}\t{{.Status}}' |
    grep -E "^${A1_OBSERVABILITY_PREFIX}-" ||
    a1_info "No ${A1_OBSERVABILITY_PREFIX}-* containers."
  if a1_observability_core_is_ready &&
    a1_observation_viewer_is_ready "${viewer}" "${container}" "${bind}" "${port}"; then
    a1_success "${viewer} is ready at ${scheme}://${bind}:${port}"
    return 0
  fi
  a1_info "${viewer} is unavailable at ${scheme}://${bind}:${port}"
  return 1
}

case "${action}" in
  start) a1_observability_locked start_observability ;;
  restart)
    restart_observability() {
      a1_remove_runtime_containers "${container}"
      start_observability
    }
    a1_observability_locked restart_observability
    ;;
  stop) a1_observability_locked a1_remove_runtime_containers "${container}" ;;
  stop-all) a1_observability_locked stop_all_observability ;;
  status) status_observability ;;
  logs)
    for name in "${container}" "${A1_OBSERVABILITY_TELEMETRY_CONTAINER}" \
      "${A1_OBSERVABILITY_BRIDGE_CONTAINER}" "${A1_OBSERVABILITY_NATIVE_CONTAINER}"; do
      a1_info "Logs: ${name}"
      docker logs --tail "${A1_LOG_TAIL:-120}" "${name}" 2>&1 || true
    done
    ;;
  help|-h|--help) a1_usage "$0 ${viewer} <start|restart|stop|status|logs>" ;;
  *) a1_fail "Unknown observability command: ${action}"; exit 2 ;;
esac
