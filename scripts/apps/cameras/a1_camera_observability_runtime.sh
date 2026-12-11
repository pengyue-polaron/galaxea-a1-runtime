#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CAMERA_RUNTIME="${ROOT}/scripts/apps/cameras/a1_camera_web_runtime.sh"
CONFIG_PATH=""

if [[ "${1:-}" == "--config" ]]; then
  if [[ -z "${2:-}" ]]; then
    echo "[FAIL] --config requires a path." >&2
    exit 2
  fi
  CONFIG_PATH="$2"
  shift 2
fi

camera_command() {
  local args=()
  if [[ -n "${CONFIG_PATH}" ]]; then
    args+=(--config "${CONFIG_PATH}")
  fi
  "${CAMERA_RUNTIME}" "${args[@]}" "$@"
}

case "${1:-start}" in
  start)
    camera_command start
    echo "[PASS] Persistent cameras are ready."
    ;;
  collection-ready)
    camera_command collection-ready
    ;;
  stop)
    camera_command stop
    ;;
  status)
    camera_command status
    ;;
  logs)
    camera_command logs || true
    ;;
  help|-h|--help)
    echo "Usage: $0 [--config <path>] [start|collection-ready|stop|status|logs]"
    echo "Manages the host A1 camera service."
    ;;
  *)
    echo "[FAIL] Unknown camera monitoring command: ${1:-}" >&2
    exit 2
    ;;
esac
