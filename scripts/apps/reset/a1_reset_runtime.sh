#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "${ROOT}/scripts/runtime/a1_config.sh"
source "${ROOT}/scripts/runtime/a1_services.sh"

PYTHON_BIN="${ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi
BASE_RUNTIME="${ROOT}/scripts/runtime/a1_joint_runtime.sh"
ROBOT_SERVICE="${ROOT}/scripts/runtime/a1_robot_service.sh"
RESET_APP="${ROOT}/scripts/apps/reset/a1_reset.py"
SYSTEM_CONFIG_PATH="${ROOT}/configs/system/a1.toml"
SYSTEM_CONFIG_SET=false
POSE_PATH=""

while (( $# > 0 )); do
  case "$1" in
    --system-config)
      if [[ "${SYSTEM_CONFIG_SET}" == "true" || -z "${2:-}" ]]; then
        a1_fail "--system-config requires one path and may be provided only once."
        exit 2
      fi
      SYSTEM_CONFIG_PATH="$2"
      SYSTEM_CONFIG_SET=true
      shift 2
      ;;
    --pose)
      if [[ -n "${POSE_PATH}" || -z "${2:-}" ]]; then
        a1_fail "--pose requires one path and may be provided only once."
        exit 2
      fi
      POSE_PATH="$2"
      shift 2
      ;;
    -h|--help)
      a1_usage "$0 --pose PATH [--system-config PATH]"
      exit 0
      ;;
    *)
      a1_fail "Unknown A1 reset argument: $1"
      exit 2
      ;;
  esac
done

if [[ -z "${POSE_PATH}" ]]; then
  a1_fail "--pose is required."
  exit 2
fi

cd "${ROOT}"
a1_step "Validating the tracked A1 reset before runtime startup."
"${PYTHON_BIN}" "${RESET_APP}" \
  --system-config "${SYSTEM_CONFIG_PATH}" \
  --pose "${POSE_PATH}" \
  --validate-only

runtime_started=false
robot_service_started=false
cleanup_reset_runtime() {
  local status=$?
  trap - EXIT HUP INT TERM
  if [[ "${A1_DRIVER_BACKEND}" != ros1 ]]; then
    if [[ "${robot_service_started}" == true ]]; then
      "${ROBOT_SERVICE}" stop || status=1
    fi
    if [[ "${runtime_started}" == true ]]; then
      a1_stop_native_runtime "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S}" || status=1
    fi
  elif [[ "${runtime_started}" == "true" ]]; then
    a1_cleanup "Locking and stopping the A1 reset runtime."
    if ! A1_SYSTEM_CONFIG_PATH="${SYSTEM_CONFIG_PATH}" \
      "${BASE_RUNTIME}" stop; then
      a1_fail "A1 reset cleanup did not stop every owned runtime resource."
      if (( status == 0 )); then
        status=1
      fi
    fi
  fi
  exit "${status}"
}
trap cleanup_reset_runtime EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

a1_step "Starting the staged A1 reset runtime."
runtime_start_ms=$(date +%s%3N)
export A1_SYSTEM_CONFIG_PATH="${SYSTEM_CONFIG_PATH}"
if [[ "${A1_DRIVER_BACKEND}" == ros1 ]]; then
  runtime_started=true
  "${BASE_RUNTIME}" services
else
  a1_load_shell_config env PYTHONPATH="${ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" \
    -m galaxea_a1_runtime.configuration.system --repo-root "${ROOT}" --shell "${SYSTEM_CONFIG_PATH}"
  if "${ROBOT_SERVICE}" status >/dev/null; then
    a1_fail "The A1 Robot service is already owned by another workflow."
    exit 2
  fi
  a1_ensure_native_runtime "${A1_SMOOTH_PROFILE:-normal}"
  runtime_started=true
  "${ROBOT_SERVICE}" start
  robot_service_started=true
fi
printf '[INFO] Reset runtime startup: %.3f s\n' "$(awk "BEGIN {print ($(date +%s%3N) - ${runtime_start_ms}) / 1000}")"

a1_step "Moving A1 to the tracked reset pose."
"${PYTHON_BIN}" "${RESET_APP}" \
  --system-config "${SYSTEM_CONFIG_PATH}" \
  --pose "${POSE_PATH}"
