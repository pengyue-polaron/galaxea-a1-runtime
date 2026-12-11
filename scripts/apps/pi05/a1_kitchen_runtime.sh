#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${root}"
python="${root}/.venv/bin/python"
module=galaxea_a1_runtime.apps.pi05.kitchen
joint_runtime="${root}/scripts/runtime/a1_joint_runtime.sh"
robot_service="${root}/scripts/runtime/a1_robot_service.sh"
camera_runtime="${root}/scripts/apps/cameras/a1_camera_web_runtime.sh"
mode="${1:-}"
case "${mode}" in
  validate|offline)
    exec "${python}" -m "${module}" "$@"
    ;;
  dry-run|run)
    if [[ "$#" -lt 2 || -z "$2" ]]; then
      printf '%s\n' "Choose a Kitchen task." >&2
      exit 2
    fi
    task="$2"
    shift 2
    A1_SYSTEM_CONFIG_PATH="$("${python}" -m "${module}" validate --system-path --task "${task}" "$@")"
    export A1_SYSTEM_CONFIG_PATH
    export A1_RUNTIME_PREFIX=a1-kitchen-pi05
    export A1_DRIVER_BACKEND=ros1
    # Use the same tracked process state as the interactive runtime.
    source "${root}/scripts/runtime/a1_processes.sh"
    mkdir -p "${A1_PROCESS_STATE_ROOT}"
    exec 9>"${A1_PROCESS_STATE_ROOT}/kitchen-pi05.lock"
    if ! flock -n 9; then
      printf '%s\n' "Kitchen already owns a running session." >&2
      exit 2
    fi
    if [[ "${mode}" == "run" ]] && "${robot_service}" status 9>&- >/dev/null; then
      printf '%s\n' "The A1 Robot service is already owned by another workflow." >&2
      exit 2
    fi
    "${camera_runtime}" --config "${A1_SYSTEM_CONFIG_PATH}" 9>&-
    service_started=0
    cleanup() {
      local status=$?
      trap - EXIT
      if [[ "${service_started}" == 1 ]]; then
        "${robot_service}" stop 9>&- || status=1
      fi
      "${joint_runtime}" stop 9>&- || status=1
      exit "${status}"
    }
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    runtime_start_ms=$(date +%s%3N)
    "${joint_runtime}" services 9>&-
    printf '[INFO] Inference runtime startup: %.3f s\n' "$(awk "BEGIN {print ($(date +%s%3N) - ${runtime_start_ms}) / 1000}")"
    if [[ "${mode}" == "run" ]]; then
      "${robot_service}" start 9>&-
      service_started=1
    fi
    "${python}" -m "${module}" "${mode}" --task "${task}" "$@" 9>&-
    ;;
  *)
    printf '%s\n' "Usage: $0 validate | offline --samples PATH | {dry-run|run} TASK [--weights ID] [--steps-per-chunk 8|16|32] [--max-steps N]"
    if [[ -n "${mode}" && "${mode}" != "-h" && "${mode}" != "--help" ]]; then
      exit 2
    fi
    ;;
esac
