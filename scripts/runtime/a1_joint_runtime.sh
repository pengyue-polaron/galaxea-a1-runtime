#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNTIME="${ROOT}/scripts/runtime/a1_runtime.sh"
PYTHON_BIN="${ROOT}/.venv/bin/python"

case "${1:-help}" in
  eef-nudge) tool=eef_nudge ;;
  goto|pilot) tool=smooth_goto ;;
  bench) tool=smooth_bench ;;
  *) exec "${RUNTIME}" "$@" ;;
esac

mode="$1"
shift
args=()
if [[ "${mode}" == pilot ]]; then
  args+=(--interactive)
fi
if [[ -n "${A1_SYSTEM_CONFIG_PATH:-}" ]]; then
  args+=(--config "${A1_SYSTEM_CONFIG_PATH}")
fi
execute=false
for ((i=1; i<=$#; i++)); do
  case "${!i}" in
    --help|-h) exec "${PYTHON_BIN}" "${ROOT}/scripts/runtime/${tool}.py" --help ;;
    --execute) execute=true ;;
    --config)
      config_arg=$((i + 1))
      if (( config_arg <= $# )); then
        export A1_SYSTEM_CONFIG_PATH="${!config_arg}"
      fi
      ;;
    --config=*) export A1_SYSTEM_CONFIG_PATH="${!i#--config=}" ;;
  esac
done
args+=("$@")
if [[ "${execute}" == false ]]; then
  exec "${PYTHON_BIN}" "${ROOT}/scripts/runtime/${tool}.py" "${args[@]}"
fi

driver_identity="$("${RUNTIME}" start-exclusive-driver)"
read -r driver_pid driver_start <<<"${driver_identity}"
[[ -n "${driver_pid}" && -n "${driver_start}" ]] || exit 1
trap '"${RUNTIME}" stop-owned-driver "${driver_pid}" "${driver_start}"' EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
"${PYTHON_BIN}" "${ROOT}/scripts/runtime/${tool}.py" "${args[@]}"
