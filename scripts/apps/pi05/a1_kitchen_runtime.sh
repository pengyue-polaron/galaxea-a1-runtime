#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${root}"
python="${root}/.venv/bin/python"
module=galaxea_a1_runtime.apps.pi05.kitchen
mode="${1:-}"
case "${mode}" in
  validate|offline)
    exec "${python}" -m "${module}" "$@"
    ;;
  dry-run|run)
    printf '%s\n' "Live Kitchen requires the Wave 2 feedback migration." >&2
    exit 2
    ;;
  *)
    printf '%s\n' "Usage: $0 validate | offline --samples PATH | {dry-run|run} TASK [--weights ID] [--steps-per-chunk 8|16|32] [--max-steps N]"
    if [[ -n "${mode}" && "${mode}" != "-h" && "${mode}" != "--help" ]]; then
      exit 2
    fi
    ;;
esac
