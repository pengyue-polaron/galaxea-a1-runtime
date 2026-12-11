#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
case "${1:-help}" in
  eef-nudge|goto|pilot|bench)
    source "${ROOT}/scripts/runtime/a1_console.sh"
    a1_fail "$1 requires the Wave 2 motion tool migration."
    exit 2
    ;;
  *)
    exec "${ROOT}/scripts/runtime/a1_runtime.sh" "$@"
    ;;
esac
