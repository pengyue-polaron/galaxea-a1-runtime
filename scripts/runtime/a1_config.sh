#!/usr/bin/env bash
# Shared fail-closed loader for Python-rendered shell configuration.

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/a1_console.sh"

a1_load_shell_config() {
  if (( $# == 0 )); then
    a1_fail "a1_load_shell_config requires a renderer command."
    return 2
  fi

  local rendered
  if rendered="$("$@")"; then
    :
  else
    local rc=$?
    a1_fail "Configuration renderer failed (exit ${rc}): $1"
    return "${rc}"
  fi
  if [[ -z "${rendered}" ]]; then
    a1_fail "Configuration renderer returned no shell assignments: $1"
    return 2
  fi
  eval "${rendered}"
}

# Nested runtime launchers inherit the same id. A later command gets a new id.
# Scope automatic rollback only. Explicit operator stop remains independent.
a1_begin_workflow() {
  if [[ -z "${A1_WORKFLOW_ID:-}" ]]; then
    A1_WORKFLOW_ID="$(</proc/sys/kernel/random/uuid)" || return
    export A1_WORKFLOW_ID
  fi
}

a1_cleanup_owned() {
  A1_CLEANUP_OWNER="${A1_WORKFLOW_ID:?missing workflow id}" "$@"
}
