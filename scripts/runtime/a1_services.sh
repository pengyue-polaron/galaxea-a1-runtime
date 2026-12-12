#!/usr/bin/env bash
# Shared host service primitives for A1 runtime entrypoints.
# Callers own lifecycle, UI, and failure cleanup policy.

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/a1_processes.sh"

export A1_PROCESS_STATE_ROOT
A1_RUNTIME_PROCESS="a1-runtime"
A1_RUNTIME_LOG="${A1_PROCESS_STATE_ROOT}/${A1_RUNTIME_PROCESS}.log"
A1_WORKSPACE_PROCESS="a1-workspace"
A1_WORKSPACE_LOG="${A1_PROCESS_STATE_ROOT}/${A1_WORKSPACE_PROCESS}.log"

a1_runtime_current() {
  local binary="${ROOT}/.cache/a1_runtime"
  local receipt="${ROOT}/.cache/a1_runtime_inputs"
  [[ -x "${binary}" && -f "${receipt}" && ! "${binary}" -nt "${receipt}" ]] || return 1
  [[ "$(<"${receipt}")" == "${SYSTEM_CONFIG_PATH}"$'\n'"${A1_URDF}" ]] || return 1
  local input
  for input in "${SYSTEM_CONFIG_PATH}" "${A1_URDF}" \
    "${ROOT}/scripts/runtime/build_a1_runtime.sh" "${ROOT}/scripts/runtime/cpp/"*.{cpp,hpp} \
    "${ROOT}/src/galaxea_a1_runtime/configuration/"*.py "${ROOT}/src/galaxea_a1_runtime/kinematics/"*.py \
    "${ROOT}/src/galaxea_a1_runtime/constants.py"; do
    [[ -f "${input}" && ! "${input}" -nt "${binary}" ]] || return 1
  done
}

a1_runtime_status_fields() {
  PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}" "${PYTHON_BIN:-${ROOT}/.venv/bin/python}" -c '
from galaxea_a1_runtime.runtime.a1_client import A1Client, A1ClientError
try:
    status = A1Client().status()
except A1ClientError as exc:
    raise SystemExit(str(exc)) from exc
print(int(status["readonly"]), status["relay_state"], status["profile"])
'
}

a1_with_driver_lock() (
  mkdir -p -m 700 "${A1_PROCESS_STATE_ROOT}" || return
  exec 8>"${A1_PROCESS_STATE_ROOT}/driver.lock" || return
  flock -x 8 || return
  "$@"
)

_a1_ensure_runtime() {
  local profile="${1:-normal}"
  local readonly_mode="${A1_READONLY:-0}"
  if [[ "${readonly_mode}" != 0 && "${readonly_mode}" != 1 ]]; then
    a1_fail "A1_READONLY must be 0 or 1."
    return 2
  fi
  if [[ ! -c "${SERIAL}" ]]; then
    a1_fail "A1 serial path is not a character device: ${SERIAL}"
    return 2
  fi
  if a1_process_is_running "${A1_RUNTIME_PROCESS}"; then
    local running mode state active_profile
    running="$(a1_runtime_status_fields)" || return
    read -r mode state active_profile <<<"${running}"
    if [[ "${mode}" == "${readonly_mode}" && "${active_profile}" == "${profile}" ]] &&
      a1_runtime_current && a1_telemetry_socket_ready; then
      return 0
    fi
    if [[ "${state}" != LOCKED ]]; then
      a1_fail "A1 relay is ${state}. Run just stop before replacing the driver."
      return 2
    fi
    a1_process_stop "${A1_RUNTIME_PROCESS}" "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S}" || return
  fi

  if ! a1_runtime_current; then
    a1_info "Building the A1 runtime."
    A1_BUILD_PYTHON="${A1_BUILD_PYTHON:-${PYTHON_BIN:-${ROOT}/.venv/bin/python}}" \
      "${ROOT}/scripts/runtime/build_a1_runtime.sh" --system-config "${SYSTEM_CONFIG_PATH}" || return
  fi
  local args=(
    --device "${SERIAL}" --urdf "${A1_URDF}" --profile "${profile}"
    --control-socket "${A1_PROCESS_STATE_ROOT}/a1-control.sock"
    --telemetry-socket "${A1_PROCESS_STATE_ROOT}/a1-telemetry.sock"
  )
  if [[ "${readonly_mode}" == 1 ]]; then
    args+=(--readonly)
  fi
  if ! a1_process_start "${A1_RUNTIME_PROCESS}" "${ROOT}" "${A1_RUNTIME_LOG}" \
    "${ROOT}/.cache/a1_runtime" "${args[@]}" 8>&- 9>&- </dev/null; then
    tail -n 30 "${A1_RUNTIME_LOG}" >&2 || true
    return 1
  fi
  local deadline=$((SECONDS + ${JOINT_FEEDBACK_STARTUP_TIMEOUT_S%.*}))
  until a1_runtime_status_fields >/dev/null 2>&1 && a1_telemetry_socket_ready; do
    if ! a1_process_is_running "${A1_RUNTIME_PROCESS}" || (( SECONDS >= deadline )); then
      tail -n 30 "${A1_RUNTIME_LOG}" >&2 || true
      _a1_stop_runtime "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S}" || true
      a1_fail "A1 control and telemetry did not become ready."
      return 1
    fi
    sleep 0.1
  done
}

a1_ensure_runtime() {
  a1_with_driver_lock _a1_ensure_runtime "$@"
}

_a1_ensure_telemetry() {
  if a1_process_is_running "${A1_RUNTIME_PROCESS}" || a1_telemetry_socket_ready; then
    return 0
  fi
  A1_READONLY=1 _a1_ensure_runtime
}

_a1_stop_runtime() {
  if [[ -n "${A1_CLEANUP_OWNER:-}" ]]; then
    local pid status readonly_mode state
    pid="$(_a1_process_read_pid "${A1_RUNTIME_PROCESS}")" || return 0
    a1_cleanup_owns_pid "${pid}" || return 0
    status="$(a1_runtime_status_fields)" || return 1
    read -r readonly_mode state _ <<<"${status}"
    if [[ "${state}" == ACTIVE || "${state}" == ARMING ]]; then
      a1_warn "A1 relay is ${state}. Leaving its driver running."
      return 1
    fi
  fi
  a1_process_stop "${A1_RUNTIME_PROCESS}" "$1" || return
  local control="${A1_PROCESS_STATE_ROOT}/a1-control.sock"
  local telemetry="${A1_PROCESS_STATE_ROOT}/a1-telemetry.sock"
  [[ -S "${control}" || -S "${telemetry}" ]] || return 0
  python3 - "${control}" "${telemetry}" <<'PY'
import fcntl
import os
from pathlib import Path
import socket
import stat
import sys

# The runtime listener locks the directory while it binds its sockets.
paths = [Path(arg) for arg in sys.argv[1:]]
fd = os.open(paths[0].parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
try:
    fcntl.flock(fd, fcntl.LOCK_EX)
    for path in paths:
        try:
            original = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISSOCK(original.st_mode) or original.st_uid != os.geteuid():
            continue
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.2)
            try:
                probe.connect(str(path))
            except (FileNotFoundError, TimeoutError, BlockingIOError):
                pass
            except ConnectionRefusedError:
                try:
                    current = path.lstat()
                except FileNotFoundError:
                    continue
                if (original.st_dev, original.st_ino) == (current.st_dev, current.st_ino):
                    path.unlink(missing_ok=True)
finally:
    os.close(fd)
PY
}

a1_stop_runtime() {
  [[ -d "${A1_PROCESS_STATE_ROOT}" ]] || return 0
  a1_with_driver_lock _a1_stop_runtime "$@"
}

a1_workspace_probe_host() {
  # The default wildcard listener is always probed over loopback.
  if [[ "${VISER_BIND}" == "0.0.0.0" ]]; then
    printf '%s\n' "127.0.0.1"
  else
    printf '%s\n' "${VISER_BIND}"
  fi
}

a1_workspace_is_ready() {
  a1_process_is_running "${A1_WORKSPACE_PROCESS}" || return
  curl --fail --silent --noproxy '*' --max-time 1 \
    "http://$(a1_workspace_probe_host):${VISER_PORT}/" >/dev/null
}

a1_telemetry_socket_ready() {
  PYTHONPATH="${ROOT}/src:${PYTHONPATH:-}" \
    "${PYTHON_BIN:-${ROOT}/.venv/bin/python}" -c '
from galaxea_a1_runtime.runtime.telemetry_ipc import TelemetryIpcClient
raise SystemExit(TelemetryIpcClient().poll() is None)
' >/dev/null 2>&1
}

a1_observability_locked() (
  mkdir -p -m 700 "${A1_PROCESS_STATE_ROOT}" || return
  exec 9>"${A1_PROCESS_STATE_ROOT}/observation.lock" || return
  flock -x 9 || return
  "$@"
)

_a1_start_viser() {
  if ! a1_process_is_running "${A1_RUNTIME_PROCESS}" &&
    ! a1_telemetry_socket_ready && [[ -c "${SERIAL}" ]]; then
    if ! a1_with_driver_lock _a1_ensure_telemetry; then
      a1_warn "A1 telemetry is unavailable. Starting Workspace independently."
    fi
  fi
  if a1_workspace_is_ready; then
    return 0
  fi
  if a1_process_is_running "${A1_WORKSPACE_PROCESS}"; then
    a1_process_stop "${A1_WORKSPACE_PROCESS}" "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S}" || return
  fi
  if timeout 1 bash -c '</dev/tcp/"$1"/"$2"' _ "$(a1_workspace_probe_host)" "${VISER_PORT}" 2>/dev/null; then
    a1_fail "Workspace port ${VISER_PORT} is already in use."
    return 2
  fi
  a1_process_start "${A1_WORKSPACE_PROCESS}" "${ROOT}" "${A1_WORKSPACE_LOG}" \
    env A1_PROCESS_STATE_ROOT="${A1_PROCESS_STATE_ROOT}" \
    "${ROOT}/.venv/bin/python" -m galaxea_a1_runtime.apps.teleop.telemetry \
    --config "${SYSTEM_CONFIG_PATH}" 9>&- || return

  local deadline=$((SECONDS + ${OBSERVABILITY_STARTUP_TIMEOUT_S%.*}))
  until a1_workspace_is_ready; do
    if ! a1_process_is_running "${A1_WORKSPACE_PROCESS}" || (( SECONDS >= deadline )); then
      tail -n 30 "${A1_WORKSPACE_LOG}" >&2 || true
      a1_process_stop "${A1_WORKSPACE_PROCESS}" "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S}" || true
      a1_fail "A1 Workspace did not become ready on ${VISER_BIND}:${VISER_PORT}."
      return 1
    fi
    sleep 0.25
  done
}

a1_start_viser() {
  if [[ "${OBSERVABILITY_ENABLED}" == "true" ]]; then
    a1_observability_locked _a1_start_viser
  fi
}
