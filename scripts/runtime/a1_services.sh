#!/usr/bin/env bash
# Shared host and ROS service primitives for A1 runtime entrypoints.
# Callers own lifecycle, tracker selection, UI, and failure cleanup policy.

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/a1_processes.sh"

export A1_DRIVER_BACKEND="${A1_DRIVER_BACKEND:-native}"
A1_DRIVER_BACKEND="${A1_DRIVER_BACKEND,,}"
A1_DRIVER_BACKEND="${A1_DRIVER_BACKEND#"${A1_DRIVER_BACKEND%%[![:space:]]*}"}"
A1_DRIVER_BACKEND="${A1_DRIVER_BACKEND%"${A1_DRIVER_BACKEND##*[![:space:]]}"}"
export A1_PROCESS_STATE_ROOT
A1_NATIVE_PROCESS="a1-native-runtime"
A1_NATIVE_LOG="${A1_PROCESS_STATE_ROOT}/${A1_NATIVE_PROCESS}.log"
A1_ROS_PREFIX='source /opt/ros/noetic/setup.bash && source "${A1_SDK_ROOT}/install/setup.bash"'
A1_MANAGED_CONTAINER_LABEL='io.galaxea.a1-runtime.managed=true'
A1_CONTAINER_PYTHONPATH='/workspace:/opt/embodied_ops'
A1_OBSERVABILITY_PREFIX="${A1_OBSERVABILITY_PREFIX:-a1-observability}"
A1_OBSERVABILITY_ROSCORE_CONTAINER="${A1_OBSERVABILITY_PREFIX}-roscore"
A1_OBSERVABILITY_TELEMETRY_CONTAINER="${A1_OBSERVABILITY_PREFIX}-telemetry"
A1_WORKSPACE_PROCESS="a1-workspace"
A1_WORKSPACE_LOG="${A1_PROCESS_STATE_ROOT}/${A1_WORKSPACE_PROCESS}.log"

a1_require_runtime_value() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    a1_fail "Required runtime value ${name} is unset."
    return 2
  fi
}

a1_native_runtime_current() {
  local binary="${ROOT}/.cache/native/a1_native_runtime"
  local receipt="${ROOT}/.cache/native/a1_native_inputs"
  [[ -x "${binary}" && -f "${receipt}" && ! "${binary}" -nt "${receipt}" ]] || return 1
  [[ "$(<"${receipt}")" == "${SYSTEM_CONFIG_PATH}"$'\n'"${A1_NATIVE_URDF}" ]] || return 1
  local input
  for input in "${SYSTEM_CONFIG_PATH}" "${A1_NATIVE_URDF}" \
    "${ROOT}/scripts/runtime/build_native_runtime.sh" "${ROOT}/scripts/runtime/native/"*.{cpp,hpp} \
    "${ROOT}/galaxea_a1_runtime/configuration/"*.py "${ROOT}/galaxea_a1_runtime/kinematics/"*.py \
    "${ROOT}/galaxea_a1_runtime/constants.py"; do
    [[ -f "${input}" && ! "${input}" -nt "${binary}" ]] || return 1
  done
}

a1_native_status_fields() {
  PYTHONPATH="${ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN:-${ROOT}/.venv/bin/python}" -c '
from galaxea_a1_runtime.runtime.native_client import NativeA1Client, NativeA1Error
try:
    status = NativeA1Client().status()
except NativeA1Error as exc:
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

_a1_ensure_native_runtime() {
  local profile="${1:-normal}"
  local readonly_mode="${A1_NATIVE_READONLY:-0}"
  if [[ "${readonly_mode}" != 0 && "${readonly_mode}" != 1 ]]; then
    a1_fail "A1_NATIVE_READONLY must be 0 or 1."
    return 2
  fi
  if [[ ! -c "${SERIAL}" ]]; then
    a1_fail "A1 serial path is not a character device: ${SERIAL}"
    return 2
  fi
  if a1_process_is_running "${A1_NATIVE_PROCESS}"; then
    local running mode state active_profile
    running="$(a1_native_status_fields)" || return
    read -r mode state active_profile <<<"${running}"
    if [[ "${mode}" == "${readonly_mode}" && "${active_profile}" == "${profile}" ]] &&
      a1_native_runtime_current && a1_telemetry_socket_ready; then
      return 0
    fi
    if [[ "${state}" != LOCKED ]]; then
      a1_fail "Native A1 relay is ${state}. Run just stop before replacing the driver."
      return 2
    fi
    a1_process_stop "${A1_NATIVE_PROCESS}" "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S}" || return
  fi

  local ros_drivers=""
  if command -v docker >/dev/null 2>&1; then
    ros_drivers="$(docker ps --filter "label=${A1_MANAGED_CONTAINER_LABEL}" --filter 'name=-driver$' --format '{{.Names}}' 2>/dev/null || true)"
  fi
  if [[ -n "${ros_drivers}" ]]; then
    a1_fail "A ROS driver already owns A1: ${ros_drivers}. Run just stop before switching backends."
    return 2
  fi
  if ! a1_native_runtime_current; then
    a1_info "Building the native A1 runtime."
    "${ROOT}/scripts/runtime/build_native_runtime.sh" --system-config "${SYSTEM_CONFIG_PATH}" || return
  fi
  local args=(
    --device "${SERIAL}" --urdf "${A1_NATIVE_URDF}" --profile "${profile}"
    --control-socket "${A1_PROCESS_STATE_ROOT}/a1-native-control.sock"
    --telemetry-socket "${A1_PROCESS_STATE_ROOT}/a1-telemetry.sock"
  )
  if [[ "${readonly_mode}" == 1 ]]; then
    args+=(--readonly)
  fi
  if ! a1_process_start "${A1_NATIVE_PROCESS}" "${ROOT}" "${A1_NATIVE_LOG}" \
    "${ROOT}/.cache/native/a1_native_runtime" "${args[@]}" 8>&- 9>&- </dev/null; then
    tail -n 30 "${A1_NATIVE_LOG}" >&2 || true
    return 1
  fi
  local deadline=$((SECONDS + ${JOINT_FEEDBACK_STARTUP_TIMEOUT_S%.*}))
  until a1_native_status_fields >/dev/null 2>&1 && a1_telemetry_socket_ready; do
    if ! a1_process_is_running "${A1_NATIVE_PROCESS}" || (( SECONDS >= deadline )); then
      tail -n 30 "${A1_NATIVE_LOG}" >&2 || true
      _a1_stop_native_runtime "${OBSERVABILITY_SHUTDOWN_TIMEOUT_S}" || true
      a1_fail "Native A1 control and telemetry did not become ready."
      return 1
    fi
    sleep 0.1
  done
}

a1_ensure_native_runtime() {
  a1_with_driver_lock _a1_ensure_native_runtime "$@"
}

_a1_ensure_native_telemetry() {
  if a1_process_is_running "${A1_NATIVE_PROCESS}" || a1_telemetry_socket_ready; then
    return 0
  fi
  A1_NATIVE_READONLY=1 _a1_ensure_native_runtime
}

_a1_stop_native_runtime() {
  a1_process_stop "${A1_NATIVE_PROCESS}" "$1" || return
  local control="${A1_PROCESS_STATE_ROOT}/a1-native-control.sock"
  local telemetry="${A1_PROCESS_STATE_ROOT}/a1-telemetry.sock"
  [[ -S "${control}" || -S "${telemetry}" ]] || return 0
  python3 - "${control}" "${telemetry}" <<'PY'
import fcntl
import os
from pathlib import Path
import socket
import stat
import sys

# The native listener locks the directory while it binds its sockets.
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

a1_stop_native_runtime() {
  [[ -d "${A1_PROCESS_STATE_ROOT}" ]] || return 0
  a1_with_driver_lock _a1_stop_native_runtime "$@"
}

a1_preflight_container_host() {
  a1_require_runtime_value ROOT
  a1_require_runtime_value IMAGE
  if ! command -v docker >/dev/null 2>&1; then
    a1_fail "Docker CLI is not installed."
    return 2
  fi
  if ! docker info >/dev/null 2>&1; then
    a1_fail "Docker daemon is unavailable."
    return 2
  fi
  if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    a1_fail "Runtime image is missing: ${IMAGE}"
    return 2
  fi
  if [[ ! -d "${ROOT}/third_party/A1_SDK" ]]; then
    a1_fail "Vendored A1 SDK is missing under ${ROOT}/third_party/A1_SDK."
    return 2
  fi
}

a1_preflight_container_runtime() {
  a1_preflight_container_host || return
  a1_require_runtime_value SERIAL
  if [[ ! -c "${SERIAL}" ]]; then
    a1_fail "A1 serial path is not a character device: ${SERIAL}"
    return 2
  fi
}

a1_container_run() {
  if (( $# != 3 )); then
    a1_fail "a1_container_run expects <profile> <name> <command>."
    return 2
  fi
  local profile="$1"
  local name="$2"
  local command="$3"
  a1_require_runtime_value ROOT
  a1_require_runtime_value IMAGE
  local access_args=(--network host -v "${ROOT}:/workspace:ro")
  local environment_args=()
  case "${profile}" in
    core|relay)
      ;;
    driver)
      a1_require_runtime_value SERIAL
      access_args+=(--device "${SERIAL}:${SERIAL}")
      ;;
    tracker)
      access_args=(--network host --ipc host -v "${ROOT}:/workspace:rw")
      ;;
    output-writer)
      mkdir -p "${ROOT}/outputs"
      access_args=(
        --network host
        -v "${ROOT}:/workspace:ro"
        -v "${ROOT}/outputs:/workspace/outputs:rw"
      )
      ;;
    telemetry)
      mkdir -p -m 700 "${A1_PROCESS_STATE_ROOT}" || return
      access_args+=(
        -v "${A1_PROCESS_STATE_ROOT}:/run/galaxea-a1-runtime:rw"
      )
      environment_args+=(
        -e A1_PROCESS_STATE_ROOT=/run/galaxea-a1-runtime
        -e ROS_HOME=/tmp/a1-telemetry-ros
      )
      ;;
    *)
      a1_fail "Unknown A1 container profile: ${profile}"
      return 2
      ;;
  esac
  docker rm -f "${name}" >/dev/null 2>&1 || true
  local embodied_ops_dir=""
  if [[ -x "${ROOT}/.venv/bin/python" ]]; then
    embodied_ops_dir="$("${ROOT}/.venv/bin/python" -c 'import embodied_ops, pathlib; print(pathlib.Path(embodied_ops.__file__).resolve().parent)' 2>/dev/null || true)"
  fi
  local emb_mount_args=()
  if [[ -n "${embodied_ops_dir}" && -d "${embodied_ops_dir}" ]]; then
    emb_mount_args=(-v "${embodied_ops_dir}:/opt/embodied_ops/embodied_ops:ro")
  fi
  docker run -d \
    --name "${name}" \
    --label "${A1_MANAGED_CONTAINER_LABEL}" \
    "${access_args[@]}" \
    "${emb_mount_args[@]}" \
    -e A1_SDK_ROOT=/workspace/third_party/A1_SDK \
    -e "PYTHONPATH=${A1_CONTAINER_PYTHONPATH}" \
    "${environment_args[@]}" \
    "${IMAGE}" \
    bash -lc "${command}" \
    >/dev/null
}

a1_remove_runtime_containers() {
  docker rm -f "$@" >/dev/null 2>&1 || true
}

a1_remove_all_managed_containers() {
  if ! command -v docker >/dev/null 2>&1; then
    return 0
  fi
  local exclusions=("$@")
  local container_ids=()
  local removable_ids=()
  local listing
  if ! listing="$(docker ps -aq --filter "label=${A1_MANAGED_CONTAINER_LABEL}" 2>/dev/null)"; then
    a1_fail "Could not list managed A1 runtime containers."
    return 2
  fi
  mapfile -t container_ids <<<"${listing}"
  if (( ${#container_ids[@]} == 1 )) && [[ -z "${container_ids[0]}" ]]; then
    container_ids=()
  fi
  local container_id container_name exclusion excluded
  for container_id in "${container_ids[@]}"; do
    container_name="$(docker inspect --format '{{.Name}}' "${container_id}" 2>/dev/null)" || {
      a1_fail "Could not identify managed container ${container_id}."
      return 2
    }
    container_name="${container_name#/}"
    excluded=false
    for exclusion in "${exclusions[@]}"; do
      if [[ "${container_name}" == "${exclusion}" ]]; then
        excluded=true
        break
      fi
    done
    if [[ "${excluded}" != "true" ]]; then
      removable_ids+=("${container_id}")
    fi
  done
  if (( ${#removable_ids[@]} > 0 )); then
    if ! docker rm -f "${removable_ids[@]}" >/dev/null; then
      a1_fail "Could not remove every managed A1 runtime container."
      return 2
    fi
  fi
  if ! listing="$(docker ps -aq --filter "label=${A1_MANAGED_CONTAINER_LABEL}" 2>/dev/null)"; then
    a1_fail "Could not verify managed A1 runtime container shutdown."
    return 2
  fi
  if [[ -n "${listing}" ]]; then
    mapfile -t container_ids <<<"${listing}"
    for container_id in "${container_ids[@]}"; do
      container_name="$(docker inspect --format '{{.Name}}' "${container_id}" 2>/dev/null)" || return 2
      container_name="${container_name#/}"
      excluded=false
      for exclusion in "${exclusions[@]}"; do
        if [[ "${container_name}" == "${exclusion}" ]]; then
          excluded=true
          break
        fi
      done
      if [[ "${excluded}" != "true" ]]; then
        a1_fail "Managed A1 runtime container remains after shutdown: ${container_name}."
        return 2
      fi
    done
  fi
}

a1_container_is_running() {
  [[ "$(docker inspect --format '{{.State.Running}}' "$1" 2>/dev/null || true)" == "true" ]]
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
  PYTHONPATH="${ROOT}:${PYTHONPATH:-}" \
    "${PYTHON_BIN:-${ROOT}/.venv/bin/python}" -c '
from galaxea_a1_runtime.apps.observability.ipc import TelemetryIpcClient
raise SystemExit(TelemetryIpcClient().poll() is None)
' >/dev/null 2>&1
}

a1_ros_telemetry_is_ready() {
  a1_container_is_running "${A1_OBSERVABILITY_TELEMETRY_CONTAINER}" &&
    a1_telemetry_socket_ready
}

a1_telemetry_is_ready() {
  if [[ "${A1_DRIVER_BACKEND}" == ros1 ]]; then
    a1_ros_telemetry_is_ready
  else
    a1_telemetry_socket_ready
  fi
}

a1_observability_locked() (
  mkdir -p -m 700 "${A1_PROCESS_STATE_ROOT}" || return
  exec 9>"${A1_PROCESS_STATE_ROOT}/observation.lock" || return
  flock -x 9 || return
  "$@"
)

a1_stop_observability_roscore_if_unused() {
  if a1_container_is_running "${A1_OBSERVABILITY_TELEMETRY_CONTAINER}"; then
    return 0
  fi

  local active_name
  while IFS= read -r active_name; do
    [[ -z "${active_name}" ]] && continue
    if [[ "${active_name}" != "${A1_OBSERVABILITY_ROSCORE_CONTAINER}" ]]; then
      return 0
    fi
  done < <(
    docker ps \
      --filter "label=${A1_MANAGED_CONTAINER_LABEL}" \
      --format '{{.Names}}' 2>/dev/null || true
  )
  a1_remove_runtime_containers "${A1_OBSERVABILITY_ROSCORE_CONTAINER}"
}

a1_cleanup_shared_ros_nodes() {
  local ros_container
  ros_container="$(docker ps --format '{{.Names}}' | grep -E '^galaxea-a1-runtime-a1-noetic-run-' | head -n 1 || true)"
  if [[ -n "${ros_container}" ]]; then
    docker exec "${ros_container}" bash -lc \
      'source /opt/ros/noetic/setup.bash; rosnode cleanup <<< y >/dev/null 2>&1 || true' \
      >/dev/null 2>&1 || true
  fi
}

a1_ensure_roscore() {
  local container="$1"
  if timeout 1 bash -c '</dev/tcp/127.0.0.1/11311' >/dev/null 2>&1; then
    return 0
  fi
  a1_container_run core "${container}" "${A1_ROS_PREFIX} && exec roscore" || return
  a1_require_runtime_value ROS_MASTER_STARTUP_TIMEOUT_S
  local deadline=$((SECONDS + ${ROS_MASTER_STARTUP_TIMEOUT_S%.*}))
  until timeout 1 bash -c '</dev/tcp/127.0.0.1/11311' >/dev/null 2>&1; do
    if (( SECONDS >= deadline )); then
      a1_fail "ROS master did not start."
      return 2
    fi
    sleep 0.5
  done
}

a1_start_driver() {
  a1_with_driver_lock _a1_start_driver "$@"
}

_a1_start_driver() {
  local container="$1"
  a1_require_runtime_value SERIAL || return
  if a1_process_is_running "${A1_NATIVE_PROCESS}" || a1_native_status_fields >/dev/null 2>&1; then
    a1_fail "Native A1 runtime already owns the robot. Run just stop before switching backends."
    return 2
  fi
  local owners
  owners="$(docker ps --filter "label=${A1_MANAGED_CONTAINER_LABEL}" --filter 'name=-driver$' --format '{{.Names}}')" || return
  if [[ -n "${owners}" ]]; then
    a1_fail "An A1 driver already owns the robot: ${owners}"
    return 2
  fi
  a1_container_run driver "${container}" \
    "${A1_ROS_PREFIX} && exec roslaunch signal_arm single_arm_node.launch single_arm_serial_port_path:=${SERIAL}"
}

a1_require_running_container() {
  if (( $# != 2 )); then
    a1_fail "a1_require_running_container expects <container> <wait-description>."
    return 2
  fi
  local container="$1"
  local wait_description="$2"
  local state
  if ! state="$(docker inspect --format \
    '{{if .State.Running}}running{{else}}{{.State.Status}} (exit {{.State.ExitCode}}){{end}}' \
    "${container}" 2>/dev/null)"; then
    state="missing"
  fi
  if [[ "${state}" == "running" ]]; then
    return 0
  fi
  a1_fail "Container ${container} is ${state} while waiting for ${wait_description}."
  if [[ "${state}" != "missing" ]]; then
    a1_warn "Last ${A1_LOG_TAIL:-120} log lines from ${container}:"
    docker logs --tail "${A1_LOG_TAIL:-120}" "${container}" >&2 || true
  fi
  return 1
}

a1_wait_valid_joint_feedback() {
  local container="$1"
  local topic="$2"
  a1_require_runtime_value JOINT_FEEDBACK_STARTUP_TIMEOUT_S
  local deadline=$((SECONDS + ${JOINT_FEEDBACK_STARTUP_TIMEOUT_S%.*}))
  while (( SECONDS < deadline )); do
    if docker exec "${container}" bash -lc \
      "${A1_ROS_PREFIX}; timeout 2 rostopic echo -n1 '${topic}' | grep -Eq '^position: \\[[^]]+\\]'" \
      >/dev/null 2>&1; then
      return 0
    fi
    if ! a1_require_running_container "${container}" "non-empty ${topic}"; then
      return 1
    fi
    sleep 1
  done
  a1_fail "No non-empty ${topic} after ${JOINT_FEEDBACK_STARTUP_TIMEOUT_S}s."
  return 1
}

a1_wait_topic() {
  local container="$1"
  local topic="$2"
  a1_require_runtime_value TOPIC_STARTUP_TIMEOUT_S
  local deadline=$((SECONDS + ${TOPIC_STARTUP_TIMEOUT_S%.*}))
  while (( SECONDS < deadline )); do
    if docker exec "${container}" bash -lc \
      "${A1_ROS_PREFIX}; timeout 2 rostopic echo -n1 '${topic}' >/dev/null" \
      >/dev/null 2>&1; then
      return 0
    fi
    if ! a1_require_running_container "${container}" "a message on ${topic}"; then
      return 1
    fi
    sleep 1
  done
  a1_fail "No message on ${topic} after ${TOPIC_STARTUP_TIMEOUT_S}s."
  return 1
}

a1_start_command_relay() {
  local container="$1"
  a1_require_runtime_value SYSTEM_CONFIG_PATH
  a1_require_runtime_value ROOT
  local relative_config="${SYSTEM_CONFIG_PATH#${ROOT}/}"
  if [[ "${relative_config}" == "${SYSTEM_CONFIG_PATH}" ]]; then
    a1_fail "System config must be inside the repository for Docker: ${SYSTEM_CONFIG_PATH}"
    return 2
  fi
  a1_container_run relay "${container}" \
    "${A1_ROS_PREFIX} && exec /workspace/scripts/runtime/safe_arm_command_relay.py \
      --config '/workspace/${relative_config}'"
}

_a1_start_telemetry() {
  a1_ensure_roscore "${A1_OBSERVABILITY_ROSCORE_CONTAINER}" || return
  if a1_ros_telemetry_is_ready; then
    return 0
  fi

  local relative_config="${SYSTEM_CONFIG_PATH#"${ROOT}/"}"
  if [[ "${relative_config}" == "${SYSTEM_CONFIG_PATH}" ]]; then
    a1_fail "System config must be inside the repository for Docker: ${SYSTEM_CONFIG_PATH}"
    return 2
  fi
  local container="${A1_OBSERVABILITY_TELEMETRY_CONTAINER}"
  local container_config
  printf -v container_config '%q' "/workspace/${relative_config}"
  local run_as_user="setpriv --reuid=${UID} --regid=$(id -g) --clear-groups"
  # uv's interpreter symlink may target the image's root-only home.
  a1_container_run telemetry "${container}" "
    set -e
    ${A1_ROS_PREFIX}
    python=/opt/a1-python/bin/python3.12
    if ! ${run_as_user} test -x "\${python}"; then
      interpreter=\$(readlink -f "\${python}")
      cp -a "\${interpreter%/bin/*}" /opt/a1-telemetry-python
      chmod -R a+rX /opt/a1-telemetry-python
      python=/opt/a1-telemetry-python/bin/python3.12
      export PYTHONPATH="/opt/a1-python/lib/python3.12/site-packages:\${PYTHONPATH}"
    fi
    exec ${run_as_user} "\${python}" /workspace/scripts/apps/observability/legacy.py --config ${container_config}
  " || return
  local deadline=$((SECONDS + ${OBSERVABILITY_STARTUP_TIMEOUT_S%.*}))
  until a1_ros_telemetry_is_ready; do
    if ! a1_require_running_container "${container}" "Noetic telemetry IPC" ||
      (( SECONDS >= deadline )); then
      docker logs --tail 30 "${container}" >&2 || true
      a1_remove_runtime_containers "${container}"
      a1_fail "Noetic telemetry did not serve a snapshot."
      return 1
    fi
    sleep 0.25
  done
}

a1_start_telemetry() {
  if [[ "${OBSERVABILITY_ENABLED}" == "true" ]]; then
    a1_observability_locked _a1_start_telemetry
  fi
}

_a1_start_viser() {
  if [[ "${A1_DRIVER_BACKEND}" == ros1 ]]; then
    _a1_start_telemetry || return
  elif ! a1_process_is_running "${A1_NATIVE_PROCESS}" &&
    ! a1_telemetry_socket_ready && [[ -c "${SERIAL}" ]]; then
    if ! a1_with_driver_lock _a1_ensure_native_telemetry; then
      a1_warn "Native A1 telemetry is unavailable. Starting Workspace independently."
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
    "${ROOT}/.venv/bin/python" -m galaxea_a1_runtime.apps.teleop.viser_view \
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
