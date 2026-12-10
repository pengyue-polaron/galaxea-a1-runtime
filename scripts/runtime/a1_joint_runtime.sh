#!/usr/bin/env bash
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${ROOT}/scripts/runtime/a1_config.sh"
SYSTEM_CONFIG_PATH="${A1_SYSTEM_CONFIG_PATH:-}"
PREFIX="${A1_RUNTIME_PREFIX:-a1-joint-runtime}"
PYTHON_BIN="${ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi
if [[ "${1:-help}" != "stop" && "${1:-help}" != "logs" ]]; then
  config_args=(--repo-root "${ROOT}" --shell)
  if [[ -n "${SYSTEM_CONFIG_PATH}" ]]; then
    config_args+=("${SYSTEM_CONFIG_PATH}")
  fi
  a1_load_shell_config env \
    PYTHONPATH="${ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m galaxea_a1_runtime.configuration.system \
      "${config_args[@]}"
fi
DRIVER_CONTAINER="${PREFIX}-driver"
TRACKER_CONTAINER="${PREFIX}-joint-tracker-staged"
RELAY_CONTAINER="${PREFIX}-command-relay"
TRACKER_NODE="${A1_TRACKER_NODE:-${JOINT_TRACKER_NODE:-}}"
TRACKER_BACKEND="${A1_TRACKER_BACKEND:-smooth}"
TRACKING_MODE="${A1_TRACKING_MODE:-standard}"
SMOOTH_PROFILE="${A1_SMOOTH_PROFILE:-normal}"
source "${ROOT}/scripts/runtime/a1_services.sh"
ROSCORE_CONTAINER="${A1_OBSERVABILITY_ROSCORE_CONTAINER}"
OBSERVABILITY_CONTAINER="${A1_OBSERVABILITY_TELEMETRY_CONTAINER}"
FOXGLOVE_CONTAINER="${A1_OBSERVABILITY_FOXGLOVE_CONTAINER}"

stop_runtime() {
  a1_remove_runtime_containers \
    "${RELAY_CONTAINER}" \
    "${TRACKER_CONTAINER}" \
    "${DRIVER_CONTAINER}"
  a1_stop_observability_roscore_if_unused
  a1_cleanup_shared_ros_nodes
  a1_success "A1 joint execution runtime stopped."
}

a1_smooth_controller_up_to_date() {
  local bin="${ROOT}/.cache/smooth_controller/a1_smooth_controller"
  local model="${ROOT}/.cache/smooth_controller/a1_model.txt"
  local receipt="${ROOT}/.cache/smooth_controller/a1_smooth_controller.json"
  [[ -x "${bin}" && -f "${model}" && -f "${receipt}" ]] || return 1
  python3 - "${ROOT}" "${receipt}" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
receipt = json.loads(Path(sys.argv[2]).read_text())
native = root / "scripts/runtime/native"
files = (
    list(native.glob("*.hpp"))
    + list(native.glob("*.cpp"))
    + [
        root / "galaxea_a1_runtime/kinematics/dynamics.py",
        root / "galaxea_a1_runtime/kinematics/control_params.py",
    ]
)
h = hashlib.sha256()
for p in sorted(files):
    h.update(str(p.relative_to(root)).encode())
    h.update(b"\0")
    h.update(p.read_bytes())
    h.update(b"\0")
sys.exit(0 if receipt.get("source_sha256") == h.hexdigest() else 1)
PYEOF
}

start_services() {
  local startup_complete=0
  cleanup_failed_start() {
    if [[ "${startup_complete}" != "1" ]]; then
      a1_cleanup "Startup failed; stopping partial A1 joint runtime."
      stop_runtime >/dev/null
    fi
  }
  trap cleanup_failed_start ERR

  a1_info "Config: ${SYSTEM_CONFIG_PATH}"
  a1_preflight_container_runtime
  stop_runtime >/dev/null
  a1_step "0/4 Ensuring persistent shared ROS master"
  a1_ensure_roscore "${ROSCORE_CONTAINER}"

  a1_step "1/4 Starting A1 driver"
  a1_start_driver "${DRIVER_CONTAINER}"
  a1_wait_valid_joint_feedback "${DRIVER_CONTAINER}" "${JOINT_STATES_TOPIC}"

  a1_step "2/4 Starting isolated joint tracker (backend=${TRACKER_BACKEND}, profile=${SMOOTH_PROFILE})"
  if [[ "${TRACKER_BACKEND}" == "smooth" ]]; then
    if ! a1_smooth_controller_up_to_date; then
      a1_info "Building 500Hz C++ smooth controller (missing or source changed)..."
      "${ROOT}/scripts/runtime/build_smooth_controller.sh" "${SYSTEM_CONFIG_PATH}"
    fi
    local relative_config="${SYSTEM_CONFIG_PATH#${ROOT}/}"
    a1_container_run tracker "${TRACKER_CONTAINER}" \
      "${A1_ROS_PREFIX} && exec /workspace/scripts/runtime/run_smooth_tracker.sh ${STAGED_TOPIC} ${JOINT_STATES_TOPIC} ${JOINT_TARGET_TOPIC} ${EEF_TARGET_TOPIC} ${EEF_POSE_TOPIC} ${JOINT_TRACKER_NODE_NAME} ${TRACKING_MODE} /workspace/${relative_config} ${SMOOTH_PROFILE}"
  elif [[ "${TRACKER_BACKEND}" == "vendor" ]]; then
    a1_container_run tracker "${TRACKER_CONTAINER}" \
      "${A1_ROS_PREFIX} && exec roslaunch /workspace/scripts/runtime/joint_tracker_staged.launch staged_command_topic:=${STAGED_TOPIC} joint_states_topic:=${JOINT_STATES_TOPIC} target_topic:=${JOINT_TARGET_TOPIC} ee_pose_topic:=${EEF_POSE_TOPIC} tracker_node:=${JOINT_TRACKER_NODE_NAME} tracking_mode:=${TRACKING_MODE}"
  else
    a1_fail "Unknown A1_TRACKER_BACKEND: ${TRACKER_BACKEND} (expected smooth or vendor)"
    exit 2
  fi
  a1_wait_topic "${TRACKER_CONTAINER}" "${EEF_POSE_TOPIC}"

  a1_step "3/4 Starting fail-closed relay (LOCKED)"
  a1_start_command_relay "${RELAY_CONTAINER}"
  a1_wait_topic "${RELAY_CONTAINER}" "${RELAY_STATUS_TOPIC}"

  a1_step "4/4 Starting scoped Foxglove observability"
  a1_start_observability

  a1_success "Joint runtime services ready; relay remains LOCKED"
  startup_complete=1
  trap - ERR
}

observe_driver() {
  a1_preflight_container_runtime
  local container="a1-feedback-${BASHPID}-driver"
  cleanup_driver() {
    local status=$?
    trap - EXIT HUP INT TERM
    if ! docker rm -f "${container}" >/dev/null 2>&1; then
      local remaining
      if ! remaining="$(docker ps -aq --filter "name=^/${container}$")" || [[ -n "${remaining}" ]]; then
        a1_fail "Could not remove the A1 feedback driver."
        status=1
      fi
    fi
    exit "${status}"
  }
  trap cleanup_driver EXIT
  trap 'exit 129' HUP
  trap 'exit 130' INT
  trap 'exit 143' TERM

  a1_ensure_roscore "${ROSCORE_CONTAINER}"
  a1_step "Starting A1 driver for feedback."
  a1_start_driver "${container}"
  a1_wait_valid_joint_feedback "${container}" "${JOINT_STATES_TOPIC}"
  a1_success "A1 joint feedback is available."
  docker wait "${container}" >/dev/null &
  wait "$!"
  a1_fail "The A1 feedback driver exited."
  exit 1
}

doctor() {
  local args=("$@")
  PYTHONPATH="${ROOT}/third_party/A1_SDK/install/lib/python3/dist-packages:${ROOT}/.cache/ros1_python_overlay:${PYTHONPATH:-}" \
    uv run --frozen --project "${ROOT}" python "${ROOT}/scripts/runtime/a1_runtime_doctor.py" \
      --system-config "${SYSTEM_CONFIG_PATH}" \
      --tracker-node "${TRACKER_NODE}" \
      "${args[@]}"
}

status() {
  a1_info "Joint runtime containers"
  docker ps -a --format '{{.Names}}\t{{.Status}}' |
    grep -E "^${PREFIX}-" || a1_info "No ${PREFIX}-* containers."
  echo
  doctor
}

logs() {
  for name in "${DRIVER_CONTAINER}" "${TRACKER_CONTAINER}" "${RELAY_CONTAINER}" \
    "${OBSERVABILITY_CONTAINER}" "${FOXGLOVE_CONTAINER}" "${ROSCORE_CONTAINER}"; do
    a1_info "Logs: ${name}"
    docker logs --tail "${A1_LOG_TAIL:-120}" "${name}" 2>&1 || true
  done
}

eef_nudge() {
  PYTHONPATH="${ROOT}/third_party/A1_SDK/install/lib/python3/dist-packages:${ROOT}/.cache/ros1_python_overlay:${PYTHONPATH:-}" \
    uv run --frozen --project "${ROOT}" python "${ROOT}/scripts/runtime/eef_nudge.py" \
      --config "${SYSTEM_CONFIG_PATH}" \
      "$@"
}

smooth_bench() {
  PYTHONPATH="${ROOT}/third_party/A1_SDK/install/lib/python3/dist-packages:${ROOT}/.cache/ros1_python_overlay:${PYTHONPATH:-}" \
    uv run --frozen --project "${ROOT}" python "${ROOT}/scripts/runtime/smooth_bench.py" \
      --config "${SYSTEM_CONFIG_PATH}" \
      "$@"
}

smooth_goto() {
  PYTHONPATH="${ROOT}/third_party/A1_SDK/install/lib/python3/dist-packages:${ROOT}/.cache/ros1_python_overlay:${PYTHONPATH:-}" \
    uv run --frozen --project "${ROOT}" python "${ROOT}/scripts/runtime/smooth_goto.py" \
      --config "${SYSTEM_CONFIG_PATH}" \
      "$@"
}

case "${1:-help}" in
  start|services)
    start_services
    ;;
  observe-driver)
    observe_driver
    ;;
  stop)
    stop_runtime
    ;;
  doctor)
    shift
    doctor "$@"
    ;;
  status)
    status
    ;;
  logs)
    logs
    ;;
  eef-nudge)
    shift
    eef_nudge "$@"
    ;;
  goto)
    shift
    smooth_goto "$@"
    ;;
  pilot)
    shift
    smooth_goto --interactive --execute "$@"
    ;;
  build-smooth)
    "${ROOT}/scripts/runtime/build_smooth_controller.sh" "${SYSTEM_CONFIG_PATH}"
    ;;
  bench)
    shift
    smooth_bench "$@"
    ;;
  *)
    a1_usage "$0 <start|services|observe-driver|stop|doctor|status|logs|eef-nudge|goto|pilot|bench|build-smooth>"
    cat <<EOF
  start         Start ROS master, A1 driver, isolated joint tracker, and locked relay
  services      Alias for start
  observe-driver  Show joint feedback until interrupted
  stop          Stop A1 joint execution runtime containers
  doctor        Layered health check; add --require-execution after a target is staged
  status        Containers and doctor summary
  logs          Tail runtime logs
  eef-nudge     Interactive staged EEF-to-IK nudge tool; pass --execute to move hardware
  goto          Smooth SE(3)/joint move preview (add --execute to move; supports --tcp, --waypoints)
  pilot         Interactive live coordinate/waypoint/gripper pilot REPL
  bench         Live mid-air smoothness benchmark across speed profiles (pass --execute)
  build-smooth  Compile and self-test the native 500 Hz C++ smooth controller

Environment:
  A1_SYSTEM_CONFIG_PATH=${SYSTEM_CONFIG_PATH}
  A1_RUNTIME_PREFIX=${PREFIX}
  A1_TRACKER_NODE=${TRACKER_NODE}
  A1_TRACKER_BACKEND=${TRACKER_BACKEND}
  A1_SMOOTH_PROFILE=${SMOOTH_PROFILE}
EOF
    if [[ "${1:-help}" != "help" && "${1:-}" != "-h" && "${1:-}" != "--help" ]]; then
      a1_fail "Unknown joint-runtime command: ${1:-}"
      exit 2
    fi
    ;;
esac
