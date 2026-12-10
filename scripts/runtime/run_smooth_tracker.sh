#!/usr/bin/env bash
set -euo pipefail

STAGED_TOPIC="${1:?staged_command_topic required}"
JOINT_STATES_TOPIC="${2:?joint_states_topic required}"
TARGET_TOPIC="${3:?target_topic required}"
EE_TARGET_TOPIC="${4:?ee_target_topic required}"
EE_POSE_TOPIC="${5:?ee_pose_topic required}"
TRACKER_NODE="${6:?tracker_node required}"
TRACKING_MODE="${7:-standard}"
SYSTEM_CONFIG="${8:-/workspace/configs/system/a1.toml}"
SMOOTH_PROFILE="${9:-normal}"

roslaunch /workspace/scripts/runtime/robot_state_only.launch \
  "joint_states_topic:=${JOINT_STATES_TOPIC}" &
RSP_PID=$!

cleanup() {
  kill "${RSP_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

CPP_BIN="/workspace/.cache/smooth_controller/a1_smooth_controller"
CPP_MODEL="/workspace/.cache/smooth_controller/a1_model.txt"
if [[ -x "${CPP_BIN}" && -f "${CPP_MODEL}" && "${A1_FORCE_PY_SMOOTH:-0}" != "1" ]]; then
  exec "${CPP_BIN}" \
    --node-name "${TRACKER_NODE}" \
    --model "${CPP_MODEL}" \
    --profile "${SMOOTH_PROFILE}" \
    --staged-command-topic "${STAGED_TOPIC}" \
    --joint-states-topic "${JOINT_STATES_TOPIC}" \
    --target-topic "${TARGET_TOPIC}" \
    --ee-target-topic "${EE_TARGET_TOPIC}" \
    --ee-waypoints-topic "/a1_ee_waypoints" \
    --ee-pose-topic "${EE_POSE_TOPIC}" \
    --relay-status-topic "/a1_arm_relay_status"
fi

exec /workspace/scripts/runtime/smooth_joint_controller.py \
  --config "${SYSTEM_CONFIG}" \
  --node-name "${TRACKER_NODE}" \
  --staged-command-topic "${STAGED_TOPIC}" \
  --joint-states-topic "${JOINT_STATES_TOPIC}" \
  --target-topic "${TARGET_TOPIC}" \
  --ee-target-topic "${EE_TARGET_TOPIC}" \
  --ee-pose-topic "${EE_POSE_TOPIC}" \
  --tracking-mode "${TRACKING_MODE}" \
  --profile "${SMOOTH_PROFILE}"
