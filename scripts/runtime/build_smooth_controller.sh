#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SYSTEM_CONFIG="${1:-${ROOT}/configs/system/a1.toml}"
OUT_DIR="${ROOT}/.cache/smooth_controller"
NATIVE_DIR="${ROOT}/scripts/runtime/native"
BIN="${OUT_DIR}/a1_smooth_controller"
MODEL_TXT="${OUT_DIR}/a1_model.txt"
RECEIPT="${OUT_DIR}/a1_smooth_controller.json"

PYTHON_BIN="${ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

source "${ROOT}/scripts/runtime/a1_config.sh"
a1_load_shell_config env \
  PYTHONPATH="${ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" -m galaxea_a1_runtime.configuration.system \
    --repo-root "${ROOT}" --shell "${SYSTEM_CONFIG}"

mkdir -p "${OUT_DIR}/gen_inc/signal_arm"

# 1. Export URDF inertials + System-ID control gains + speed profiles from Python single source of truth.
PYTHONPATH="${ROOT}:${PYTHONPATH:-}" "${PYTHON_BIN}" - "${SYSTEM_CONFIG}" "${MODEL_TXT}" <<'PYEOF'
import sys
from pathlib import Path
from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.kinematics.control_params import (
    DEFAULT_A1_CONTROL_PARAMS,
    export_native_model_text,
)
from galaxea_a1_runtime.kinematics.dynamics import A1DynamicsModel

cfg = load_system_config(Path(sys.argv[1]))
params = DEFAULT_A1_CONTROL_PARAMS
model = A1DynamicsModel.from_urdf(
    cfg.eef_ik.urdf,
    joint_names=cfg.joint_safety.names,
    lower_limits=cfg.joint_safety.lower_limits,
    upper_limits=cfg.joint_safety.upper_limits,
    extra_tip_payload_kg=params.wrist_extra_payload_kg,
    extra_tip_com_m=params.wrist_extra_com_m,
)
Path(sys.argv[2]).write_text(export_native_model_text(model, params))
print(f"Exported A1 dynamics + control params ({model.dof} DOF) -> {sys.argv[2]}")
PYEOF

# 2. Generate signal_arm/arm_control.h and compile C++ 500Hz controller inside Noetic image.
docker run --rm --network none \
  -u "$(id -u):$(id -g)" \
  -v "${ROOT}:/workspace:ro" \
  -v "${OUT_DIR}:/out:rw" \
  "${IMAGE}" \
  bash -c '
    set -euo pipefail
    export PYTHONPATH="/opt/ros/noetic/lib/python3/dist-packages"
    /usr/bin/python3 /opt/ros/noetic/lib/gencpp/gen_cpp.py \
      /workspace/third_party/A1_SDK/install/share/signal_arm/msg/arm_control.msg \
      -p signal_arm \
      -Istd_msgs:/opt/ros/noetic/share/std_msgs/msg \
      -Isignal_arm:/workspace/third_party/A1_SDK/install/share/signal_arm/msg \
      -e /opt/ros/noetic/share/gencpp -o /out/gen_inc/signal_arm
    g++ -O3 -std=c++17 -Wall -Wextra \
      -I/workspace/scripts/runtime/native \
      -I/out/gen_inc \
      -I/opt/ros/noetic/include \
      -I/usr/include/eigen3 \
      /workspace/scripts/runtime/native/a1_smooth_controller.cpp \
      -L/opt/ros/noetic/lib \
      -Wl,-rpath,/opt/ros/noetic/lib \
      -lroscpp -lrosconsole -lroscpp_serialization -lrostime -lpthread \
      -o /out/a1_smooth_controller
    /out/a1_smooth_controller --model /out/a1_model.txt --self-test
  '

# 3. Record build receipt hashing all native C++ headers/sources and Python param sources.
"${PYTHON_BIN}" - "${ROOT}" "${NATIVE_DIR}" "${BIN}" "${MODEL_TXT}" "${RECEIPT}" "${IMAGE}" <<'PYEOF'
import hashlib
import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
native_dir = Path(sys.argv[2])


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tree_sha256(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(str(p.relative_to(root)).encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


source_files = (
    list(native_dir.glob("*.hpp"))
    + list(native_dir.glob("*.cpp"))
    + [
        root / "galaxea_a1_runtime/kinematics/dynamics.py",
        root / "galaxea_a1_runtime/kinematics/control_params.py",
    ]
)

image_id = subprocess.check_output(
    ["docker", "image", "inspect", "-f", "{{.Id}}", sys.argv[6]], text=True
).strip()
receipt = {
    "source_sha256": tree_sha256(source_files),
    "binary_sha256": sha256(Path(sys.argv[3])),
    "model_sha256": sha256(Path(sys.argv[4])),
    "image_id": image_id,
}
Path(sys.argv[5]).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
print(f"Wrote build receipt -> {sys.argv[5]}")
PYEOF
