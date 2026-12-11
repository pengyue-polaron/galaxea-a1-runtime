#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out="${root}/.cache/native"
src="${root}/scripts/runtime/native"
python_bin="${A1_BUILD_PYTHON:-${root}/.venv/bin/python}"
eigen_dir="${EIGEN_INCLUDE_DIR:-/usr/include/eigen3}"
urdf=""
system_config="${root}/configs/system/a1.toml"
while (( $# > 0 )); do
  case "$1" in
    --urdf) urdf="$(realpath -- "${2:?--urdf requires a path}")" ;;
    --system-config) system_config="$(realpath -- "${2:?--system-config requires a path}")" ;;
    *) printf '%s\n' "usage: $0 [--urdf PATH] [--system-config PATH]" >&2; exit 2 ;;
  esac
  shift 2
done
if [[ ! -x "$python_bin" && -z "${A1_BUILD_PYTHON:-}" ]]; then
  python_bin=python3
fi
mkdir -p "$out"
build="$(mktemp -d "$out/.build.XXXXXX")"
trap 'rm -r -- "$build"' EXIT

cd "$root"
"$python_bin" -B - "$root" "$urdf" "$build/a1_native_config.hpp" "$system_config" "$build/a1_native_inputs" <<'PY'
import json
import sys
import xml.etree.ElementTree as ET
from math import isfinite
from pathlib import Path

from galaxea_a1_runtime.configuration.system import load_system_config
from galaxea_a1_runtime.constants import IDLE_TIMEOUT_CODE
from galaxea_a1_runtime.kinematics.control_params import (
    DEFAULT_A1_CONTROL_PARAMS,
    export_native_model_text,
)
from galaxea_a1_runtime.kinematics.dynamics import A1DynamicsModel

root = Path(sys.argv[1])
system_path = Path(sys.argv[4])
cfg = load_system_config(system_path, repo_root=root)
urdf = Path(sys.argv[2]) if sys.argv[2] else cfg.eef_ik.urdf
Path(sys.argv[5]).write_text(f"{system_path}\n{urdf}\n", encoding="utf-8")
params = DEFAULT_A1_CONTROL_PARAMS
if 0 not in cfg.relay.allowed_control_modes:
    raise ValueError("native MIT mode 0 must be allowed by the relay configuration")
model = A1DynamicsModel.from_urdf(
    urdf,
    joint_names=cfg.joint_safety.names,
    lower_limits=cfg.joint_safety.lower_limits,
    upper_limits=cfg.joint_safety.upper_limits,
    base_link=cfg.eef_ik.base_link,
    tip_link=cfg.eef_ik.tip_link,
    extra_tip_payload_kg=params.wrist_extra_payload_kg,
    extra_tip_com_m=params.wrist_extra_com_m,
)
if model.dof != 6:
    raise ValueError("A1 wire order requires six arm joints")
for j, parent in zip(model.joints, [cfg.eef_ik.base_link, *(j.child for j in model.joints)]):
    if j.parent != parent:
        raise ValueError("URDF arm joints must form the configured serial chain")
if model.joints[-1].child != cfg.eef_ik.tip_link:
    raise ValueError("URDF arm chain does not end at the configured tip")

def literal(value):
    return json.dumps(str(value), ensure_ascii=False)

def raw(value):
    if ')A1_MODEL"' in value:
        raise ValueError("input contains reserved C++ raw string delimiter")
    return 'R"A1_MODEL(' + value + ')A1_MODEL"'

def names(values):
    return ", ".join(literal(v) for v in values)

fixed = []
for joint in ET.parse(urdf).getroot().findall("joint"):
    if joint.attrib["type"] != "fixed":
        continue
    origin = joint.find("origin")
    xyz = origin.get("xyz", "0 0 0") if origin is not None else "0 0 0"
    rpy = origin.get("rpy", "0 0 0") if origin is not None else "0 0 0"
    vectors = [[float(x) for x in value.split()] for value in (xyz, rpy)]
    if any(len(v) != 3 or not all(map(isfinite, v)) for v in vectors):
        raise ValueError("invalid URDF fixed transform")
    fixed.append("{" + ", ".join([
        literal(joint.find("parent").attrib["link"]),
        literal(joint.find("child").attrib["link"]),
        *("{" + ", ".join(map(repr, v)) + "}" for v in vectors),
    ]) + "}")

lines = [
    "#pragma once",
    "#include <array>",
    "#include <cstdint>",
    "namespace a1_native_config {",
    f"inline constexpr char kDevice[] = {literal(cfg.host.a1_serial)};",
    f"inline constexpr char kUrdfPath[] = {literal(urdf.resolve())};",
    f"inline constexpr char kSystemPath[] = {literal(system_path)};",
    f"inline constexpr char kUrdfSource[] = {raw(urdf.read_text())};",
    f"inline constexpr char kSystemSource[] = {raw(system_path.read_text())};",
    f"inline constexpr char kModel[] = {raw(export_native_model_text(model, params))};",
    f"inline constexpr char kBaseLink[] = {literal(cfg.eef_ik.base_link)};",
    f"inline constexpr std::array<const char*, 6> kLinkNames{{{names(j.child for j in model.joints)}}};",
    "struct FixedTransform { const char* parent; const char* child; std::array<double, 3> xyz, rpy; };",
    f"inline constexpr std::array<FixedTransform, {len(fixed)}> kFixedTransforms"
    + "{{" + ", ".join(fixed) + "}};",
    f"inline constexpr double kInputAge = {cfg.relay.max_input_age_s!r};",
    f"inline constexpr double kStatusAge = {cfg.relay.max_status_age_s!r};",
    f"inline constexpr double kArmingTimeout = {cfg.relay.arming_timeout_s!r};",
    f"inline constexpr double kLeaseTimeout = {cfg.robot_service.lease_timeout_s!r};",
    f"inline constexpr double kAlignment = {cfg.joint_safety.initial_alignment_tolerance_rad!r};",
    f"inline constexpr double kGripperMin = {cfg.gripper.stroke_min_mm!r};",
    f"inline constexpr double kGripperMax = {cfg.gripper.stroke_max_mm!r};",
    f"inline constexpr std::uint32_t kGripperIgnore = {cfg.relay.gripper_ignored_error_mask};",
    f"inline constexpr std::uint32_t kIdleTimeout = {IDLE_TIMEOUT_CODE};",
    "}",
]
Path(sys.argv[3]).write_text("\n".join(lines) + "\n", encoding="utf-8")
PY

"${CXX:-g++}" -O3 -std=c++17 -fno-fast-math -ffp-contract=off \
  -I"$eigen_dir" -I"$build" -pthread -Wall -Wextra -Werror \
  -DA1_PROTOCOL_SELFTEST_NO_MAIN "$src/a1_native_runtime.cpp" \
  "$src/a1_protocol_selftest.cpp" -lutil -o "$build/a1_native_runtime"
"$build/a1_native_runtime" --self-test
touch "$build/a1_native_inputs"
mv -f -- "$build/a1_native_runtime" "$out/a1_native_runtime"
mv -f -- "$build/a1_native_inputs" "$out/a1_native_inputs"
