"""Pure-NumPy 3D Digital Twin FK & Fast LM-IK manager for Galaxea A1."""

from __future__ import annotations

import math
import threading
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from galaxea_a1_runtime.configuration.system import SystemConfig
from galaxea_a1_runtime.hardware.eef_ik import A1EefIkTargetRejected
from galaxea_a1_runtime.hardware.fast_ik import FastLmIkSolver
from galaxea_a1_runtime.kinematics.dynamics import (
    A1DynamicsModel,
    quaternion_from_rotation,
    rotation_from_axis_angle,
    rotation_from_rpy,
)

DEFAULT_HOME_Q_RAD = (0.0, 1.50, -1.25, -1.20, 0.50, 0.0)


def _parse_vec3(text: str | None) -> np.ndarray:
    if not text:
        return np.zeros(3, dtype=np.float64)
    vals = [float(x) for x in text.split()]
    return np.array(vals[:3], dtype=np.float64)


def _pose_wxyz(pos: np.ndarray, rot: np.ndarray) -> list[float]:
    qx, qy, qz, qw = quaternion_from_rotation(rot)
    return [
        round(float(pos[0]), 6),
        round(float(pos[1]), 6),
        round(float(pos[2]), 6),
        round(float(qw), 6),
        round(float(qx), 6),
        round(float(qy), 6),
        round(float(qz), 6),
    ]


class A1TwinManager:
    """Computes GLB link poses, FK checks, and Fast LM-IK for the unified 3D View."""

    def __init__(self, system: SystemConfig) -> None:
        self._lock = threading.Lock()
        self._joint_names = tuple(system.joint_safety.names)
        self._lower = np.asarray(system.joint_safety.lower_limits, dtype=np.float64)
        self._upper = np.asarray(system.joint_safety.upper_limits, dtype=np.float64)
        self._limits_deg = {
            "min": [round(math.degrees(float(v)), 1) for v in self._lower],
            "max": [round(math.degrees(float(v)), 1) for v in self._upper],
        }
        self._joint_labels = [f"J{i + 1}" for i in range(len(self._joint_names))]
        self._latest_q = np.asarray(DEFAULT_HOME_Q_RAD, dtype=np.float64)
        self._latest_live = False

        urdf_path = Path(system.eef_ik.urdf).resolve()
        self._model = A1DynamicsModel.from_urdf(
            urdf_path,
            joint_names=self._joint_names,
            lower_limits=self._lower,
            upper_limits=self._upper,
        )
        self._ik = FastLmIkSolver(
            system=system,
            urdf_path=urdf_path,
            joint_names=self._joint_names,
            lower_limits=self._lower,
            upper_limits=self._upper,
            position_tolerance_m=system.eef_ik.position_tolerance_m,
            orientation_tolerance_rad=system.eef_ik.orientation_tolerance_rad,
            max_solution_delta_rad=system.eef_ik.max_solution_delta_rad,
        )
        self._fixed_children = self._load_fixed_children(urdf_path)

    @staticmethod
    def _load_fixed_children(
        urdf_path: Path,
    ) -> dict[str, list[tuple[str, np.ndarray, np.ndarray]]]:
        root = ET.parse(urdf_path).getroot()
        children: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        for joint in root.findall("joint"):
            if joint.attrib.get("type") != "fixed":
                continue
            parent_el = joint.find("parent")
            child_el = joint.find("child")
            if parent_el is None or child_el is None:
                continue
            origin = joint.find("origin")
            xyz = _parse_vec3(origin.attrib.get("xyz") if origin is not None else None)
            rpy = _parse_vec3(origin.attrib.get("rpy") if origin is not None else None)
            rot = rotation_from_rpy(rpy)
            parent = parent_el.attrib["link"]
            child = child_el.attrib["link"]
            children.setdefault(parent, []).append((child, xyz, rot))
        return children

    def update_live_joints(self, q_rad: Sequence[float] | None) -> None:
        with self._lock:
            if q_rad is not None and len(q_rad) == len(self._joint_names):
                self._latest_q = np.clip(
                    np.asarray(q_rad, dtype=np.float64), self._lower, self._upper
                )
                self._latest_live = True
            else:
                self._latest_live = False

    def forward_kinematics_all(
        self, q_rad: Sequence[float]
    ) -> tuple[dict[str, list[float]], dict[str, Any]]:
        q = np.clip(np.asarray(q_rad, dtype=np.float64), self._lower, self._upper)
        transforms: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "base_link": (np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))
        }
        for idx, joint in enumerate(self._model.joints):
            p_pos, p_rot = transforms[joint.parent]
            j_pos = p_pos + p_rot @ joint.origin_xyz
            j_rot = (
                p_rot
                @ joint.origin_rot
                @ rotation_from_axis_angle(joint.axis, float(q[idx]))
            )
            transforms[joint.child] = (j_pos, j_rot)

        # Propagate fixed gripper finger links attached to arm_seg6
        queue = list(transforms.keys())
        while queue:
            parent = queue.pop(0)
            p_pos, p_rot = transforms[parent]
            for child, xyz, rot in self._fixed_children.get(parent, ()):
                c_pos = p_pos + p_rot @ xyz
                c_rot = p_rot @ rot
                transforms[child] = (c_pos, c_rot)
                queue.append(child)

        link_poses = {
            name: _pose_wxyz(pos, rot) for name, (pos, rot) in transforms.items()
        }
        tip_pos, tip_rot = transforms[self._model.joints[-1].child]
        qx, qy, qz, qw = quaternion_from_rotation(tip_rot)
        tcp = {
            "position": [round(float(v), 5) for v in tip_pos],
            "quat_wxyz": [
                round(float(qw), 5),
                round(float(qx), 5),
                round(float(qy), 5),
                round(float(qz), 5),
            ],
        }
        return link_poses, tcp

    def evaluate(self) -> dict[str, Any]:
        with self._lock:
            q = self._latest_q.copy()
            live = self._latest_live
        link_poses, tcp = self.forward_kinematics_all(q)
        return {
            "available": True,
            "pose_source": "live" if live else "home",
            "ik_backend": "smooth_lm_ik",
            "camera_position": [0.95, 0.72, 0.78],
            "camera_target": [0.15, 0.28, 0.0],
            "arms": {
                "arm": {
                    "label": "A1 Arm",
                    "joints": self._joint_labels,
                    "q_rad": [round(float(v), 5) for v in q],
                    "limits_deg": self._limits_deg,
                    "tcp": tcp,
                    "move_skill": "move_joints",
                    "move_arg_key": "q_rad",
                    "include_side": False,
                }
            },
            "link_poses": link_poses,
        }

    def solve_ik(self, payload: dict[str, Any]) -> dict[str, Any]:
        pos = payload.get("position")
        if not isinstance(pos, list) or len(pos) != 3:
            raise ValueError("position must be [x, y, z] in meters")
        target_xyz = [float(v) for v in pos]
        with self._lock:
            default_seed = self._latest_q.copy()
        seed_raw = payload.get("seed_q_rad")
        if isinstance(seed_raw, list) and len(seed_raw) == len(self._joint_names):
            seed_q = np.clip(
                np.asarray(seed_raw, dtype=np.float64), self._lower, self._upper
            )
        else:
            seed_q = default_seed

        quat_raw = payload.get("quat_xyzw")
        if isinstance(quat_raw, list) and len(quat_raw) == 4:
            target_quat_xyzw = [float(v) for v in quat_raw]
        else:
            t_mat, _ = self._model.fk_and_jacobian(seed_q)
            target_quat_xyzw = [
                float(v) for v in quaternion_from_rotation(t_mat[:3, :3])
            ]

        try:
            sol = self._ik.solve(
                seed_q,
                target_xyz,
                target_quat_xyzw,
                max_joint_delta_rad=math.pi,
            )
        except A1EefIkTargetRejected as exc:
            raise RuntimeError(str(exc)) from exc

        link_poses, tcp = self.forward_kinematics_all(sol.joint_positions)
        return {
            "ok": True,
            "converged": True,
            "arm": "arm",
            "q_rad": [round(float(v), 5) for v in sol.joint_positions],
            "tcp": tcp,
            "pos_err_mm": round(float(sol.position_error_m) * 1000.0, 3),
            "rot_err_deg": round(math.degrees(float(sol.orientation_error_rad)), 3),
            "link_poses": link_poses,
        }

    def check_fk(self, payload: dict[str, Any]) -> dict[str, Any]:
        arms = payload.get("arms")
        if not isinstance(arms, dict) or "arm" not in arms:
            raise ValueError("arms.arm joint vector is required")
        q_raw = arms["arm"]
        if not isinstance(q_raw, list) or len(q_raw) != len(self._joint_names):
            raise ValueError(f"arms.arm must contain {len(self._joint_names)} values")
        q = np.clip(np.asarray(q_raw, dtype=np.float64), self._lower, self._upper)
        link_poses, tcp = self.forward_kinematics_all(q)
        return {
            "ok": True,
            "arms": {"arm": {"tcp": tcp}},
            "link_poses": link_poses,
        }
