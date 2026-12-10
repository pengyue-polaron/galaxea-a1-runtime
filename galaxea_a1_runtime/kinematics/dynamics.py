"""Dependency-free URDF kinematics, geometric Jacobian, and RNEA dynamics.

Provides exact forward kinematics, 6x6 base-frame geometric Jacobian, and
Recursive Newton-Euler Algorithm (RNEA) inverse dynamics for the 6-DOF
Galaxea A1 serial chain. Pure NumPy; no ROS imports or hardware IO.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GRAVITY_WORLD = np.array([0.0, 0.0, -9.81], dtype=np.float64)


@dataclass(frozen=True)
class RigidBodyInertial:
    """Link inertial parameters expressed in the link frame."""

    mass: float
    com: np.ndarray  # (3,) center of mass in link frame
    inertia_com: np.ndarray  # (3, 3) inertia tensor about CoM in link frame


@dataclass(frozen=True)
class DynamicsJoint:
    """One revolute joint and its merged child rigid body."""

    name: str
    parent: str
    child: str
    origin_xyz: np.ndarray  # (3,)
    origin_rot: np.ndarray  # (3, 3)
    axis: np.ndarray  # (3,) unit vector in joint/child frame
    lower: float
    upper: float
    effort_limit: float
    velocity_limit: float
    inertial: RigidBodyInertial


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def rotation_from_rpy(rpy: Sequence[float]) -> np.ndarray:
    roll, pitch, yaw = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rotation_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    k = _skew(axis)
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def rotation_from_quaternion(quat_xyzw: Sequence[float]) -> np.ndarray:
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("Quaternion has near-zero norm")
    x, y, z, w = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quaternion_from_rotation(rot: np.ndarray) -> np.ndarray:
    """Return unit quaternion (x, y, z, w) with w >= 0."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    k = (
        np.array(
            [
                [
                    r[0, 0] - r[1, 1] - r[2, 2],
                    r[1, 0] + r[0, 1],
                    r[2, 0] + r[0, 2],
                    r[2, 1] - r[1, 2],
                ],
                [
                    r[1, 0] + r[0, 1],
                    r[1, 1] - r[0, 0] - r[2, 2],
                    r[2, 1] + r[1, 2],
                    r[0, 2] - r[2, 0],
                ],
                [
                    r[2, 0] + r[0, 2],
                    r[2, 1] + r[1, 2],
                    r[2, 2] - r[0, 0] - r[1, 1],
                    r[1, 0] - r[0, 1],
                ],
                [
                    r[2, 1] - r[1, 2],
                    r[0, 2] - r[2, 0],
                    r[1, 0] - r[0, 1],
                    np.trace(r),
                ],
            ],
            dtype=np.float64,
        )
        / 3.0
    )
    _, vecs = np.linalg.eigh(k)
    q = vecs[:, -1]
    if q[3] < 0.0:
        q = -q
    return q / np.linalg.norm(q)


def rotation_log(rot: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3) rotation vector (rad)."""
    r = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    cos_theta = float(np.clip(0.5 * (np.trace(r) - 1.0), -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-7:
        return 0.5 * np.array(
            [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
            dtype=np.float64,
        )
    if np.pi - theta < 1e-4:
        # Stable extraction near pi
        diag = np.clip(0.5 * (np.diag(r) + 1.0), 0.0, 1.0)
        axis = np.sqrt(diag)
        idx = int(np.argmax(axis))
        for j in range(3):
            if j != idx and r[idx, j] < 0.0:
                axis[j] = -axis[j]
        axis_norm = float(np.linalg.norm(axis))
        if axis_norm > 1e-12:
            return theta * (axis / axis_norm)
    return (theta / (2.0 * np.sin(theta))) * np.array(
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]],
        dtype=np.float64,
    )


def slerp_quaternion(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    """Shortest-path spherical linear interpolation between unit quaternions."""
    a = np.asarray(q0, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = np.asarray(q1, dtype=np.float64)
    b = b / np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.99995:
        out = a + s * (b - a)
        return out / np.linalg.norm(out)
    theta = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    sin_t = np.sin(theta)
    out = (np.sin((1.0 - s) * theta) / sin_t) * a + (np.sin(s * theta) / sin_t) * b
    return out / np.linalg.norm(out)


def _merge_inertials(
    base: RigidBodyInertial,
    extra: RigidBodyInertial,
    rot_base_extra: np.ndarray,
    pos_base_extra: np.ndarray,
) -> RigidBodyInertial:
    """Combine two rigid bodies expressed in the base link frame."""
    m1 = base.mass
    m2 = extra.mass
    m_tot = m1 + m2
    if m_tot <= 0.0:
        return RigidBodyInertial(0.0, np.zeros(3), np.zeros((3, 3)))
    c1 = base.com
    c2 = rot_base_extra @ extra.com + pos_base_extra
    c_tot = (m1 * c1 + m2 * c2) / m_tot

    def _shift(inertia_c: np.ndarray, mass: float, delta: np.ndarray) -> np.ndarray:
        return inertia_c + mass * (
            float(np.dot(delta, delta)) * np.eye(3) - np.outer(delta, delta)
        )

    i1 = _shift(base.inertia_com, m1, c1 - c_tot)
    i2_rot = rot_base_extra @ extra.inertia_com @ rot_base_extra.T
    i2 = _shift(i2_rot, m2, c2 - c_tot)
    return RigidBodyInertial(mass=m_tot, com=c_tot, inertia_com=i1 + i2)


def _parse_vec3(elem: ET.Element | None, attr: str, default: str) -> np.ndarray:
    raw = default if elem is None else elem.get(attr, default)
    vec = np.fromstring(raw, dtype=np.float64, sep=" ")
    if vec.shape != (3,):
        raise ValueError(f"Invalid 3-vector for {attr}: {raw!r}")
    return vec


def _parse_link_inertial(link_elem: ET.Element) -> RigidBodyInertial:
    ine = link_elem.find("inertial")
    if ine is None:
        return RigidBodyInertial(0.0, np.zeros(3), np.zeros((3, 3)))
    mass_elem = ine.find("mass")
    mass = float(mass_elem.attrib["value"]) if mass_elem is not None else 0.0
    origin = ine.find("origin")
    com = _parse_vec3(origin, "xyz", "0 0 0")
    rpy = _parse_vec3(origin, "rpy", "0 0 0")
    rot_i = rotation_from_rpy(rpy)
    iner = ine.find("inertia")
    if iner is None:
        i_mat = np.zeros((3, 3), dtype=np.float64)
    else:
        ixx = float(iner.attrib.get("ixx", "0"))
        ixy = float(iner.attrib.get("ixy", "0"))
        ixz = float(iner.attrib.get("ixz", "0"))
        iyy = float(iner.attrib.get("iyy", "0"))
        iyz = float(iner.attrib.get("iyz", "0"))
        izz = float(iner.attrib.get("izz", "0"))
        i_mat = np.array(
            [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]],
            dtype=np.float64,
        )
        i_mat = rot_i @ i_mat @ rot_i.T
    return RigidBodyInertial(mass=mass, com=com, inertia_com=i_mat)


class A1DynamicsModel:
    """Analytical FK, geometric Jacobian, and RNEA inverse dynamics for A1."""

    def __init__(
        self,
        joints: Sequence[DynamicsJoint],
        *,
        base_link: str = "base_link",
        tip_link: str = "arm_seg6",
        gravity: np.ndarray = GRAVITY_WORLD,
    ) -> None:
        self.joints = tuple(joints)
        self.dof = len(self.joints)
        self.base_link = base_link
        self.tip_link = tip_link
        self.gravity = np.asarray(gravity, dtype=np.float64).reshape(3)
        self.joint_names = tuple(j.name for j in self.joints)
        self.lower_limits = np.array([j.lower for j in self.joints], dtype=np.float64)
        self.upper_limits = np.array([j.upper for j in self.joints], dtype=np.float64)
        self.effort_limits = np.array(
            [j.effort_limit for j in self.joints], dtype=np.float64
        )
        self.velocity_limits = np.array(
            [j.velocity_limit for j in self.joints], dtype=np.float64
        )

    @classmethod
    def from_urdf(
        cls,
        urdf_path: Path,
        *,
        joint_names: Sequence[str],
        lower_limits: Sequence[float] | None = None,
        upper_limits: Sequence[float] | None = None,
        base_link: str = "base_link",
        tip_link: str = "arm_seg6",
        extra_tip_payload_kg: float = 0.0,
        extra_tip_com_m: Sequence[float] = (0.0, 0.0, 0.04),
    ) -> A1DynamicsModel:
        root = ET.parse(Path(urdf_path).expanduser().resolve()).getroot()
        link_inertials: dict[str, RigidBodyInertial] = {
            lk.attrib["name"]: _parse_link_inertial(lk) for lk in root.findall("link")
        }
        joints_by_name = {j.attrib["name"]: j for j in root.findall("joint")}
        fixed_children: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
        for j in root.findall("joint"):
            if j.attrib.get("type") == "fixed":
                parent = j.find("parent").attrib["link"]
                child = j.find("child").attrib["link"]
                origin = j.find("origin")
                xyz = _parse_vec3(origin, "xyz", "0 0 0")
                rot = rotation_from_rpy(_parse_vec3(origin, "rpy", "0 0 0"))
                fixed_children.setdefault(parent, []).append((child, rot, xyz))

        def _collect_fixed_body(link_name: str) -> RigidBodyInertial:
            body = link_inertials.get(
                link_name, RigidBodyInertial(0.0, np.zeros(3), np.zeros((3, 3)))
            )
            for child_name, rot_pc, pos_pc in fixed_children.get(link_name, []):
                child_body = _collect_fixed_body(child_name)
                body = _merge_inertials(body, child_body, rot_pc, pos_pc)
            return body

        dyn_joints: list[DynamicsJoint] = []
        for idx, name in enumerate(joint_names):
            je = joints_by_name.get(name)
            if je is None or je.attrib.get("type") != "revolute":
                raise ValueError(f"URDF missing revolute joint {name!r}")
            parent = je.find("parent").attrib["link"]
            child = je.find("child").attrib["link"]
            origin = je.find("origin")
            xyz = _parse_vec3(origin, "xyz", "0 0 0")
            rot = rotation_from_rpy(_parse_vec3(origin, "rpy", "0 0 0"))
            axis = _parse_vec3(je.find("axis"), "xyz", "0 0 1")
            axis = axis / float(np.linalg.norm(axis))
            lim = je.find("limit")
            lo = (
                float(lower_limits[idx])
                if lower_limits is not None
                else float(lim.attrib.get("lower", "-3.1416"))
                if lim is not None
                else -3.1416
            )
            hi = (
                float(upper_limits[idx])
                if upper_limits is not None
                else float(lim.attrib.get("upper", "3.1416"))
                if lim is not None
                else 3.1416
            )
            eff = float(lim.attrib.get("effort", "10.0")) if lim is not None else 10.0
            vel = float(lim.attrib.get("velocity", "6.0")) if lim is not None else 6.0
            body = _collect_fixed_body(child)
            if child == tip_link and extra_tip_payload_kg > 0.0:
                payload = RigidBodyInertial(
                    mass=float(extra_tip_payload_kg),
                    com=np.asarray(extra_tip_com_m, dtype=np.float64).reshape(3),
                    inertia_com=np.zeros((3, 3), dtype=np.float64),
                )
                body = _merge_inertials(body, payload, np.eye(3), np.zeros(3))
            dyn_joints.append(
                DynamicsJoint(
                    name=name,
                    parent=parent,
                    child=child,
                    origin_xyz=xyz,
                    origin_rot=rot,
                    axis=axis,
                    lower=lo,
                    upper=hi,
                    effort_limit=eff,
                    velocity_limit=vel,
                    inertial=body,
                )
            )
        return cls(dyn_joints, base_link=base_link, tip_link=tip_link)

    def link_transforms(self, q: Sequence[float]) -> list[np.ndarray]:
        """Return 4x4 world-to-link transforms for each revolute joint child."""
        qv = np.asarray(q, dtype=np.float64).reshape(self.dof)
        transforms: list[np.ndarray] = []
        t_cur = np.eye(4, dtype=np.float64)
        for j, angle in zip(self.joints, qv):
            t_orig = np.eye(4, dtype=np.float64)
            t_orig[:3, :3] = j.origin_rot
            t_orig[:3, 3] = j.origin_xyz
            t_rot = np.eye(4, dtype=np.float64)
            t_rot[:3, :3] = rotation_from_axis_angle(j.axis, float(angle))
            t_cur = t_cur @ t_orig @ t_rot
            transforms.append(t_cur.copy())
        return transforms

    def forward_kinematics(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Return (xyz, quat_xyzw) of tip_link in base_link frame."""
        t_ee = self.link_transforms(q)[-1]
        return t_ee[:3, 3].copy(), quaternion_from_rotation(t_ee[:3, :3])

    def forward_matrix(self, q: Sequence[float]) -> np.ndarray:
        """Return 4x4 homogeneous transform of tip_link in base_link frame."""
        return self.link_transforms(q)[-1]

    def fk_and_jacobian(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Return (T_ee (4x4), J (6x6)) where J = [J_v; J_w] in base_link frame."""
        transforms = self.link_transforms(q)
        t_ee = transforms[-1]
        p_ee = t_ee[:3, 3]
        jac = np.zeros((6, self.dof), dtype=np.float64)
        for i, (j, t_i) in enumerate(zip(self.joints, transforms)):
            z_i = t_i[:3, :3] @ j.axis
            p_i = t_i[:3, 3]
            jac[:3, i] = np.cross(z_i, p_ee - p_i)
            jac[3:, i] = z_i
        return t_ee, jac

    def rnea(
        self,
        q: Sequence[float],
        dq: Sequence[float] | None = None,
        ddq: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Exact Recursive Newton-Euler inverse dynamics torque (Nm)."""
        qv = np.asarray(q, dtype=np.float64).reshape(self.dof)
        dqv = (
            np.zeros(self.dof, dtype=np.float64)
            if dq is None
            else np.asarray(dq, dtype=np.float64).reshape(self.dof)
        )
        ddqv = (
            np.zeros(self.dof, dtype=np.float64)
            if ddq is None
            else np.asarray(ddq, dtype=np.float64).reshape(self.dof)
        )

        n = self.dof
        r_prev_to_cur: list[np.ndarray] = []  # ^{i-1}R_i
        p_prev_to_cur: list[np.ndarray] = []  # ^{i-1}p_i
        w = [np.zeros(3, dtype=np.float64) for _ in range(n)]
        dw = [np.zeros(3, dtype=np.float64) for _ in range(n)]
        a = [np.zeros(3, dtype=np.float64) for _ in range(n)]
        f_iner = [np.zeros(3, dtype=np.float64) for _ in range(n)]
        n_iner = [np.zeros(3, dtype=np.float64) for _ in range(n)]

        w_prev = np.zeros(3, dtype=np.float64)
        dw_prev = np.zeros(3, dtype=np.float64)
        a_prev = -self.gravity.copy()  # Base upward acceleration encodes gravity.

        # Forward recursion
        for i, j in enumerate(self.joints):
            r_i = j.origin_rot @ rotation_from_axis_angle(j.axis, float(qv[i]))
            p_i = j.origin_xyz
            r_prev_to_cur.append(r_i)
            p_prev_to_cur.append(p_i)
            rt = r_i.T

            w_p_in_i = rt @ w_prev
            dw_p_in_i = rt @ dw_prev
            z_i = j.axis
            dqi = float(dqv[i])
            ddqi = float(ddqv[i])

            wi = w_p_in_i + dqi * z_i
            dwi = dw_p_in_i + np.cross(w_p_in_i, dqi * z_i) + ddqi * z_i
            ai = rt @ (
                a_prev
                + np.cross(dw_prev, p_i)
                + np.cross(w_prev, np.cross(w_prev, p_i))
            )

            body = j.inertial
            a_ci = ai + np.cross(dwi, body.com) + np.cross(wi, np.cross(wi, body.com))
            f_iner[i] = body.mass * a_ci
            n_iner[i] = body.inertia_com @ dwi + np.cross(wi, body.inertia_com @ wi)

            w[i], dw[i], a[i] = wi, dwi, ai
            w_prev, dw_prev, a_prev = wi, dwi, ai

        # Backward recursion
        tau = np.zeros(n, dtype=np.float64)
        f_next = np.zeros(3, dtype=np.float64)
        n_next = np.zeros(3, dtype=np.float64)
        for i in range(n - 1, -1, -1):
            body = self.joints[i].inertial
            if i == n - 1:
                f_i = f_iner[i]
                n_i = n_iner[i] + np.cross(body.com, f_iner[i])
            else:
                r_next = r_prev_to_cur[i + 1]
                p_next = p_prev_to_cur[i + 1]
                f_rot = r_next @ f_next
                f_i = f_iner[i] + f_rot
                n_i = (
                    n_iner[i]
                    + np.cross(body.com, f_iner[i])
                    + r_next @ n_next
                    + np.cross(p_next, f_rot)
                )
            tau[i] = float(np.dot(n_i, self.joints[i].axis))
            f_next, n_next = f_i, n_i
        return tau

    def gravity_torque(self, q: Sequence[float]) -> np.ndarray:
        """Exact static gravity compensation torque g(q) (Nm)."""
        return self.rnea(q, None, None)
