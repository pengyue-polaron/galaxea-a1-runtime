"""Estimate a provisional camera pose by fitting the A1 CAD to a saved arm cloud.

This is an offline initialization experiment, never a validated live calibration.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from galaxea_a1_runtime.apps.graspgenx.calibration import (
    read_record,
    sha256,
    write_record,
)
from galaxea_a1_runtime.configuration.system import load_system_config


@lru_cache(maxsize=32)
def _visual_mesh(path, modified_ns, size):
    import trimesh

    return trimesh.load(path, force="mesh")


def arm_surface(system, report, sample_count):
    import trimesh
    from trimesh.transformations import euler_matrix, rotation_matrix

    urdf = system.eef_ik.urdf
    if sha256(urdf) != report["urdf_sha256"]:
        raise ValueError("Capture URDF does not match System")
    if report["joint_names"] != list(system.joint_safety.names):
        raise ValueError("Joint ordering mismatch")
    q = dict(zip(report["joint_names"], report["joint_positions"], strict=True))
    tree = ET.parse(urdf).getroot()
    frames = {system.eef_ik.base_link: np.eye(4)}

    def origin(element):
        if element is None:
            return np.eye(4)
        value = euler_matrix(*map(float, element.get("rpy", "0 0 0").split()))
        value[:3, 3] = list(map(float, element.get("xyz", "0 0 0").split()))
        return value

    pending = list(tree.findall("joint"))
    while pending:
        progressed = False
        for joint in pending[:]:
            parent = joint.find("parent").get("link")
            if parent not in frames:
                continue
            value = origin(joint.find("origin"))
            if joint.get("type") == "revolute":
                value = value @ rotation_matrix(
                    q[joint.get("name")],
                    list(map(float, joint.find("axis").get("xyz").split())),
                )
            elif joint.get("type") != "fixed":
                raise ValueError("Unsupported URDF joint")
            frames[joint.find("child").get("link")] = frames[parent] @ value
            pending.remove(joint)
            progressed = True
        if not progressed:
            raise ValueError("Disconnected URDF")
    meshes, names = [], []
    package = urdf.parents[3]
    for link in tree.findall("link"):
        name = link.get("name")
        # The tracked fingers are fixed placeholders; wrist-camera fixtures are
        # absent from this URDF. Neither can constrain an accurate CAD fit.
        if name not in {"base_link", *(f"arm_seg{i}" for i in range(1, 7))}:
            continue
        for visual in link.findall("visual"):
            geometry = visual.find("geometry/mesh")
            filename = geometry.get("filename")
            if not filename.startswith("package://mobiman/"):
                raise ValueError("Unexpected mesh package")
            mesh_path = package / filename.removeprefix("package://mobiman/")
            stat = mesh_path.stat()
            mesh = _visual_mesh(mesh_path, stat.st_mtime_ns, stat.st_size).copy()
            mesh.apply_scale(list(map(float, geometry.get("scale", "1 1 1").split())))
            mesh.apply_transform(frames[name] @ origin(visual.find("origin")))
            meshes.append(mesh)
            names.append(name)
    mesh = trimesh.util.concatenate(meshes)
    points, faces = trimesh.sample.sample_surface(mesh, sample_count, seed=0)
    return mesh, points, mesh.face_normals[faces], names


class CachedArmSurface:
    """Pre-sampled link-local A1 surface points for ~100x faster collision queries."""

    def __init__(self, system, report, sample_count: int) -> None:
        import trimesh
        from trimesh.transformations import euler_matrix
        from galaxea_a1_runtime.kinematics.dynamics import A1DynamicsModel

        urdf = system.eef_ik.urdf
        if sha256(urdf) != report["urdf_sha256"]:
            raise ValueError("Capture URDF does not match System")
        if report["joint_names"] != list(system.joint_safety.names):
            raise ValueError("Joint ordering mismatch")

        self._model = A1DynamicsModel.from_urdf(
            urdf,
            joint_names=system.joint_safety.names,
            lower_limits=system.joint_safety.lower_limits,
            upper_limits=system.joint_safety.upper_limits,
        )
        tree = ET.parse(urdf).getroot()
        package = urdf.parents[3]
        allowed = {"base_link", *(f"arm_seg{i}" for i in range(1, 7))}
        link_meshes: list[tuple[str, object]] = []
        areas: list[float] = []

        def _origin(element):
            if element is None:
                return np.eye(4)
            val = euler_matrix(*map(float, element.get("rpy", "0 0 0").split()))
            val[:3, 3] = list(map(float, element.get("xyz", "0 0 0").split()))
            return val

        for link in tree.findall("link"):
            name = link.get("name")
            if name not in allowed:
                continue
            parts = []
            for visual in link.findall("visual"):
                geom = visual.find("geometry/mesh")
                filename = geom.get("filename")
                if not filename.startswith("package://mobiman/"):
                    raise ValueError("Unexpected mesh package")
                mesh_path = package / filename.removeprefix("package://mobiman/")
                stat = mesh_path.stat()
                m = _visual_mesh(mesh_path, stat.st_mtime_ns, stat.st_size).copy()
                m.apply_scale(list(map(float, geom.get("scale", "1 1 1").split())))
                m.apply_transform(_origin(visual.find("origin")))
                parts.append(m)
            if parts:
                combined = (
                    trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
                )
                link_meshes.append((name, combined))
                areas.append(float(combined.area))

        total_area = max(sum(areas), 1e-9)
        self._link_points: list[tuple[int, np.ndarray]] = []
        link_index = {"base_link": -1, **{f"arm_seg{i}": i - 1 for i in range(1, 7)}}
        remaining = int(sample_count)
        for idx, ((name, mesh), area) in enumerate(
            zip(link_meshes, areas, strict=True)
        ):
            if idx == len(link_meshes) - 1:
                n_pts = max(1, remaining)
            else:
                n_pts = max(1, int(round(sample_count * (area / total_area))))
                remaining = max(1, remaining - n_pts)
            pts, _ = trimesh.sample.sample_surface(mesh, n_pts, seed=idx)
            self._link_points.append(
                (link_index[name], np.asarray(pts, dtype=np.float64))
            )

    def points_base(self, joint_positions) -> np.ndarray:
        transforms = self._model.link_transforms(joint_positions)
        out = []
        for idx, local_pts in self._link_points:
            if idx < 0:
                out.append(local_pts)
            else:
                T = transforms[idx]
                out.append(local_pts @ T[:3, :3].T + T[:3, 3])
        return np.vstack(out)


def rigid_fit(source, target):
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    rotation = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    value = np.eye(4)
    value[:3, :3], value[:3, 3] = rotation, b - rotation @ a
    return value


def visible_points(points, normals, pose, k):
    p = points @ pose[:3, :3].T + pose[:3, 3]
    n = normals @ pose[:3, :3].T
    ok = (p[:, 2] > 0) & (np.einsum("ij,ij->i", p, n) < 0)
    p = p[ok]
    # Approximate self-visibility in 2 px bins, never a collision certificate.
    uv = np.floor(
        (p[:, :2] / p[:, 2, None] * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]) / 2
    ).astype(int)
    order = np.argsort(p[:, 2])
    _, first = np.unique(uv[order], axis=0, return_index=True)
    return p[order[first]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--arm-mask", type=Path, required=True)
    parser.add_argument("--table-mask", type=Path, required=True)
    parser.add_argument("--base-pixel", type=float, nargs=2, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--yaw-steps", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--max-correspondence-m", type=float, required=True)
    parser.add_argument("--trim-fraction", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        min(args.samples, args.yaw_steps, args.iterations) <= 0
        or not 0 < args.trim_fraction <= 1
        or not 0 < args.max_correspondence_m < float("inf")
    ):
        raise ValueError("Invalid registration search parameters")
    if args.output.exists():
        raise FileExistsError(args.output)
    import cv2
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    system = load_system_config(args.system)
    report = read_record(args.capture / "report.json")
    with np.load(args.capture / "capture.npz", allow_pickle=False) as archive:
        points = archive["xyz_m"]
        colors = archive["point_rgb"]
        depth = archive["depth_mm"]
        bgr = archive["color_bgr"]
    masks = []
    for path in (args.arm_mask, args.table_mask):
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if (
            mask is None
            or mask.shape != depth.shape
            or not np.isin(mask, [0, 255]).all()
        ):
            raise ValueError(
                "Masks must be binary and match the original RGB resolution"
            )
        masks.append(mask[depth > 0] > 0)
    target, table = points[masks[0]], points[masks[1]]
    if min(len(target), len(table)) < 100:
        raise ValueError("Too few arm or table observations")
    _, _, vt = np.linalg.svd(table - table.mean(0), full_matrices=False)
    normal = vt[-1]
    if normal @ table.mean(0) > 0:
        normal = -normal
    offset = -float(normal @ table.mean(0))
    table_errors = abs(table @ normal + offset)
    k = np.asarray(report["camera_info"]["k"]).reshape(3, 3)
    d = np.asarray(report["camera_info"]["d"])
    xy = cv2.undistortPoints(np.array(args.base_pixel)[None, None], k, d)[0, 0]
    ray = np.r_[xy, 1.0]
    center = ray * (-offset / (normal @ ray))
    x = np.cross([0, 1, 0], normal)
    x /= np.linalg.norm(x)
    basis = np.column_stack((x, np.cross(normal, x), normal))
    mesh, surface, normals, links = arm_surface(system, report, args.samples)
    tree = cKDTree(target)
    candidates = []
    for yaw in np.linspace(0, 2 * np.pi, args.yaw_steps, endpoint=False):
        pose = np.eye(4)
        pose[:3, :3] = basis @ Rotation.from_rotvec([0, 0, yaw]).as_matrix()
        pose[:3, 3] = center
        count = 0
        for _ in range(args.iterations):
            visible = visible_points(surface, normals, pose, k)
            dist, idx = tree.query(visible)
            keep = np.flatnonzero(dist < args.max_correspondence_m)
            keep = keep[np.argsort(dist[keep])[: int(len(keep) * args.trim_fraction)]]
            count = len(keep)
            if count < 30:
                break
            change = rigid_fit(visible[keep], target[idx[keep]])
            pose = change @ pose
            if np.linalg.norm(change - np.eye(4)) < 1e-6:
                break
        visible = visible_points(surface, normals, pose, k)
        forward, _ = tree.query(visible)
        backward, _ = cKDTree(visible).query(target)
        # Ranking uses both directions, including unmatched target geometry.
        score = float(np.quantile(forward, 0.7) + np.quantile(backward, 0.7))
        candidates.append(
            {
                "initial_yaw_rad": float(yaw),
                "camera_from_base": pose.tolist(),
                "score_m": score,
                "visible_model_points": len(visible),
                "fit_correspondences": count,
                "model_distance_quantiles_m": np.quantile(
                    forward, [0.5, 0.7, 0.9, 0.95]
                ).tolist(),
                "observed_distance_quantiles_m": np.quantile(
                    backward, [0.5, 0.7, 0.9, 0.95]
                ).tolist(),
            }
        )
    candidates.sort(key=lambda row: row["score_m"])
    pose = np.asarray(candidates[0]["camera_from_base"])
    args.output.mkdir(parents=True)
    mesh.export(args.output / "arm_base_frame.ply")
    np.savez_compressed(
        args.output / "overlay.npz",
        scene_xyz=points,
        scene_rgb=colors,
        observed_arm=target,
        model_xyz=surface @ pose[:3, :3].T + pose[:3, 3],
        camera_from_base=pose,
    )
    projected = surface @ pose[:3, :3].T + pose[:3, 3]
    pixels, _ = cv2.projectPoints(projected, np.zeros(3), np.zeros(3), k, d)
    overlay = bgr.copy()
    for u, v in np.round(pixels[:, 0]).astype(int):
        if 0 <= u < overlay.shape[1] and 0 <= v < overlay.shape[0]:
            overlay[v, u] = [0, 255, 255]
    cv2.imwrite(str(args.output / "overlay.png"), overlay)
    write_record(
        args.output / "report.json",
        {
            "status": "provisional_unvalidated",
            "robot_execution": False,
            "capture": str(args.capture.resolve()),
            "modeled_links": links,
            "arm_point_count": len(target),
            "table_plane_normal_camera": normal.tolist(),
            "table_plane_offset_m": offset,
            "table_error_p95_m": float(np.quantile(table_errors, 0.95)),
            "candidates": candidates,
            "arguments": {
                key: str(val) if isinstance(val, Path) else val
                for key, val in vars(args).items()
            },
            "limitations": [
                "Single static pose; no independent validation",
                "Manual image masks and base pixel initialization",
                "CAD omits camera fixtures and moving fingers",
                "Depth noise, self-occlusion and geometric symmetry can bias the fit",
                "Registration residual is not calibrated robot targeting accuracy",
            ],
        },
    )
    print(candidates[0])


if __name__ == "__main__":
    main()
