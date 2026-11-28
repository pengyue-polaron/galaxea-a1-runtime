"""Placement on a visible, empty, approximately horizontal support region."""

from __future__ import annotations
from dataclasses import dataclass
import json
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.optimize import linprog, minimize
from scipy.spatial.transform import Rotation

from .pick_geometry import apply, matrix, solve_best, clearance_bound
from .deployment_calibration import load_robot_calibration
from .pick_support import supported_box, PlacementRegionRejected
from galaxea_a1_runtime.hardware.eef_ik import A1EefIkTargetRejected

MIN_SUPPORT_POINTS = 100
POINT_MATCH_EPS_M = 1e-6
PLANE_FIT_ITERATIONS = 5


def fit_support_plane(points, tolerance, min_fraction):
    design = np.c_[points[:, :2], np.ones(len(points))]
    selected = np.ones(len(points), dtype=bool)
    for _ in range(PLANE_FIT_ITERATIONS):
        plane = np.linalg.lstsq(design[selected], points[selected, 2], rcond=None)[0]
        residual = points[:, 2] - design @ plane
        selected = np.abs(residual - np.median(residual)) <= tolerance
        if selected.sum() < MIN_SUPPORT_POINTS:
            raise ValueError("无法拟合物体周围的支撑面")
    if selected.mean() < min_fraction:
        raise ValueError("物体周围支撑面不明确，请移到空桌面")
    return np.linalg.lstsq(design[selected], points[selected, 2], rcond=None)[0]


@dataclass
class PlaceTarget:
    config: object
    destination: str
    box: list[int]
    center: np.ndarray
    plane: np.ndarray
    hull: ConvexHull
    object_base: np.ndarray
    object_camera: np.ndarray
    base_from_camera: np.ndarray
    source_plane: np.ndarray

    @classmethod
    def from_scene(cls, config, system, capture, scene, box, destination):
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(x) is not int for x in box)
        ):
            raise ValueError("Placement requires an image-bound rectangle")
        with np.load(capture / "capture.npz", allow_pickle=False) as data:
            depth = data["depth_mm"]
        box = supported_box(depth, box, config["place_min_depth_fraction"])
        x, y, w, h = box
        if not (0 <= x < x + w <= depth.shape[1] and 0 <= y < y + h <= depth.shape[0]):
            raise ValueError("Placement rectangle outside capture")
        v, u = np.nonzero(depth > 0)
        region = (u >= x) & (u < x + w) & (v >= y) & (v < y + h)
        if (
            region.sum() < MIN_SUPPORT_POINTS
            or region.sum() / (w * h) < config["place_min_depth_fraction"]
        ):
            raise PlacementRegionRejected("放置区域深度不足，请指定完整可见的空桌面")
        cal = load_robot_calibration(config.paths["calibration"], system)
        transform = np.asarray(cal["base_from_camera"])
        with np.load(scene / "scene.npz", allow_pickle=False) as data:
            points = data["scene_xyz"]
            mask = data["target_mask"]
            if len(points) != len(u):
                raise ValueError("Scene/capture pixel ordering mismatch")
            if np.any(mask & region):
                raise PlacementRegionRejected("放置区域与待抓物体重叠")
            support = apply(points[region], transform)
            metadata = json.loads((scene / "metadata.json").read_text())
            sx, sy, sw, sh = metadata["box_xywh"]
            inside_source_box = (u >= sx) & (u < sx + sw) & (v >= sy) & (v < sy + sh)
            base_points = apply(points, transform)
            seed_object = base_points[mask]
            margin = (
                config["place_edge_clearance_m"] + config["place_source_mask_margin_m"]
            )
            nearby = np.all(
                (base_points[:, :2] >= seed_object[:, :2].min(axis=0) - margin)
                & (base_points[:, :2] <= seed_object[:, :2].max(axis=0) + margin),
                axis=1,
            )
            table = base_points[nearby & ~inside_source_box]
            if len(table) < MIN_SUPPORT_POINTS:
                raise ValueError("物体周围桌面深度不足，无法判断离桌路径")
            source_plane = fit_support_plane(
                table,
                config["place_plane_tolerance_m"],
                config["place_min_depth_fraction"],
            )
            if (
                np.arctan(np.linalg.norm(source_plane[:2]))
                > config["place_max_tilt_rad"]
            ):
                raise ValueError("物体周围支撑面倾斜过大")
            height = (
                base_points[:, 2]
                - np.c_[base_points[:, :2], np.ones(len(points))] @ source_plane
            )
            eligible = inside_source_box & (height > config["place_plane_tolerance_m"])
            refined = mask.copy()
            while True:
                remaining = np.flatnonzero(eligible & ~refined)
                if not len(remaining):
                    break
                distance = cKDTree(points[refined]).query(
                    points[remaining],
                    distance_upper_bound=config["place_source_mask_margin_m"],
                )[0]
                added = remaining[distance < config["place_source_mask_margin_m"]]
                if not len(added):
                    break
                refined[added] = True
            if np.any(refined & region):
                raise PlacementRegionRejected("放置区域与待抓物体重叠")
            object_camera = points[refined].copy()
            obj = base_points[refined]
        # Fit z=a*x+b*y+c; every observed point must agree, not just the center.
        plane = np.linalg.lstsq(
            np.c_[support[:, :2], np.ones(len(support))], support[:, 2], rcond=None
        )[0]
        if np.arctan(np.linalg.norm(plane[:2])) > config["place_max_tilt_rad"]:
            raise PlacementRegionRejected("放置面倾斜过大，请选择平坦空桌面")
        residual = np.abs(
            support[:, 2] - np.c_[support[:, :2], np.ones(len(support))] @ plane
        )
        if residual.max() > config["place_plane_tolerance_m"]:
            raise PlacementRegionRejected("放置区域不平坦或被占用，请指定另一块空位置")
        hull = ConvexHull(support[:, :2])
        # Find a placement center that fits the entire observed footprint, not
        # merely the median pixel of an asymmetric object such as a banana.
        relative = obj[:, :2] - np.median(obj[:, :2], axis=0)
        normals = hull.equations[:, :2]
        bound = (
            -hull.equations[:, 2]
            - config["place_edge_clearance_m"]
            - np.max(relative @ normals.T, axis=0)
        )
        fit = linprog(
            [0.0, 0.0, -1.0],
            A_ub=np.c_[normals, np.ones(len(normals))],
            b_ub=bound,
            bounds=[(None, None), (None, None), (0, None)],
            method="highs",
        )
        if not fit.success:
            raise PlacementRegionRejected(
                "放置空位不足以容纳整个物体，请指定更大的空桌面"
            )
        center = np.r_[fit.x[:2], np.r_[fit.x[:2], 1] @ plane]
        return cls(
            config,
            destination,
            box,
            center,
            plane,
            hull,
            obj,
            object_camera,
            transform,
            source_plane,
        )

    def record(self):
        return {
            "destination": self.destination,
            "box": self.box,
            "center_base_m": self.center.tolist(),
            "plane_z_abc": self.plane.tolist(),
            "source_plane_z_abc": self.source_plane.tolist(),
            "observed_object_points": len(self.object_base),
            "release_clearance_m": self.config["place_release_clearance_m"],
        }

    def plan(self, system, solver, motion, geometry, grasp_q):
        candidates = []
        rejected = []
        pivot = np.median(self.object_base[:, :2], axis=0)
        normals = self.hull.equations[:, :2]
        for yaw in self.config["place_yaw_offsets_rad"]:
            rotation = Rotation.from_euler("z", yaw).as_matrix()
            relative = (self.object_base[:, :2] - pivot) @ rotation[:2, :2].T
            bound = (
                -self.hull.equations[:, 2]
                - self.config["place_edge_clearance_m"]
                - np.max(relative @ normals.T, axis=0)
            )
            feasible = linprog(
                [0.0, 0.0],
                A_ub=normals,
                b_ub=bound,
                bounds=[(None, None)] * 2,
                method="highs",
            )
            if not feasible.success:
                rejected.append(
                    {"yaw_rad": yaw, "reason": "Rotated footprint does not fit"}
                )
                continue
            # Minimize horizontal reach inside the footprint-eroded support polygon.
            fit = minimize(
                lambda xy: float(xy @ xy),
                feasible.x,
                jac=lambda xy: 2 * xy,
                method="SLSQP",
                constraints={
                    "type": "ineq",
                    "fun": lambda xy: bound - normals @ xy,
                    "jac": lambda xy: -normals,
                },
            )
            if not fit.success or np.any(normals @ fit.x > bound + 1e-8):
                rejected.append(
                    {"yaw_rad": yaw, "reason": "Support optimization failed"}
                )
                continue
            center = np.r_[fit.x, np.r_[fit.x, 1] @ self.plane]
            try:
                candidate = self._plan_pose(
                    system, solver, motion, geometry, grasp_q, center, rotation
                )
            except (ValueError, A1EefIkTargetRejected) as exc:
                rejected.append({"yaw_rad": yaw, "reason": str(exc)})
                continue
            q = np.asarray(candidate["record"]["joint_waypoints"])
            # Prefer reserve from joint limits, then less displacement from the
            # parked posture and total travel. Full swept paths are checked.
            lower = np.asarray(system.joint_safety.lower_limits)
            upper = np.asarray(system.joint_safety.upper_limits)
            limit_use = np.abs(2 * (q - (lower + upper) / 2) / (upper - lower))
            score = (
                float(limit_use.max()),
                float(np.max(np.abs(q - motion.pose.positions))),
                float(
                    np.abs(
                        np.diff(np.vstack([grasp_q, q, motion.pose.positions]), axis=0)
                    ).sum()
                ),
            )
            candidate["record"].update(yaw_offset_rad=yaw, posture_score=list(score))
            candidates.append((score, candidate))
        if not candidates:
            raise ValueError(
                "No comfortable feasible placement route: "
                + json.dumps(rejected, ensure_ascii=False)
            )
        result = min(candidates, key=lambda item: item[0])[1]
        result["record"]["placement_alternatives"] = [
            {"yaw_rad": c["record"]["yaw_offset_rad"], "score": list(score)}
            for score, c in candidates
        ]
        result["record"]["placement_rejected"] = rejected
        return result

    def _plan_pose(self, system, solver, motion, geometry, grasp_q, center, rotation):
        config = self.config
        source = matrix(solver, grasp_q)
        source_bottom = float(self.object_base[:, 2].min())
        pivot = np.r_[np.median(self.object_base[:, :2], axis=0), source_bottom]
        destination = center.copy()
        destination[2] += config["place_release_clearance_m"]
        transfer = np.eye(4)
        transfer[:3, :3] = rotation
        transfer[:3, 3] = destination - rotation @ pivot
        release = transfer @ source
        above = release.copy()
        above[2, 3] = (
            max(source[2, 3], release[2, 3]) + config["place_transfer_clearance_m"]
        )
        lift = source.copy()
        lift[2, 3] = above[2, 3]

        def solve(q, pose):
            return np.asarray(
                solve_best(solver, system, config, q, pose).joint_positions
            )

        lift_q = solve(grasp_q, lift)
        above_q = solve(lift_q, above)
        release_q = solve(above_q, release)
        object_tip = apply(self.object_base, np.linalg.inv(source))
        # Exclude only the source and destination support patches from carried-object
        # contact checks. Elevated obstacles and all arm/gripper checks remain.
        bg_base = apply(geometry.background.data, geometry.base_from_camera)
        edge = config["place_edge_clearance_m"]
        source_patch = np.all(
            (bg_base[:, :2] >= self.object_base[:, :2].min(axis=0) - edge)
            & (bg_base[:, :2] <= self.object_base[:, :2].max(axis=0) + edge),
            axis=1,
        )
        source_patch &= (
            np.abs(
                bg_base[:, 2]
                - np.c_[bg_base[:, :2], np.ones(len(bg_base))] @ self.source_plane
            )
            <= config["place_plane_tolerance_m"]
        )
        dest_patch = np.all(
            bg_base[:, :2] @ self.hull.equations[:, :2].T + self.hull.equations[:, 2]
            <= 0,
            axis=1,
        )
        dest_patch &= (
            np.abs(
                bg_base[:, 2]
                - np.c_[bg_base[:, :2], np.ones(len(bg_base))] @ self.plane
            )
            <= config["place_plane_tolerance_m"]
        )
        source_object = (
            cKDTree(self.object_camera).query(
                geometry.background.data, distance_upper_bound=POINT_MATCH_EPS_M
            )[0]
            < POINT_MATCH_EPS_M
        )
        carry_geometry = CarryGeometry(
            geometry,
            object_tip,
            cKDTree(
                geometry.background.data[~(source_patch | dest_patch | source_object)]
            ),
        )
        # After release the object settles onto the support, below the release pose.
        settled = apply(self.object_base, transfer)
        settled[:, 2] -= config["place_release_clearance_m"]
        retreat_geometry = PlacedGeometry(
            geometry, cKDTree(apply(settled, geometry.camera_from_base))
        )
        carry = motion.trajectory([grasp_q, lift_q, above_q, release_q], carry_geometry)
        retreat = motion.trajectory(
            [release_q, above_q, motion.pose.positions], retreat_geometry
        )
        return {
            "release_pose": release,
            "carry": carry,
            "retreat": retreat,
            "carry_geometry": carry_geometry,
            "retreat_geometry": retreat_geometry,
            "record": {
                **self.record(),
                "center_base_m": center.tolist(),
                "joint_waypoints": [
                    lift_q.tolist(),
                    above_q.tolist(),
                    release_q.tolist(),
                ],
                "release_pose": release.tolist(),
                "lift_pose": lift.tolist(),
                "above_pose": above.tolist(),
                "carry_s": carry.duration,
                "retreat_s": retreat.duration,
            },
        }


class CarryGeometry:
    def __init__(self, base, object_tip, obstacles):
        self.base, self.object_tip, self.obstacles = base, object_tip, obstacles
        self.config = base.config

    def path(self, start, end, **kwargs):
        return self.trajectory(np.linspace(start, end, self.config["path_samples"]))

    def trajectory(self, points, **kwargs):
        self.base.trajectory(points)
        for q in points:
            tip = self.base.camera_from_base @ matrix(self.base.solver, q)
            if (
                clearance_bound(
                    self.obstacles,
                    apply(self.object_tip, tip),
                    self.config["clearance_m"],
                )
                < self.config["clearance_m"]
            ):
                raise ValueError("搬运路径上的物体与已观测障碍过近")


class PlacedGeometry:
    def __init__(self, base, placed_object):
        self.base, self.placed_object = base, placed_object
        self.config = base.config

    def path(self, start, end, **kwargs):
        return self.trajectory(np.linspace(start, end, self.config["path_samples"]))

    def trajectory(self, points, **kwargs):
        self.base.trajectory(points)
        for q in points:
            tip = self.base.camera_from_base @ matrix(self.base.solver, q)
            body = np.concatenate(
                [
                    self.base.arm(q),
                    apply(self.base.fixture, tip),
                    apply(self.base.surface, tip @ self.base.tool),
                ]
            )
            if (
                clearance_bound(self.placed_object, body, self.config["clearance_m"])
                < self.config["clearance_m"]
            ):
                raise ValueError("放下后的退回路径与物体过近")
