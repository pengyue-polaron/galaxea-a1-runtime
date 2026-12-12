"""Geometry shared by live pick planning and measured-seed execution.

These are sampled visible-surface checks, not a complete collision certificate.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .model_registration import CachedArmSurface
from .robot_plan import check_workspace
from galaxea_a1_runtime.hardware.eef_ik import A1EefIkTargetRejected


def matrix(solver, joints):
    xyz, quat = solver.forward(joints)
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(quat).as_matrix()
    result[:3, 3] = xyz
    return result


def apply(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def clearance_bound(tree, points, threshold):
    """Same rejection decision without searching for distant nearest surfaces."""
    nearest = tree.query(points, distance_upper_bound=threshold)[0]
    return min(float(nearest.min()), threshold)


def solve_best(
    solver,
    system,
    config,
    joints,
    target,
    *,
    first_accepted=False,
    feasibility_only=False,
):
    check_workspace(target, system)
    best = None
    for _ in range(1 if first_accepted else config["ik_attempts"]):
        try:
            candidate = solver.solve(
                joints, target[:3, 3], Rotation.from_matrix(target[:3, :3]).as_quat()
            )
        except A1EefIkTargetRejected:
            continue
        quality = max(
            candidate.position_error_m / system.eef_ik.position_tolerance_m,
            candidate.orientation_error_rad / system.eef_ik.orientation_tolerance_rad,
            candidate.max_joint_delta_rad / system.eef_ik.max_solution_delta_rad,
        )
        if best is None or quality < best[0]:
            best = quality, candidate
        # Numerical early exit only; System acceptance and live arrival gates
        # remain unchanged. Offline screening needs only a feasible candidate.
        if (
            first_accepted
            or feasibility_only
            or (
                candidate.position_error_m <= system.eef_ik.position_tolerance_m / 2
                and candidate.orientation_error_rad
                <= system.eef_ik.orientation_tolerance_rad / 2
            )
        ):
            best = quality, candidate
            break
    if best is None:
        raise A1EefIkTargetRejected("No accepted IK solution for this target")
    check_workspace(matrix(solver, best[1].joint_positions), system)
    return best[1]


class NoFeasibleGrasp(ValueError):
    def __init__(self, rejected):
        self.rejected = rejected
        super().__init__(
            f"No feasible grasp among {len(rejected)} candidates: {json.dumps(rejected, ensure_ascii=False)}"
        )


class SceneGeometry:
    def __init__(
        self, config, system, solver, capture, scene, surface, base_from_camera, tool
    ):
        self.config, self.system, self.solver = config, system, solver
        self.base_from_camera = base_from_camera
        self.camera_from_base = np.linalg.inv(base_from_camera)
        self.tool, self.surface = tool, surface
        self.report = json.loads((capture / "report.json").read_text())
        data = np.load(scene / "scene.npz", allow_pickle=False)
        self.points = data["scene_xyz"]
        self.target = data["target_mask"]
        self.object_tree = cKDTree(self.points[self.target])
        q = self.report["joint_positions"]
        initial_tip = self.camera_from_base @ matrix(solver, q)
        self._arm_surface = CachedArmSurface(system, self.report, config["arm_samples"])
        arm = self._arm_surface.points_base(q)
        arm_camera = apply(arm, self.camera_from_base)
        body_distance = cKDTree(arm_camera).query(
            self.points, distance_upper_bound=config["self_mask_distance_m"]
        )[0]
        base_points = apply(self.points, base_from_camera)
        fixture_mask = (
            (
                np.linalg.norm(self.points - initial_tip[:3, 3], axis=1)
                < config["fixture_radius_m"]
            )
            & (base_points[:, 2] > config["fixture_min_base_z_m"])
            & ~self.target
        )
        # Captured jaws may be closed, while execution opens them. Their observed
        # points are self geometry, not a rigid camera/fixture carried unchanged.
        # The validated G1 collision surface owns gripper geometry instead.
        asset = (
            config.paths["gripper_assets"]
            / "gripper_descriptions/assets/x_grippers"
            / config["gripper"]
            / "config.json"
        )
        bounds = np.asarray(json.loads(asset.read_text())["bbox"], dtype=float)
        if (
            bounds.shape != (2, 3)
            or not np.isfinite(bounds).all()
            or np.any(bounds[0] >= bounds[1])
        ):
            raise ValueError("Invalid gripper asset bounds")
        grasp_local = apply(self.points, np.linalg.inv(initial_tip @ self.tool))
        gripper_mask = np.all(
            (grasp_local >= bounds[0]) & (grasp_local <= bounds[1]), axis=1
        )
        rigid_fixture = fixture_mask & ~gripper_mask
        self.fixture = apply(self.points[rigid_fixture], np.linalg.inv(initial_tip))
        self.fixture_diagnostics = {
            "captured_fixture_points": int(fixture_mask.sum()),
            "gripper_points_represented_by_asset": int(
                (fixture_mask & gripper_mask).sum()
            ),
            "rigid_fixture_points": int(rigid_fixture.sum()),
        }
        own = (
            (body_distance < config["self_mask_distance_m"]) | fixture_mask
        ) & ~self.target
        self.environment = cKDTree(self.points[~own])
        self.background = cKDTree(self.points[~own & ~self.target])
        if self.background.n < 100:
            raise ValueError("Insufficient observed background for collision screening")
        self._arm_cache = {}

    def arm(self, joints):
        key = tuple(joints)
        if key not in self._arm_cache:
            points = self._arm_surface.points_base(joints)
            self._arm_cache[key] = apply(points, self.camera_from_base)
        return self._arm_cache[key]

    def path(self, start, end, *, held_object=None):
        points = [
            np.asarray(start) + alpha * (np.asarray(end) - start)
            for alpha in np.linspace(0, 1, self.config["path_samples"])
        ]
        return self.trajectory(points, held_object=held_object)

    def trajectory(self, points, *, held_object=None):
        minimum = float("inf")
        for q in points:
            base_tip = matrix(self.solver, q)
            check_workspace(base_tip, self.system)
            tip = self.camera_from_base @ base_tip
            grasp = tip @ self.tool
            body = np.concatenate([self.arm(q), apply(self.fixture, tip)])
            dbody = clearance_bound(self.environment, body, self.config["clearance_m"])
            dgrip = clearance_bound(
                self.background, apply(self.surface, grasp), self.config["clearance_m"]
            )
            distance = min(dbody, dgrip)
            if held_object is not None:
                distance = min(
                    distance,
                    clearance_bound(
                        self.background,
                        apply(held_object, tip),
                        self.config["clearance_m"],
                    ),
                )
            minimum = min(minimum, float(distance))
            if minimum < self.config["clearance_m"]:
                raise ValueError(
                    f"Observed {'arm/fixture' if dbody <= dgrip else 'gripper'} path clearance {minimum * 1000:.1f} mm is below configured limit"
                )
        return minimum

    def candidates(self, source: Path, output: Path):
        data = np.load(source / "grasps.npz", allow_pickle=False)
        poses, scores, free, distances, sources, offsets = [], [], [], [], [], []
        # Reference asset explicitly defines this point; no object-category rules.
        asset = (
            self.config.paths["gripper_assets"]
            / "gripper_descriptions/assets/x_grippers"
            / self.config["gripper"]
            / "config.json"
        )
        asset_data = json.loads(asset.read_text())
        contact = np.asarray(asset_data["fingertip"])
        for offset in self.config["height_offsets_m"]:
            for index, original in enumerate(data["poses"]):
                pose = original.copy()
                pose[:3, 3] += self.camera_from_base[:3, 2] * offset
                near = self.object_tree.query(apply(contact[None], pose))[0][0]
                clearance = clearance_bound(
                    self.background,
                    apply(self.surface, pose),
                    self.config["clearance_m"],
                )
                poses.append(pose)
                scores.append(data["scores"][index])
                free.append(
                    near <= self.config["contact_distance_m"]
                    and clearance >= self.config["clearance_m"]
                )
                distances.append(clearance)
                sources.append(index)
                offsets.append(offset)
        poses, scores, free = np.asarray(poses), np.asarray(scores), np.asarray(free)
        order = np.argsort(scores)[::-1]
        shown = order[free[order]]
        output.mkdir()
        np.savez_compressed(
            output / "grasps.npz",
            poses=poses,
            scores=scores,
            collision_free=free,
            min_observed_clearance_m=distances,
            displayed_indices=shown[:10],
            collision_surface_points=self.surface,
            source_candidate_id=sources,
            height_offset_m=offsets,
        )
        report = json.loads((source / "report.json").read_text())
        report.update(
            candidate_count=len(poses),
            collision_free_count=int(free.sum()),
            displayed_count=min(10, len(shown)),
            refinement={
                "offsets_base_z_m": self.config["height_offsets_m"],
                "scores": "Source GraspGenX scores; not reevaluated after translation",
                "clearance_metric": "Lower bound capped at configured rejection distance",
            },
        )
        (output / "report.json").write_text(json.dumps(report, indent=2))
        return poses, scores, shown

    def select(
        self,
        poses,
        indices,
        joints,
        approach_axis,
        *,
        planning_seed,
        validate_plan=None,
        token=None,
    ):
        rejected = []
        for candidate_id in indices[: self.config["max_candidates"]]:
            if token is not None:
                token.raise_if_cancelled()
            grasp = self.base_from_camera @ poses[candidate_id]
            target = grasp @ np.linalg.inv(self.tool)
            pre = target.copy()
            pre[:3, 3] -= grasp[:3, :3] @ approach_axis * self.config["approach_m"]
            stage = "pregrasp_ik"
            try:
                pre_ik = solve_best(
                    self.solver,
                    self.system,
                    self.config,
                    planning_seed,
                    pre,
                    first_accepted=True,
                )
                stage = "grasp_ik"
                target_ik = solve_best(
                    self.solver,
                    self.system,
                    self.config,
                    pre_ik.joint_positions,
                    target,
                    first_accepted=True,
                )
                stage = "transit_path"
                transit = self.path(joints, pre_ik.joint_positions)
                stage = "approach_path"
                approach = self.path(pre_ik.joint_positions, target_ik.joint_positions)
                plan = {
                    "candidate_id": int(candidate_id),
                    "planning_seed_only": list(planning_seed),
                    "transit_start_joints": list(joints),
                    "pregrasp": pre.tolist(),
                    "grasp": target.tolist(),
                    "pregrasp_ik": asdict(pre_ik),
                    "grasp_ik": asdict(target_ik),
                    "transit_clearance_m": transit,
                    "approach_clearance_m": approach,
                    "rejected": rejected.copy(),
                }
                if validate_plan is not None:
                    stage = "complete_route"
                    validate_plan(plan)
                return plan
            except (A1EefIkTargetRejected, ValueError) as exc:
                rejected.append(
                    {
                        "candidate_id": int(candidate_id),
                        "stage": stage,
                        "reason": str(exc),
                    }
                )
        raise NoFeasibleGrasp(rejected)
