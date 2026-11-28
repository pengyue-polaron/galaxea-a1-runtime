"""Bounded pre-motion candidate recovery using GraspGenX and complete-route checks."""

from __future__ import annotations
import json
import numpy as np

from .pick_geometry import SceneGeometry, NoFeasibleGrasp, matrix, solve_best
from .pick_protocol import status, write_json
from .deployment_calibration import load_robot_calibration
from .robot_plan import load_tool
from galaxea_a1_runtime.apps.reset.config import load_a1_home_pose


def plan_pick(
    config,
    system,
    solver,
    motion,
    job,
    initial,
    scene,
    target,
    invoke,
    *,
    placement=None,
):
    calibration = load_robot_calibration(config.paths["calibration"], system)
    planning_seed = load_a1_home_pose(
        config.paths["planning_seed_pose"], system=system
    ).positions
    attempts = []
    arm_cache = {}
    for attempt in range(config["generation_attempts"]):
        source = job / ("model" if attempt == 0 else f"model_{attempt + 1:02}")
        candidate_dir = job / (
            "candidates" if attempt == 0 else f"candidates_{attempt + 1:02}"
        )
        seed = config["seed"] + attempt
        status(job, "generating_grasps", target=target, attempt=attempt + 1)
        invoke(
            config,
            "preview",
            "--no-static-render",
            "--scene",
            scene,
            "--checkpoint-root",
            config.paths["checkpoint_root"],
            "--gripper-assets",
            config.paths["gripper_assets"],
            "--gripper",
            config["gripper"],
            "--num-grasps",
            config["num_grasps"],
            "--topk",
            10,
            "--collision-distance-m",
            config["clearance_m"],
            "--collision-samples",
            config["collision_samples"],
            "--seed",
            seed,
            "--output",
            source,
        )
        report = json.loads((source / "report.json").read_text())
        tool, axis = load_tool(config.paths["tool"], report, calibration, system)
        with np.load(source / "grasps.npz", allow_pickle=False) as data:
            surface = data["collision_surface_points"].copy()
        geometry = SceneGeometry(
            config,
            system,
            solver,
            initial,
            scene,
            surface,
            np.asarray(calibration["base_from_camera"]),
            tool,
        )
        write_json(
            candidate_dir.with_name(candidate_dir.name + "_geometry.json"),
            geometry.fixture_diagnostics,
        )
        # Geometry and joints belong to this one captured scene, never a prior job.
        geometry._arm_cache = arm_cache
        poses, indices = geometry.candidates(source, candidate_dir)
        status(
            job,
            "planning",
            target=target,
            attempt=attempt + 1,
            collision_free_candidates=len(indices),
        )
        selected = {}

        def complete_route(plan):
            pre_q = np.asarray(plan["pregrasp_ik"]["joint_positions"])
            grasp_q = np.asarray(
                solve_best(
                    solver, system, config, pre_q, np.asarray(plan["grasp"])
                ).joint_positions
            )
            approach = motion.trajectory([motion.current(), pre_q, grasp_q], geometry)
            carry, lift_q = None, None
            if placement is None:
                lift = matrix(solver, grasp_q)
                lift[2, 3] += config["lift_m"]
                lift_q = np.asarray(
                    solve_best(
                        solver, system, config, grasp_q, lift, feasibility_only=True
                    ).joint_positions
                )
                carry = motion.trajectory([grasp_q, lift_q, grasp_q], geometry)
            retreat = motion.trajectory(
                [grasp_q, pre_q, motion.pose.positions], geometry
            )
            place_execution = (
                placement.plan(system, solver, motion, geometry, grasp_q)
                if placement is not None
                else None
            )
            selected.update(
                placement=place_execution,
                routes=(approach, carry, retreat),
                waypoints={
                    "pregrasp": pre_q.tolist(),
                    "grasp": grasp_q.tolist(),
                    "lift": lift_q.tolist() if lift_q is not None else None,
                },
            )

        try:
            plan = geometry.select(
                poses,
                indices,
                motion.current(),
                axis,
                planning_seed=planning_seed,
                validate_plan=complete_route,
            )
        except NoFeasibleGrasp as exc:
            attempts.append(
                {
                    "attempt": attempt + 1,
                    "seed": seed,
                    "eligible": len(indices),
                    "rejected": exc.rejected,
                }
            )
            write_json(job / "planning_attempts.json", attempts)
            if attempt + 1 < config["generation_attempts"]:
                status(
                    job,
                    "retrying_grasps",
                    target=target,
                    attempt=attempt + 2,
                    detail="当前候选不可执行，正在重新生成抓取位姿",
                )
                continue
            raise RuntimeError(
                f"已尝试 {len(attempts)} 批抓取位姿，仍没有通过完整检查的候选，已停止。具体失败阶段已保存，不能仅据此判断目标不可达。"
            ) from exc
        attempts.append(
            {
                "attempt": attempt + 1,
                "seed": seed,
                "eligible": len(indices),
                "selected": plan["candidate_id"],
                "rejected": plan["rejected"],
            }
        )
        write_json(job / "planning_attempts.json", attempts)
        plan["candidate_result"] = candidate_dir.name
        plan["generation_attempt"] = attempt + 1
        approach, carry, retreat = selected["routes"]
        executed_routes = [approach, carry, retreat]
        if selected["placement"] is not None:
            executed_routes = [
                approach,
                selected["placement"]["carry"],
                selected["placement"]["retreat"],
            ]
        write_json(
            job / "trajectory.json",
            {
                "approach_s": approach.duration,
                "lift_return_s": carry.duration if carry is not None else None,
                "retreat_s": retreat.duration,
                "peak_joint_velocity_rad_s": max(
                    r.peak_velocity for r in executed_routes if r is not None
                ),
                "waypoints": selected["waypoints"],
            },
            exclusive=True,
        )
        if selected["placement"] is not None:
            plan["placement"] = selected["placement"]["record"]
        write_json(job / "plan.json", plan, exclusive=True)
        return plan, geometry, approach, carry, retreat, selected["placement"]
    raise RuntimeError("No planning attempts configured")
