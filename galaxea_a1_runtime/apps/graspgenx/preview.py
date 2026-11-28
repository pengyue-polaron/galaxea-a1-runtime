"""Run GraspGenX on a saved scene and inspect candidates without robot access."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--gripper-assets", type=Path, required=True)
    parser.add_argument("--gripper", required=True)
    parser.add_argument("--num-grasps", type=int, required=True)
    parser.add_argument("--topk", type=int, required=True)
    parser.add_argument("--collision-distance-m", type=float, required=True)
    parser.add_argument("--collision-samples", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--no-static-render", action="store_true")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if min(args.num_grasps, args.topk, args.collision_samples) <= 0:
        parser.error("Sampling and display counts must be positive")
    if not 0 < args.collision_distance_m < float("inf"):
        parser.error("Collision distance must be finite and positive")
    if args.serve and (not args.host or not args.port):
        parser.error("--serve requires explicit --host and --port")
    if not args.serve and (args.host is not None or args.port is not None):
        parser.error("Viewer host and port require --serve")
    return args


def main() -> None:
    args = parse_args()
    for directory in (args.checkpoint_root, args.gripper_assets, args.scene):
        if not directory.is_dir():
            raise FileNotFoundError(directory)
    # Configure upstream asset discovery before importing it; no implicit fetch.
    os.environ["GRASPGENX_CHECKPOINT_DIR"] = str(args.checkpoint_root.resolve())
    os.environ["GRASPGENX_GRIPPER_CFG_DIR"] = str(args.gripper_assets.resolve())

    import numpy as np
    import torch
    import trimesh
    from scipy.spatial import cKDTree

    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.samplers import run_planner_on_object
    from graspgenx.utils.checkpoint_io import load_model_cfg

    with np.load(args.scene / "scene.npz", allow_pickle=False) as data:
        points = data["scene_xyz"].astype(np.float32)
        colors = data["scene_rgb"].copy()
        target = data["target_mask"].copy()
    metadata = json.loads((args.scene / "metadata.json").read_text())
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or colors.shape != points.shape
        or target.shape != (len(points),)
        or target.dtype != bool
        or not np.isfinite(points).all()
        or target.sum() < 100
        or not (~target).any()
    ):
        raise ValueError(
            "Scene must have finite XYZ, RGB, and target/background points"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()
    cfg = load_model_cfg(
        args.checkpoint_root / "release/gen", args.checkpoint_root / "release/dis"
    )
    started = time.perf_counter()
    sampler = GraspGenXSampler(
        cfg,
        args.gripper,
        assets_dir=str(args.gripper_assets / "gripper_descriptions/assets"),
    )
    torch.cuda.synchronize()
    load_s = time.perf_counter() - started
    started = time.perf_counter()
    # Camera optical axes have no calibrated gravity direction. Diffusion avoids
    # the GraspMoE OBB branch's world-Z top-down assumption.
    poses, scores, tags, _ = run_planner_on_object(
        points[target],
        sampler,
        planner="diffusion",
        num_grasps=args.num_grasps,
        grasp_threshold=-1.0,
        topk_num_grasps=args.num_grasps,
    )
    torch.cuda.synchronize()
    inference_s = time.perf_counter() - started
    if not len(poses) or not np.isfinite(poses).all() or not np.isfinite(scores).all():
        raise RuntimeError("Model returned no finite grasp candidates")
    rotation = poses[:, :3, :3]
    if not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-3):
        raise RuntimeError("Model returned invalid rotation matrices")
    if not np.allclose(np.linalg.det(rotation), 1, atol=1e-3):
        raise RuntimeError("Model returned improper rotations")
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise RuntimeError("Model returned invalid homogeneous transforms")
    gripper = sampler.get_gripper_info()
    surface, _ = trimesh.sample.sample_surface(
        gripper.collision_mesh, args.collision_samples
    )
    tree = cKDTree(points[~target])
    # Same sampled-surface proximity criterion as upstream, using all observed
    # background points and a CPU tree instead of a dense GPU distance matrix.
    clearance = np.asarray(
        [
            min(
                float(
                    tree.query(
                        surface @ pose[:3, :3].T + pose[:3, 3],
                        workers=1,
                        distance_upper_bound=args.collision_distance_m,
                    )[0].min()
                ),
                args.collision_distance_m,
            )
            for pose in poses
        ]
    )
    free = clearance >= args.collision_distance_m
    ranked = np.argsort(scores)[::-1]
    shown = ranked[free[ranked]][: args.topk]
    np.savez_compressed(
        args.output / "grasps.npz",
        poses=poses,
        scores=scores,
        collision_free=free,
        min_observed_clearance_m=clearance,
        displayed_indices=shown,
        collision_surface_points=surface,
    )
    report = {
        "scene": metadata,
        "gripper": args.gripper,
        "gripper_matches_physical_a1": "unverified; reference asset only",
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "planner": "diffusion",
        "branches": sorted(set(tags)),
        "candidate_count": len(poses),
        "collision_free_count": int(free.sum()),
        "clearance_metric": "Lower bound capped at the configured rejection distance",
        "displayed_count": len(shown),
        "score_min_max": [float(scores.min()), float(scores.max())],
        "best_collision_free_score": float(scores[shown[0]]) if len(shown) else None,
        "load_s": load_s,
        "inference_s": inference_s,
        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "robot_execution": False,
        "limitations": [
            "Observed surface proximity only; occluded geometry and approach paths unchecked",
            "Camera frame only; no robot-base or TCP calibration",
            "Scores are model scores, not measured success probabilities",
        ],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if not args.no_static_render:
        render_static(args.output, points, colors, target, poses[shown], gripper)
    if args.serve:
        serve(args, points, colors, target, poses, scores, shown, gripper)


def render_static(output, points, colors, target, poses, gripper) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    center = np.median(points[target], axis=0)
    radius = max(np.ptp(points[target], axis=0).max() * 2, gripper.depth * 2)
    visible = np.linalg.norm(points - center, axis=1) < radius
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*points[visible][::3].T, c=colors[visible][::3] / 255, s=1)
    for pose in poses[:5]:
        for path in gripper.control_points_visualization:
            local = np.asarray(path)[:, :3]
            world = local @ pose[:3, :3].T + pose[:3, 3]
            ax.plot(*world.T, linewidth=2)
    ax.set(
        xlabel="Camera X (m)",
        ylabel="Camera Y (m)",
        zlabel="Camera Z (m)",
        title="GraspGenX: observed scene and top grasp candidates",
    )
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=-65, azim=-90)
    fig.savefig(output / "preview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def serve(args, points, colors, target, poses, scores, shown, gripper) -> None:
    import numpy as np
    import viser
    from PIL import Image

    from graspgenx.utils.viser_utils import visualize_mesh, visualize_x_grasp

    server = viser.ViserServer(host=args.host, port=args.port)
    server.gui.configure_theme(
        dark_mode=True,
        brand_color=(60, 190, 170),
        show_logo=False,
        show_share_button=False,
    )
    server.gui.main_panel.dock_right()
    server.scene.set_up_direction("-y")
    cloud = server.scene.add_point_cloud(
        "/scene", points=points, colors=colors, point_size=0.002
    )
    highlight = server.scene.add_point_cloud(
        "/target",
        points=points[target],
        colors=(255, 210, 60),
        point_size=0.003,
        visible=False,
    )
    axes = server.scene.add_frame(
        "/camera", axes_length=0.1, axes_radius=0.001, visible=False
    )
    selected_frame = server.scene.add_frame("/selected", show_axes=False)
    all_frame = server.scene.add_frame("/candidates", show_axes=False, visible=False)
    server.gui.add_markdown(
        "## AgentView 点云\nRealSense D455 / GraspGenX\n\n"
        "拖动旋转 · 滚轮缩放 · 右键平移\n\n"
        "这是已采集的场景快照，页面不控制机械臂。"
    )
    server.gui.add_markdown(
        f"**{len(points):,}** 个场景点 · **{int(target.sum()):,}** 个目标点\n\n"
        f"**{len(poses)}** 个抓取候选 / **{len(shown)}** 个展示候选通过距离筛选"
    )
    robot_plan = getattr(args, "robot_plan_data", None)
    if robot_plan is not None:
        camera_from_base = args.camera_from_base
        xyz = np.array(
            [row["action_xyz_xyzw_gripper"][:3] for row in robot_plan["waypoints"]]
        )
        xyz = xyz @ camera_from_base[:3, :3].T + camera_from_base[:3, 3]
        server.scene.add_line_segments(
            "/robot_plan/tip_path",
            points=np.stack([xyz[:-1], xyz[1:]], axis=1),
            colors=(255, 160, 30),
            line_width=3.0,
        )
        server.gui.add_markdown(
            f"**部署检查：候选 {robot_plan['candidate_id']}**（默认选中）\n\n"
            "外参：用户已确认采用；夹爪：原厂 G1，采用 CAD 名义安装变换。\n\n"
            "橙线为 arm_seg6 目标路径，已通过离线 IK；实物执行情况见下方记录。"
        )
    arrival = getattr(args, "arrival_data", None)
    if arrival is not None:
        error_mm = arrival["requested_tip_position_error_m"] * 1000
        closed = arrival.get("physical_grasp_executed", False)
        server.gui.add_markdown(
            (
                "**已执行开爪、接近和闭爪，尚未确认抓住目标**\n\n"
                if closed
                else "**真机预抓取已完成，未执行抓取闭爪**\n\n"
            )
            + f"反馈 FK 到规划目标距离：{error_mm:.1f} mm。"
            + (
                "闭爪后红盘发生位移，未继续抬升，运动服务已停止。"
                if closed
                else "本轮停在预抓取验证，未提起物体。"
            )
        )
        with server.gui.add_folder("移动后实物照片（快照）", expand_by_default=True):
            server.gui.add_image(
                np.asarray(Image.open(args.observation / "rgb.png")),
                label="末端动作后实拍",
            )
    metadata = json.loads((args.scene / "metadata.json").read_text())
    capture = Path(metadata["capture"])
    capture_report = json.loads((capture / "report.json").read_text())
    if "camera_info" in capture_report:
        info = capture_report["camera_info"]
        calibration = {
            "width": info["width"],
            "height": info["height"],
            "fx": info["k"][0],
            "fy": info["k"][4],
            "cx": info["k"][2],
            "cy": info["k"][5],
        }
    else:
        calibration = capture_report["color_intrinsics"]
    full_view = server.gui.add_button("查看整个场景")
    focus_view = server.gui.add_button("聚焦目标")
    with server.gui.add_folder("显示设置"):
        background = server.gui.add_checkbox("显示背景点云", initial_value=True)
        highlight_toggle = server.gui.add_checkbox("高亮目标", initial_value=False)
        gripper_toggle = server.gui.add_checkbox("显示选中夹爪", initial_value=True)
        candidates_toggle = server.gui.add_checkbox("显示全部候选", initial_value=False)
        axes_toggle = server.gui.add_checkbox("显示相机坐标轴", initial_value=False)
        point_size = server.gui.add_slider(
            "点大小（mm）", min=1, max=8, step=0.5, initial_value=2
        )

    def display_changed(_=None):
        with server.atomic():
            cloud.points = points if background.value else points[target]
            cloud.colors = colors if background.value else colors[target]
            cloud.point_size = point_size.value / 1000
            highlight.visible = highlight_toggle.value
            selected_frame.visible = gripper_toggle.value
            all_frame.visible = candidates_toggle.value
            axes.visible = axes_toggle.value

    for control in (
        background,
        highlight_toggle,
        gripper_toggle,
        candidates_toggle,
        axes_toggle,
        point_size,
    ):
        control.on_update(display_changed)

    for rank, i in enumerate(shown):
        visualize_x_grasp(
            server,
            f"/candidates/{rank}",
            poses[i],
            color=[70, 210, 170],
            gripper_info=gripper,
        )
    if len(shown):
        index = server.gui.add_dropdown(
            "抓取候选",
            options=[str(i + 1) for i in range(len(shown))],
            initial_value="1",
        )
        score = server.gui.add_text("模型评分", initial_value="", disabled=True)
        candidate_id = server.gui.add_text(
            "候选原始编号", initial_value="", disabled=True
        )

        def update(_=None):
            rank = int(index.value) - 1
            i = shown[rank]
            candidate_id.value = str(i)
            score.value = f"{scores[i]:.4f}"
            visualize_x_grasp(
                server,
                "/selected/grasp",
                poses[i],
                color=[20, 220, 80],
                gripper_info=gripper,
            )
            mesh = visualize_mesh(
                server,
                "/selected/mesh",
                gripper.visual_mesh,
                transform=poses[i],
                color=[80, 160, 250],
            )
            mesh.opacity = 0.6

        index.on_update(update)
        update()

    with server.gui.add_folder("原始图像与分割", expand_by_default=False):
        server.gui.add_image(
            np.asarray(Image.open(capture / "rgb.png")), label="AgentView RGB"
        )
        server.gui.add_image(
            np.asarray(Image.open(args.scene / "segmentation.png")),
            label="目标分割",
        )
    server.gui.add_markdown(
        "坐标单位：米；相机坐标系。\n\n"
        "距离筛选只检查可见点云，评分不代表实测成功率；"
        "夹爪安装精度与完整运动路径仍需验证。"
    )

    def set_camera(client, focus=False):
        center = np.median(points[target], axis=0)
        if focus:
            client.camera.position = center + np.array([0.12, -0.18, -0.38])
            client.camera.look_at = center
        else:
            client.camera.position = (0, 0, 0)
            client.camera.look_at = (0, 0, 1)
        client.camera.fov = 2 * np.arctan(
            calibration["height"] / (2 * calibration["fy"])
        )
        client.camera.up_direction = (0, -1, 0)

    @server.on_client_connect
    def connected(client):
        set_camera(client)

    @full_view.on_click
    def reset_camera(event):
        if event.client is not None:
            set_camera(event.client)

    @focus_view.on_click
    def focus_camera(event):
        if event.client is not None:
            set_camera(event.client, focus=True)

    print(f"Viewer ready: http://{args.host}:{args.port}", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
