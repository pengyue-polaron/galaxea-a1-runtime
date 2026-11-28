"""Read-only LAN viewer for saved A1 multi-pose registration results."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from galaxea_a1_runtime.apps.graspgenx.calibration import read_record
from galaxea_a1_runtime.apps.graspgenx.model_registration import arm_surface
from galaxea_a1_runtime.configuration.system import load_system_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    import viser

    system = load_system_config(args.system)
    result = read_record(args.result / "report.json")
    pose = np.asarray(result["camera_from_base"])
    rows = result["views"]
    labels = [
        f"{Path(row['capture']).name} · {'拟合' if row['role'] == 'training' else '留出验证'}"
        for row in rows
    ]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Result views must be nonempty and uniquely named")
    views = []
    for row in rows:
        capture = Path(row["capture"])
        report = read_record(capture / "report.json")
        with np.load(capture / "capture.npz", allow_pickle=False) as archive:
            points, colors, rgb = (
                archive["xyz_m"].copy(),
                archive["point_rgb"].copy(),
                archive["color_bgr"][:, :, ::-1].copy(),
            )
        mesh, _, _, _ = arm_surface(system, report, 1000)
        mesh.apply_transform(pose)
        views.append((points, colors, rgb, mesh, report))
    server = viser.ViserServer(host=args.host, port=args.port)
    server.gui.configure_theme(
        dark_mode=True,
        brand_color=(40, 180, 170),
        show_logo=False,
        show_share_button=False,
    )
    server.gui.main_panel.dock_right()
    server.scene.set_up_direction("-y")
    server.gui.add_markdown(
        "## A1 多姿态标定检查\nAgentView D455 · 右侧机械臂\n\n**外参初值，尚未通过实物精度验证。**\n\n历史采样展示，不是实时画面；页面没有机械臂控制入口。"
    )
    selector = server.gui.add_dropdown(
        "采集姿态", options=labels, initial_value=labels[-1]
    )
    status = server.gui.add_markdown("")
    cloud = server.scene.add_point_cloud(
        "/scene", points=views[-1][0], colors=views[-1][1], point_size=0.002
    )
    mesh_handle = server.scene.add_mesh_simple(
        "/arm",
        vertices=views[-1][3].vertices,
        faces=views[-1][3].faces,
        color=(255, 195, 40),
        opacity=0.55,
    )
    with server.gui.add_folder("叠加显示"):
        show_cloud = server.gui.add_checkbox("场景点云", initial_value=True)
        show_arm = server.gui.add_checkbox("黄色机械臂模型", initial_value=True)
        opacity = server.gui.add_slider(
            "模型透明度", min=0.1, max=1.0, step=0.05, initial_value=0.55
        )
        point_size = server.gui.add_slider(
            "点大小（mm）", min=1.0, max=6.0, step=0.5, initial_value=2.0
        )
        focus = server.gui.add_button("聚焦右臂")
        whole = server.gui.add_button("相机原始视角")
    with server.gui.add_folder("原始 RGB", expand_by_default=False):
        image_handle = server.gui.add_image(views[-1][2], label="当前采样图像")
    server.gui.add_markdown(
        "距离统计：可见表面之间的最近距离，**不等于抓取定位误差**。\n\n模型未包含相机支架、线缆及准确的活动手指。标为“留出验证”的姿态不参与联合拟合，用于检查跨姿态表现。\n\n拖动旋转 · 滚轮缩放 · 右键平移"
    )

    def update(_=None):
        nonlocal mesh_handle
        i = labels.index(selector.value)
        points, colors, rgb, mesh, _ = views[i]
        row = rows[i]
        a, b = row["model_distance_quantiles_m"], row["observed_distance_quantiles_m"]
        with server.atomic():
            cloud.points, cloud.colors = points, colors
            cloud.visible = show_cloud.value
            cloud.point_size = point_size.value / 1000
            mesh_handle.remove()
            mesh_handle = server.scene.add_mesh_simple(
                "/arm",
                vertices=mesh.vertices,
                faces=mesh.faces,
                color=(255, 195, 40),
                opacity=opacity.value,
                visible=show_arm.value,
            )
            image_handle.image = rgb
            status.content = f"**{'留出验证' if row['role'] == 'held_out' else '参与拟合'}** · {len(points):,} 个点\n\n| 表面距离 | 中位数 | 95% 分位 |\n|---|---:|---:|\n| 模型 → 点云 | {a[0] * 1000:.1f} mm | {a[3] * 1000:.1f} mm |\n| 点云 → 模型 | {b[0] * 1000:.1f} mm | {b[3] * 1000:.1f} mm |"

    for control in (selector, show_cloud, show_arm, opacity, point_size):
        control.on_update(update)
    update()

    def camera(client, focused):
        center = np.array([0.29, -0.27, 0.8])
        client.camera.position = center + [0, -0.08, -0.65] if focused else (0, 0, 0)
        client.camera.look_at = center if focused else (0, 0, 1)
        client.camera.up_direction = (0, -1, 0)
        k = views[0][4]["camera_info"]
        client.camera.fov = 2 * np.arctan(k["height"] / (2 * k["k"][4]))

    @server.on_client_connect
    def connected(client):
        camera(client, False)

    @focus.on_click
    def focused(event):
        if event.client is not None:
            camera(event.client, True)

    @whole.on_click
    def reset(event):
        if event.client is not None:
            camera(event.client, False)

    print(f"Registration review ready: http://{args.host}:{args.port}", flush=True)
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
