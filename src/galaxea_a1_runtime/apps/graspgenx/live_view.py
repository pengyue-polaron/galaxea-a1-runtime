"""Read-only live cloud and latest generated grasp, on separate minimal viewers."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from galaxea_a1_runtime.configuration.system import load_system_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, required=True)
    parser.add_argument("--pointcloud-port", type=int, required=True)
    parser.add_argument("--grasp-port", type=int, required=True)
    parser.add_argument("--camera-info", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--initial-result", required=True)
    parser.add_argument("--initial-candidate", type=int)
    parser.add_argument("--pick-status", type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--hz", type=float, required=True)
    parser.add_argument("--stride", type=int, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.hz) or args.hz <= 0 or args.stride < 1:
        parser.error("Display hz and stride must be positive")
    system = load_system_config(args.system)
    ports = (args.pointcloud_port, args.grasp_port)
    if ports[0] == ports[1] or not all(1 <= port <= 65535 for port in ports):
        parser.error("Choose distinct valid viewer ports")
    info = json.loads(args.camera_info.read_text())
    front = system.cameras.front
    if (info["width"], info["height"]) != (front.width, front.height):
        raise ValueError("CameraInfo size differs from System")
    if (
        info["frame_id"] != "front_color_optical_frame"
        or info["distortion_model"] != "plumb_bob"
    ):
        raise ValueError("Expected AgentView optical CameraInfo")

    import cv2
    import viser
    from galaxea_a1_runtime.hardware.camera_bridge import CameraBridgeReaders

    servers = []
    readers = CameraBridgeReaders(system.cameras)
    try:
        for port in ports:
            server = viser.ViserServer(host=args.host, port=port)
            servers.append(server)
            server.gui.configure_theme(
                dark_mode=True,
                control_width="small",
                show_logo=False,
                show_share_button=False,
            )
            server.gui.main_panel.minimize()
            server.scene.set_up_direction("-y")

            def camera(client):
                client.camera.position = (0.0, -0.15, -0.35)
                client.camera.look_at = (0.0, 0.1, 0.9)
                client.camera.up_direction = (0.0, -1.0, 0.0)

            server.on_client_connect(camera)
            button = server.gui.add_button("重置视角")

            def reset(event):
                if event.client is not None:
                    camera(event.client)

            button.on_click(reset)
        live_server, grasp_server = servers
        live_status = live_server.gui.add_markdown("等待相机")
        grasp_status = grasp_server.gui.add_markdown("等待抓取位姿")
        live = live_server.scene.add_point_cloud(
            "/cloud",
            points=np.zeros((1, 3)),
            colors=(180, 180, 180),
            point_size=0.003,
            visible=False,
        )
        scene = grasp_server.scene.add_point_cloud(
            "/scene",
            points=np.zeros((1, 3)),
            colors=(180, 180, 180),
            point_size=0.002,
            visible=False,
        )
        target = grasp_server.scene.add_point_cloud(
            "/target",
            points=np.zeros((1, 3)),
            colors=(230, 190, 95),
            point_size=0.003,
            visible=False,
        )
        grasp = grasp_server.scene.add_point_cloud(
            "/grasp",
            points=np.zeros((1, 3)),
            colors=(120, 225, 160),
            point_size=0.003,
            visible=False,
        )

        def load_result(result, candidate=None):
            report = json.loads((result / "report.json").read_text())
            if report["scene"]["camera_serial"] != front.serial:
                raise ValueError("Saved grasp camera mismatch")
            with np.load(
                Path(report["arguments"]["scene"]) / "scene.npz", allow_pickle=False
            ) as data:
                scene.points = data["scene_xyz"].copy()
                scene.colors = data["scene_rgb"].copy()
                target.points = data["scene_xyz"][data["target_mask"]].copy()
            with np.load(result / "grasps.npz", allow_pickle=False) as data:
                if candidate is None:
                    good = np.flatnonzero(data["collision_free"])
                    candidate = int(good[0]) if len(good) else 0
                if not 0 <= candidate < len(data["poses"]):
                    raise ValueError("Saved candidate out of range")
                pose = data["poses"][candidate]
                grasp.points = (
                    data["collision_surface_points"] @ pose[:3, :3].T + pose[:3, 3]
                )
                color = (
                    (120, 225, 160)
                    if data["collision_free"][candidate]
                    else (230, 120, 120)
                )
                grasp.colors = np.tile(
                    np.asarray(color, dtype=np.uint8), (len(grasp.points), 1)
                )
            scene.visible = target.visible = grasp.visible = True
            grasp_status.content = str(report["scene"]["target"])

        load_result(args.result_root / args.initial_result, args.initial_candidate)
        v, u = np.mgrid[0 : front.height : args.stride, 0 : front.width : args.stride]
        rays = cv2.undistortPoints(
            np.stack([u.ravel(), v.ravel()], axis=1).astype(float)[:, None],
            np.asarray(info["k"]).reshape(3, 3),
            np.asarray(info["d"]),
        )[:, 0]
        readers.start(timeout_s=system.startup.feedback_timeout_s)
        print(
            f"Read-only cloud :{args.pointcloud_port}, grasp :{args.grasp_port}",
            flush=True,
        )
        last_seq, last_result = None, None
        while True:
            if args.pick_status and args.pick_status.is_file():
                try:
                    pick = json.loads(args.pick_status.read_text())
                    job = args.pick_status.parent / "jobs" / pick["job_id"]
                    plan_path = job / "plan.json"
                    if plan_path.is_file():
                        plan = json.loads(plan_path.read_text())
                        result = (
                            job / plan.get("candidate_result", "candidates")
                        ).resolve()
                        if result.parent != job.resolve():
                            raise ValueError("Candidate result outside job")
                        candidate = plan["candidate_id"]
                        revision = (str(result), candidate)
                        if revision != last_result:
                            load_result(result, candidate)
                            last_result = revision
                    elif pick.get("target") != "复位":
                        # Never display an unvalidated first candidate as the selected grasp.
                        scene.visible = target.visible = grasp.visible = False
                        last_result = None
                        grasp_status.content = (
                            "没有可执行位姿"
                            if pick["phase"] in {"failed", "stopped", "cancelled"}
                            else "正在筛选抓取位姿"
                        )
                except (OSError, ValueError, KeyError, IndexError):
                    scene.visible = target.visible = grasp.visible = False
                    grasp_status.content = "抓取位姿暂不可用"
            pair = readers.latest_pair()
            sample = pair[0] if pair else None
            fresh = (
                sample is not None
                and 0
                <= time.monotonic() - sample.monotonic_s
                <= system.cameras.max_age_s
                and readers.exception() is None
            )
            live.visible = fresh
            live_status.content = "实时" if fresh else "等待相机"
            if fresh and sample.seq != last_seq:
                depth = sample.value.depth_mm
                if depth is None:
                    raise RuntimeError("Aligned depth unavailable")
                z = depth[v, u].ravel().astype(float) / 1000
                valid = np.isfinite(z) & (z > 0)
                live.points = np.c_[rays[valid] * z[valid, None], z[valid]].astype(
                    np.float32
                )
                live.colors = sample.value.color_bgr[v, u, ::-1].reshape(-1, 3)[valid]
                last_seq = sample.seq
            time.sleep(1 / args.hz)
    except KeyboardInterrupt:
        pass
    finally:
        readers.close()
        for server in servers:
            server.stop()


if __name__ == "__main__":
    main()
