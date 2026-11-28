"""Supervised operator-panel workflow: real AI dialog -> owned pick/reset job."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import time

from .demo_config import load_demo_config
from .demo_agent import interpret, locate
from .pick_config import load_pick_config
from .pick_service import TERMINAL_PHASES, cancel, select, service_state, submit
from galaxea_a1_runtime.configuration.system import load_system_config

PHASES = {
    "accepted": "任务已接收",
    "starting": "连接机械臂",
    "resetting": "恢复初始位置",
    "awaiting_target_box": "观察当前场景",
    "generating_grasps": "生成抓取位姿",
    "planning": "规划抓取路径",
    "retrying_grasps": "正在换一批抓取位姿",
    "grasping": "正在抓取",
    "placing": "搬运到指定位置",
    "releasing": "放下并松爪",
    "lifted_observe": "抬起展示",
    "returning": "放回目标并复位",
    "completed": "动作完成，已回到初始位置",
    "empty_grasp": "这次没有夹住目标",
    "failed": "动作已停止",
    "stopped": "已停止",
    "cancelled": "已取消",
}


def emit(kind, **values):
    print(
        "[DEMO] " + json.dumps({"type": kind, **values}, ensure_ascii=False), flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--message")
    action.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    config = load_demo_config(args.config)
    pick = load_pick_config(config.pick_config)
    system = load_system_config(pick.paths["system"])
    job = None

    def interrupt(signum, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, interrupt)
    try:
        if args.reset:
            intent = {
                "action": "reset",
                "target": "",
                "reply": "好，机械臂正在恢复初始位置。",
            }
        else:
            if not args.message.strip() or len(args.message) > 2000:
                raise ValueError("请输入简短的演示指令。")
            emit("phase", phase="thinking", label="正在处理指令")
            last_path = pick.spool / "status.json"
            previous = json.loads(last_path.read_text()) if last_path.exists() else {}
            intent = interpret(
                config,
                args.message,
                {k: previous.get(k) for k in ("target", "phase", "detail")},
            )
        emit("assistant", text=intent["reply"])
        if intent["action"] == "chat":
            return
        if intent["action"] == "stop":
            active = service_state(pick)["job_id"]
            if active:
                cancel(pick, active)
                emit("assistant", text="停止请求已发送。")
            else:
                emit("assistant", text="当前没有正在执行的机械臂任务。")
            return
        job = submit(
            pick,
            target=intent["target"]
            if intent["action"] in {"pick", "pick_place"}
            else None,
            destination=intent.get("destination")
            if intent["action"] == "pick_place"
            else None,
            reset=intent["action"] == "reset",
            owner_pid=os.getpid(),
        )
        emit("job", job_id=job.name, target=intent["target"] or "复位")
        handled = None
        last_phase = None
        while True:
            state_path = job / "status.json"
            state = (
                json.loads(state_path.read_text())
                if state_path.exists()
                else {"phase": "accepted"}
            )
            phase = state["phase"]
            if phase != last_phase:
                emit(
                    "phase",
                    phase=phase,
                    label=PHASES.get(phase, phase),
                    target=state.get("target", intent["target"]),
                )
                last_phase = phase
                if phase == "retrying_grasps":
                    emit("assistant", text="这批位姿不合适，正在自动换一批。")
            if phase == "awaiting_target_box":
                request = json.loads((job / "selection_request.json").read_text())
                if handled == request["request_id"]:
                    time.sleep(0.2)
                    continue
                handled = request["request_id"]
                if request.get("feedback"):
                    emit(
                        "assistant",
                        text="原空位不合适，正在你指定的区域重新选择放置位置。",
                    )
                result = locate(
                    config,
                    intent["target"],
                    Path(request["image"]),
                    width=system.cameras.front.width,
                    height=system.cameras.front.height,
                    destination=request.get("destination"),
                    depth_path=Path(request["image"]).with_name("capture.npz"),
                    feedback=request.get("feedback"),
                )
                if not result["found"]:
                    raise RuntimeError(
                        f"当前画面无法明确找到{intent['target']}或指定的空放置区域，请调整摆放或描述。"
                        if request.get("destination")
                        else f"当前画面无法明确找到{intent['target']}，请调整摆放或描述。"
                    )
                select(
                    pick,
                    job.name,
                    handled,
                    request["image_sha256"],
                    result["box"],
                    place_box=result.get("place_box"),
                )
                emit("assistant", text=f"已找到{intent['target']}，开始生成抓取动作。")
            active = service_state(pick)["job_id"]
            if phase in TERMINAL_PHASES and active != job.name:
                if phase == "completed":
                    emit(
                        "assistant",
                        text="已完成，机械臂已回到初始位置。可以给我下一个目标。",
                    )
                    return
                if phase == "empty_grasp":
                    emit("assistant", text="这次没有夹住，已经退回初始位置。")
                    return
                raise RuntimeError(
                    state.get("error") or state.get("detail") or PHASES[phase]
                )
            time.sleep(0.2)
    except KeyboardInterrupt:
        emit("assistant", text="已收到停止指令，正在停止当前动作。")
    except Exception as exc:
        emit("error", text=str(exc))
        raise
    finally:
        if job is not None:
            cancel(pick, job.name)
            deadline = time.monotonic() + 45
            while (
                service_state(pick)["job_id"] == job.name
                and time.monotonic() < deadline
            ):
                time.sleep(0.1)
            if service_state(pick)["job_id"] == job.name:
                raise RuntimeError(
                    "Robot cleanup has not completed; do not start another action"
                )


if __name__ == "__main__":
    main()
