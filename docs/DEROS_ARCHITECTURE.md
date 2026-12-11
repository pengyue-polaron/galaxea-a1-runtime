# Galaxea A1 ROS-Light & Unified Runtime Architecture

This document explains how `galaxea-a1-runtime` shares the same operational and
agent-control paradigm as `openarm-runtime` through
[`embodied-ops`](https://github.com/pengyue-polaron/embodied-ops) (`>=0.14.4`, installed from PyPI) while
keeping ROS 1 at the execution and read-only telemetry boundary.

## Architecture & Current ROS Boundary

`third_party/A1_SDK/install/lib/libsignal_arm_lib.so` links `libroscpp.so`, so
`signal_arm/iarm_node` cannot run without ROS 1 and stays isolated inside the
`a1-noetic` container. All unified agent, skill, MCP, dry-run, and camera
preview layers above that boundary are ROS-free.

```mermaid
flowchart TD
    Agent["LLM / VLM Agent · Evaluation Harness"]
    MCP["apps/skills/mcp_bridge.py<br/>(A1McpServer over embodied_ops.skills.SkillMcpBridge)<br/>stdio (direct in-process registry or --skill-url HTTP)"]
    HTTP["apps/skills/service.py &amp; registry.py<br/>(A1SkillService + SkillExecutionGate + SkillHttpServer + run_skill_http_server)"]
    Backend["backend/ (ROS-free StateReader)<br/>DryRunA1Backend (URDF + FastLmIkSolver)<br/>RealA1Backend (UDS gRPC -> A1RuntimeService)"]
    CamRead["CameraReader (ROS-free)<br/>FreshCameraReader(HttpCameraReader -> :8088)<br/>or opt-in DirectCameraService"]
    LiveServer["Live Hardware Server (production)<br/>apps/robot_service/device.py + a1-noetic<br/>(iarm_node + A1 OptControl + safe_arm_command_relay)"]

    Agent --> MCP
    MCP -->|"--skill-url"| HTTP
    MCP -. "in-process registry" .-> Backend
    Agent --> HTTP
    HTTP --> Backend
    HTTP --> CamRead
    Backend -->|"Real: UDS gRPC"| LiveServer
```

## Module Matrix

| Layer | Module | ROS Dependency | Shared Base (`embodied-ops`) | Role |
| --- | --- | --- | --- | --- |
| Execution backends | `galaxea_a1_runtime/backend/` (`DryRunA1Backend`, `RealA1Backend`) | **ROS-free** | `embodied_ops.runtime` (`ArmSpec`, `ArmSample`, `RobotSnapshot`, `validate_finite_vector`) | `DryRunA1Backend` runs URDF + `FastLmIkSolver`; `RealA1Backend` speaks UDS gRPC to `A1RuntimeService` |
| Guarded skills & MCP | `galaxea_a1_runtime/apps/skills/` (`service.py`, `registry.py`, `mcp_bridge.py`) | **ROS-free** | `embodied_ops.skills` (`SkillExecutionGate`, `SkillRegistry`, `SkillHttpServer`, `run_skill_http_server`, `SkillMcpBridge`) | Unified HTTP + MCP stdio control (`just skill-server`, `just skill-mcp`) |
| Live camera web preview & HTTP reader | `hardware/web_preview.py`, `hardware/direct_cameras.py` (`make_a1_http_camera_reader`) | **ROS-free HTTP** | `embodied_ops.runtime` (`CameraFrame`, `CameraReader`, `FreshCameraReader`, `ThreadedCameraPreviewServer`, `CameraPreviewHttpServer`, strict `HttpCameraReader`) | `A1SkillService` reads `system.web_preview` (`:8088`, `front`→`agent` alias) with `FreshCameraReader` without reopening camera devices |
| Camera acquisition | `apps/cameras/service.py`, `hardware/camera_bridge.py`, `hardware/direct_cameras.py` | **ROS-free** (RealSense + V4L2/OpenCV) | `embodied_ops.runtime` (`CameraReader`, `CameraPreviewHttpServer`) | Persistent host camera owner serves raw pairs over local IPC and preview on `:8088`. `--direct-cameras` requests exclusive device ownership for the skills service. |
| Live robot server and telemetry adapter | `apps/robot_service/device.py`, `apps/observability/legacy.py` | **ROS 1** (`a1-noetic`) | `embodied_ops.runtime` | Robot execution and read-only telemetry snapshots |
| Web Workspace, raw capture, and export | `apps/teleop/{viser_workspace,workflow_portal,bag_capture,export_queue}.py`, `lerobot/direct_recording.py` | **ROS-free** (host IPC and files) | `embodied_ops.operator_panel`, `embodied_ops.workspace` (`WorkflowProvider`), `embodied_ops.export_queue`, `embodied_ops.datasets` (`AtomicLeRobotEpisode`, `lerobot`) | Host workspace on `:8767` and native raw-to-LeRobot pipeline |

## Quick Start (Unified Skills & MCP)

### 1. Hardware-free DryRun (zero ROS, zero hardware)

```bash
# Start HTTP Skill Server (:8780) with DryRunA1Backend (URDF + FastLmIkSolver)
just skill-server dryrun

# In another terminal, run MCP stdio bridge forwarding to the HTTP server:
just skill-mcp --skill-url http://127.0.0.1:8780

# Or run MCP stdio directly in-process (no separate HTTP server needed):
just skill-mcp --backend dryrun
```

### 2. Live A1 Hardware (`real` backend + read-only camera preview)

Requires the existing A1 runtime (`A1RuntimeService` UDS socket + tracker +
fail-closed relay) and the camera web preview (`system.web_preview`, default
`http://127.0.0.1:8088`, or override via `--camera-preview-url`):

```bash
# Connects to live UDS robot service & reads snapshots from :8088 without touching camera devices:
just skill-server real

# Explicit host/port or alternate camera preview URL:
just skill-server real --host 127.0.0.1 --port 8780 --camera-preview-url http://127.0.0.1:8088

# MCP bridge forwarding to the live skill server:
just skill-mcp --skill-url http://127.0.0.1:8780
```

> Camera sources are mutually exclusive: pass at most one of
> `--camera-preview-url` or `--direct-cameras` (and never combine local camera
> flags with `--skill-url`). Use `--direct-cameras` only after stopping the host
> camera service and any other process that owns the RealSense/V4L2 devices.

## Shared Paradigm vs. Robot-Specific Differences (A1 vs. OpenArm)

| Aspect | Shared (`embodied-ops`) | Galaxea A1 | OpenArm |
| --- | --- | --- | --- |
| Discovery & control routes | `/healthz`, `/api/skills/catalog`, `/api/skills/invoke`, `/api/skills/stop`, `/api/camera/{role}.jpg` | Single-arm 6-DOF + continuous gripper (`arm`) | Bimanual 7-DOF × 2 + grippers (`side`: `"left"` / `"right"`) |
| Skill module layout | `SkillRegistry`, `SkillHttpServer`, `run_skill_http_server`, `SkillMcpBridge` | `apps/skills/{service,registry,mcp_bridge}.py` | `control/{skill_server,skills_registry,grasp_pipeline,mcp_bridge}.py` |
| IK solver | Kept robot-local | `FastLmIkSolver` for Skills & GraspGenX (`TRAC-IK` remains scoped to the EEF policy bridge) | `mink` QP-IK (7-DOF / 14-DOF) |
| Joint-limit policy | `validate_finite_vector` (finite + length) | Rejects out-of-range targets without silent clamping (`validate_joint_limits`) | Planner clamps targets within calibrated joint bounds |
| Camera preview | `CameraPreviewHttpServer` + strict `HttpCameraReader` + `FreshCameraReader` | `CameraWebPreview` (`/` dashboard + `agent`/`wrist`, `front`→`agent` alias, `:8088`) | `CameraPreviewServer` (`:8088`, reading in parallel from the single V4L2/RealSense camera owner alongside raw UDS IPC) |
