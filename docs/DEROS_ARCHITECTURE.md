# Galaxea A1 ROS-Light & Unified Runtime Architecture

This document explains how `galaxea-a1-runtime` shares the same operational and
agent-control paradigm as `openarm-runtime` through
[`embodied-ops`](../external/embodied-ops/docs/ARCHITECTURE.md) (`>=0.12`) while
shrinking ROS toward the single irreducible closed-source vendor driver.

## Architecture & Current ROS Boundary

`third_party/A1_SDK/install/lib/libsignal_arm_lib.so` links `libroscpp.so`, so
`signal_arm/iarm_node` cannot be invoked without ROS 1 and remains isolated
inside the `a1-noetic` container. Everything above that driver boundary is
designed to be ROS-free.

```mermaid
flowchart TD
    Agent["LLM / VLM Agent · Evaluation Harness"]
    MCP["apps/skills/mcp_bridge.py<br/>(A1McpServer over embodied_ops.skills.SkillMcpBridge)<br/>stdio (direct in-process registry or --skill-url HTTP)"]
    HTTP["apps/skills/service.py &amp; registry.py<br/>(A1SkillService + SkillExecutionGate + SkillHttpServer + run_skill_http_server)"]
    Backend["backend/ (ROS-free StateReader)<br/>DryRunA1Backend (URDF + FastLmIkSolver)<br/>RealA1Backend (UDS gRPC -> A1RuntimeService)"]
    CamRead["CameraReader (ROS-free)<br/>HttpCameraReader -> CameraWebPreview (:8088)<br/>or opt-in DirectCameraService"]
    LiveServer["Live Hardware Server (current production)<br/>apps/robot_service/device.py + a1-noetic<br/>(iarm_node + A1 OptControl + safe_arm_command_relay)"]
    Staged["Staged ROS-Free Control &amp; Inference (HIL-pending)<br/>runtime/driver_shim.py · cpp/a1_optcontrol/ · inference/remote.py"]

    Agent --> MCP
    MCP -->|"--skill-url"| HTTP
    MCP -. "in-process registry" .-> Backend
    Agent --> HTTP
    HTTP --> Backend
    HTTP --> CamRead
    Backend -->|"Real: UDS gRPC"| LiveServer
    LiveServer -. "Future HIL cutover" .-> Staged
```

## Module Status Matrix (Live vs. Staged)

| Layer | Module | ROS Dependency | Shared Base (`embodied-ops`) | Current Status |
| --- | --- | --- | --- | --- |
| Execution backends | `galaxea_a1_runtime/backend/` (`DryRunA1Backend`, `RealA1Backend`) | **ROS-free** | `embodied_ops.runtime` (`ArmSpec`, `ArmSample`, `RobotSnapshot`, `validate_finite_vector`) | **Usable today** (`DryRunA1Backend` uses tracked URDF + `FastLmIkSolver`; `RealA1Backend` connects over UDS gRPC to `A1RuntimeService`) |
| Guarded skills & MCP | `galaxea_a1_runtime/apps/skills/` (`service.py`, `registry.py`, `mcp_bridge.py`) | **ROS-free** | `embodied_ops.skills` (`SkillExecutionGate`, `SkillRegistry`, `SkillHttpServer`, `run_skill_http_server`, `SkillMcpBridge`) | **Usable today** (`just skill-server`, `just skill-mcp`; stdio MCP with optional `--skill-url` HTTP forwarding) |
| Live camera web preview & HTTP reader | `hardware/web_preview.py`, `hardware/direct_cameras.py` (`make_a1_http_camera_reader`) | **ROS-free HTTP** (reads frames from active camera owner) | `embodied_ops.runtime` (`CameraFrame`, `CameraReader`, `FreshCameraReader`, `CameraPreviewHttpServer`, strict `HttpCameraReader`) | **Usable today** — `A1SkillService` defaults to `system.web_preview` (`:8088`, `/snapshot/agent.jpg`, `/snapshot/wrist.jpg`, `front`→`agent` alias) wrapped in `FreshCameraReader` without reopening devices |
| Direct Python cameras | `hardware/direct_cameras.py` (`DirectCameraService`, `create_direct_camera_preview_server`) | **ROS-free** (RealSense + V4L2/OpenCV) | `embodied_ops.runtime` (`CameraReader`, `CameraPreviewHttpServer`) | **Opt-in / Staged** (`--direct-cameras`); exclusive device owner — do **not** run simultaneously with the ROS 2 camera container |
| 500 Hz OptControl math headers | `cpp/a1_optcontrol/CMakeLists.txt` | **ROS-free** (C++17 + Eigen3 header-only target) | Mirrors `openarm-runtime/cpp/openarm_unified_150hz/` | **Staged** — configures & compiles without ROS; live container still runs `scripts/runtime/native/a1_smooth_controller.cpp` |
| Vendor shim arbiter | `galaxea_a1_runtime/runtime/driver_shim.py` | **ROS-free** (`A1VendorShimCoordinator` + `InMemoryVendorDriver`) | `embodied_ops.runtime.SessionLeaseManager`, `JointActionContract` | **Staged (HIL-pending)** — awaits thin C++ ROS1-to-UDS bridge around `iarm_node` |
| Remote inference & GraspGen helpers | `galaxea_a1_runtime/inference/remote.py` | **ROS-free** | `embodied_ops.inference` (`ManagedInferenceLease`, `GraspGenHttpClient`, `ExternalEndpointProvider`) | **Staged** — existing `apps/pi05`, `apps/lingbot`, and `apps/graspgenx` keep their current transports until migrated |
| Live robot server & cameras | `apps/robot_service/device.py`, `apps/cameras/ros2_pipeline.py`, `scripts/runtime/` | **ROS 1** (`a1-noetic` control) + **ROS 2** (cameras/Foxglove) | `embodied_ops.operator_panel`, `embodied_ops.foxglove`, `embodied_ops.datasets.lerobot` | **Active production path** on `5090-wsj-gx` |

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
> flags with `--skill-url`). Only pass `--direct-cameras` when the ROS 2 camera
> container is **stopped** and no other process owns the RealSense/V4L2 devices.

## Shared Paradigm vs. Robot-Specific Differences (A1 vs. OpenArm)

| Aspect | Shared (`embodied-ops`) | Galaxea A1 | OpenArm |
| --- | --- | --- | --- |
| Discovery & control routes | `/healthz`, `/api/skills/catalog`, `/api/skills/invoke`, `/api/skills/stop`, `/api/camera/{role}.jpg` | Single-arm 6-DOF + continuous gripper (`arm`) | Bimanual 7-DOF × 2 + grippers (`side`: `"left"` / `"right"`) |
| MCP transport | `SkillMcpBridge` (stdio, dedicated stop fast-path, `stop_generation` epoch) | `robot_get_state`, `robot_move_joints` (`q_rad` length 6), `robot_move_eef`, `robot_stop`, etc. | `robot_get_state`, `robot_move_joints` (`side` + 7 values), `robot_move_bimanual_eef`, `robot_stop`, etc. |
| IK solver | Kept robot-local | `FastLmIkSolver` for Skills & GraspGenX (`TRAC-IK` remains scoped to the EEF policy bridge) | `mink` QP-IK (7-DOF / 14-DOF) |
| Joint-limit policy | `validate_finite_vector` (finite + length) | Rejects out-of-range targets without silent clamping (`validate_joint_limits`) | Planner clamps targets within calibrated joint bounds |
| Camera preview | `CameraPreviewHttpServer` + `HttpCameraReader` | `CameraWebPreview` (`/` dashboard + `agent`/`wrist`, `front`→`agent` alias, `:8088`) | `CameraPreviewServer` (`:8088`, reading in parallel from the single V4L2/RealSense camera owner alongside raw UDS IPC) |

## HIL Cutover Checklist (When Live Robot Is Idle)

1. Implement the minimal C++ ROS1-to-UDS bridge wrapping `signal_arm/iarm_node`
   inside `a1-noetic`.
2. Wire `A1VendorShimCoordinator` (`runtime/driver_shim.py`) and
   `cpp/a1_optcontrol/` behind `A1RuntimeService` and validate E-stop, watchdog
   timeout, and tracking error against the existing ROS 1 benchmarks.
3. Migrate `apps/graspgenx`, `apps/pi05`, and `apps/teleop` to consume
   `DirectCameraService` / `GraspGenHttpClient` once active field edits on
   `5090-wsj-gx` are merged.
