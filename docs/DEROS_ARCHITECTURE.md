# Galaxea A1 Unified Runtime Architecture

The A1 and OpenArm runtimes share the `embodied-ops` HTTP and MCP skill contracts.

## Host services

The C++17 `a1-runtime` controls `/dev/a1` at 500 Hz over the reverse-engineered
MIT serial protocol on Ubuntu 22.04. `A1Client` submits targets through the relay
on `a1-control.sock`. `TelemetryIpcClient` reads snapshots from
`a1-telemetry.sock`. A separate host service owns both RealSense cameras. The
host Viser Workspace reads camera previews and telemetry and submits workflow
requests to the local supervisor.

```mermaid
flowchart TD
    Agent["LLM / VLM Agent · Evaluation Harness"]
    MCP["apps/skills/mcp_bridge.py<br/>(A1McpServer over embodied_ops.skills.SkillMcpBridge)<br/>stdio (direct in-process registry or --skill-url HTTP)"]
    HTTP["apps/skills/service.py &amp; registry.py<br/>(A1SkillService + SkillExecutionGate + SkillHttpServer + run_skill_http_server)"]
    Backend["backend/<br/>DryRunA1Backend (URDF + FastLmIkSolver)<br/>RealA1Backend (UDS gRPC -> A1RuntimeService)"]
    CamRead["CameraReader<br/>FreshCameraReader(HttpCameraReader -> :8088)<br/>or opt-in DirectCameraService"]
    LiveServer["A1 Robot service<br/>apps/robot_service/device.py"]
    Runtime["a1-runtime<br/>A1 OptControl + relay + /dev/a1"]

    Agent --> MCP
    MCP -->|"--skill-url"| HTTP
    MCP -. "in-process registry" .-> Backend
    Agent --> HTTP
    HTTP --> Backend
    HTTP --> CamRead
    Backend -->|"Real: UDS gRPC"| LiveServer
    LiveServer -->|a1-control.sock| Runtime
```

## Module matrix

| Layer | Module | Role |
| --- | --- | --- |
| Execution backends | `backend/` | `DryRunA1Backend` uses URDF FK and `FastLmIkSolver`. `RealA1Backend` connects to the A1 Robot service over local gRPC. |
| Guarded skills and MCP | `apps/skills/` | Shared `embodied_ops.skills` HTTP and MCP stdio interfaces. |
| Camera acquisition | `apps/cameras/service.py`, `hardware/camera_bridge.py` | Synchronized camera pairs over local IPC and read-only preview on `:8088`. `FreshCameraReader` consumes preview frames for live skills. |
| Robot control and telemetry | `scripts/runtime/cpp/a1_runtime.cpp`, `apps/robot_service/device.py` | Guarded serial control, LeRobot command sessions, and read-only telemetry snapshots. |
| Web Workspace and collection | `apps/teleop/`, `lerobot/direct_recording.py` | Viser Workspace on `:8767`, raw episode capture, and atomic LeRobot export. |

## Quick Start (Unified Skills & MCP)

### 1. Hardware-free dry run

```bash
# Start HTTP Skill Server (:8780) with DryRunA1Backend (URDF + FastLmIkSolver)
just skill-server dryrun

# In another terminal, run MCP stdio bridge forwarding to the HTTP server:
just skill-mcp --skill-url http://127.0.0.1:8780

# Or run MCP stdio directly in-process (no separate HTTP server needed):
just skill-mcp --backend dryrun
```

### 2. Live A1 Hardware (`real` backend + read-only camera preview)

The live backend requires the running A1 Robot service, `a1-runtime`, and the
camera preview configured under `system.web_preview`. Use `--camera-preview-url`
to override the default `http://127.0.0.1:8088`.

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
| IK solver | Kept robot-local | In-process `FastLmIkSolver` | `mink` QP-IK (7-DOF / 14-DOF) |
| Joint-limit policy | `validate_finite_vector` (finite + length) | Rejects out-of-range targets without silent clamping (`validate_joint_limits`) | Planner clamps targets within calibrated joint bounds |
| Camera preview | `CameraPreviewHttpServer` + strict `HttpCameraReader` + `FreshCameraReader` | `CameraWebPreview` (`/` dashboard + `agent`/`wrist`, `front`→`agent` alias, `:8088`) | `CameraPreviewServer` (`:8088`, reading in parallel from the single V4L2/RealSense camera owner alongside raw UDS IPC) |
