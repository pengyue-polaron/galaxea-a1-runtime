# Galaxea A1 ROS-Light & Unified Runtime Architecture

This document defines how `galaxea-a1-runtime` converges with `openarm-runtime`
on the shared `embodied-ops` (`>=0.11`) core while shrinking ROS toward the single
irreducible vendor serial driver.

## Current ROS boundary vs. ROS-free layers

`third_party/A1_SDK/install/lib/libsignal_arm_lib.so` links `libroscpp.so`, so
`signal_arm/iarm_node` remains isolated inside the `a1-noetic` container.

| Layer | Module | Current ROS dependency | Shared base |
|---|---|---|---|
| Dry-run & UDS client backends | `galaxea_a1_runtime/backend/` | **ROS-free** (`DryRunA1Backend` uses URDF + `FastLmIkSolver`; `RealA1Backend` speaks UDS gRPC to `A1RuntimeService`) | `embodied_ops.runtime` (`ArmSpec`, `ArmSample`, `RobotSnapshot`) |
| Direct cameras | `galaxea_a1_runtime/hardware/direct_cameras.py` | **ROS-free** (RealSense / V4L2 single-owner threads + stdlib JPEG HTTP; opt-in replacement for ROS 2 cameras) | `embodied_ops.runtime` (`CameraFrame`, `CameraReader`) |
| Guarded skills & MCP | `galaxea_a1_runtime/apps/skills/` | **ROS-free** (`A1SkillService`, HTTP server, stdio/HTTP MCP bridge) | `embodied_ops.skills` (`SkillExecutionGate`, `SkillRegistry`, `SkillHttpServer`, `SkillMcpBridge`) |
| Inference & GraspGen | `galaxea_a1_runtime/inference/remote.py` | **ROS-free** | `embodied_ops.inference` (`ManagedInferenceLease`, `GraspGenHttpClient`, `JointActionContract`) |
| Vendor shim arbiter | `galaxea_a1_runtime/runtime/driver_shim.py` | **ROS-free** (fail-closed safety + atomic `SessionLeaseManager` + watchdog; **pending** concrete C++ UDS peer wired to `iarm_node`) | `embodied_ops.runtime.SessionLeaseManager` |
| 500 Hz OptControl math | `cpp/a1_optcontrol/` | **ROS-free** (header-only C++17 + Eigen CMake target) | Mirrors `openarm-runtime/cpp/openarm_unified_150hz/` |
| Live server host (`A1RuntimeDevice`) | `apps/robot_service/device.py` + `scripts/runtime/` | **Still uses ROS 1** (`iarm_node` + tracker + `safe_arm_command_relay.py`) until HIL shim cutover | Preserved intact for live hardware |

## Migration posture

- The existing ROS 1 launch path (`scripts/runtime/a1_runtime.sh`, `safe_arm_command_relay.py`,
  `a1_smooth_controller.cpp`) remains untouched and operational for live hardware.
- All new agent, skill, MCP, dry-run, direct camera, and inference workflows are ROS-free
  clients built directly on `embodied-ops >= 0.11`.
- Replacing the server-side ROS 1 tracker/relay containers with `cpp/a1_optcontrol/` +
  a thin C++ ROS1-to-UDS shim around `iarm_node` is intentionally staged for hardware-in-the-loop
  verification on `5090-wsj-gx`.
