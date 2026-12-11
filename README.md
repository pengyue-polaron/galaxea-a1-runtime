<h1 align="center">Galaxea A1 Runtime</h1>

<p align="center">
  Native zero-ROS real-time control, teleoperation, LeRobot data collection, and policy deployment for the Galaxea A1 arm.
</p>

<p align="center">
  <img alt="A1 OptControl" src="https://img.shields.io/badge/Control-A1_OptControl-0F766E">
  <a href="https://huggingface.co/docs/lerobot/v0.6.0/en/integrate_hardware"><img alt="LeRobot 0.6" src="https://img.shields.io/badge/LeRobot-0.6-2C5E8A"></a>
  <img alt="Zero ROS · C++17" src="https://img.shields.io/badge/Stack-Zero_ROS_%C2%B7_C%2B%2B17-2E7D6B">
  <a href="https://arxiv.org/abs/2607.08283"><img alt="arXiv 2607.08283" src="https://img.shields.io/badge/arXiv-2607.08283-B31B1B?logo=arxiv&amp;logoColor=white"></a>
</p>

<p align="center">
  <img src="assets/images/a1-teleoperation-setup.png" width="88%" alt="Galaxea A1 follower and modified SO-101 leader">
</p>

## Overview

`galaxea-a1-runtime` is the native host runtime for the six-degree-of-freedom Galaxea A1 arm, built on [`embodied-ops`](https://github.com/pengyue-polaron/embodied-ops). It removes the vendor ROS and Docker stack completely in favor of a standalone C++17 `a1-runtime` communicating directly over the MIT USB-CDC serial protocol, paired with an in-process `FastLmIkSolver` and a clean `src/galaxea_a1_runtime/` Python package. Operational workflows, including the Web Workspace, camera previews, background LeRobot export, and guarded HTTP and MCP skills, come directly from `embodied-ops`.

## Hardware Setup

The reference workstation pairs a Galaxea A1 follower arm with a modified SO-101 leader arm for teleoperation, an Intel RealSense D405 mounted on the wrist, and a stationary AgentView RealSense camera framing the tabletop workspace. A dedicated host camera service owns both cameras and fans out frames to the Web Workspace, raw episode recorder, and policy servers without device contention.

<p align="center">
  <img src="assets/images/a1-d405-wrist-camera.png" width="520" alt="Intel RealSense D405 wrist camera mounted on the Galaxea A1">
</p>

Printed hardware files: [D405 wrist-camera holder](assets/cad/d405_wrist_camera_holder/README.md) · [Modified SO-101 leader parts](assets/cad/so100_leader/README.md)

## Core Capabilities

- **Native Real-Time Control**: `A1 OptControl` runs inside `a1-runtime` behind a fail-closed relay. Applications command motion over private Unix sockets via `A1Client` and observe state over `a1-telemetry.sock`.
- **Teleoperation and Background Collection**: Pair the A1 follower with the SO-101 leader for smooth human demonstrations. Raw episodes stream directly to disk and export into canonical LeRobotDataset v3.0 in the background through `embodied_ops.export_queue`.
- **Policy Inference and Continuous GraspGenX**: Deploy LingBot, OpenPI pi0.5, TFP, and continuous zero-stop GraspGenX pick-and-place pipelines through unified timed-chunk and streaming interfaces.
- **Unified Web Workspace and Guarded Skills**: Monitor cameras, 3D joint telemetry, inference framing overlays, diagnostics, and logs in the shared `embodied-ops` Web Workspace, and expose guarded A1 manipulation to AI agents through `just skill-server` and `just skill-mcp`.

## Optimizations Over the Official Stack

The official Galaxea controller suffers from corner overshoot, wrist vibration, workspace stalls at extended reach, and static sag under unmodeled payloads. **A1 OptControl** replaces the vendor loop with a high-frequency native C++17 controller combining full URDF inverse dynamics, calibrated joint friction, a bounded online disturbance observer, G2 corner blending, and position-priority analytical IK.

| Benchmark | Official Controller | A1 OptControl |
| --- | --- | --- |
| Fast 4-corner box | 0.18 m/s peak, 19.8 mm error | **0.41 m/s peak, 1.3 mm error** |
| Far reach at 0.58 m | 11.5 mm error | **2.3 mm error** |
| Fine micro-tracking RMS | 2.7 mm | **1.0 mm** |
| 20-cycle large sweep | 81.9 s, 10.5 mm far error | **55.9 s, 1.8 mm far error** |
| Heavy bottle lift sag | -7.0 mm constant | **-5.5 mm adapting to -2.8 mm** |

### Fast Motion, Far Reach, and Vibration Rejection

<p align="center">
  <img src="docs/assets/a1_control/ab_side_by_side.webp" width="84%" alt="Side-by-side comparison of official controller shaking and drifting vs A1 OptControl gliding smoothly">
</p>

<p align="center">
  <img src="docs/assets/a1_control/fig1_vendor_vs_smooth_ab.png" width="100%" alt="Official controller vs A1 OptControl across fast box, far reach, fine path tracking, and command smoothness">
</p>

### Repeatability and Unmodeled Payload Adaptation

<p align="center">
  <img src="docs/assets/a1_control/water_bottle_payload.webp" width="84%" alt="Heavy water bottle lift test showing official controller constant sag vs A1 OptControl online adaptation">
</p>

<p align="center">
  <img src="docs/assets/a1_control/fig2_repeatability_and_payload.png" width="100%" alt="20-cycle sweep repeatability and heavy water bottle lift payload sag comparison">
</p>

### Continuous GraspGenX Pick, Lift, and Place

<p align="center">
  <img src="docs/assets/a1_control/graspgenx_fluid_pick.webp" width="60%" alt="Continuous zero-stop GraspGenX multi-object pick, lift, and place with A1 OptControl">
</p>

See [`docs/CONTROL_AND_KINEMATICS.md`](docs/CONTROL_AND_KINEMATICS.md) for controller design, parameter export, and full experimental plots.

## Research, Dependencies, and Quick Start

### Research

The real-robot manipulation experiments in [TFP: Temporally Conditioned Memory-Fusion Policies for Visuomotor Learning](https://arxiv.org/abs/2607.08283) were developed and evaluated on this Galaxea A1 platform.

Yushen Liang, Yue Peng, Baosheng Jin, et al. · SemRob 2026 @ RSS 2026

### Dependencies

| Package | Source | Responsibility |
| --- | --- | --- |
| [`embodied-ops[lerobot-dataset,web]`](https://github.com/pengyue-polaron/embodied-ops) `>=0.15.0` | PyPI | Unified Web Workspace, camera preview transport, guarded HTTP and MCP skills, inference leases, background export worker, and LeRobot v3/v2.1 mechanics |
| [`lerobot-robot-galaxea-a1`](https://github.com/pengyue-polaron/lerobot-robot-galaxea-a1) | Git submodule `external/` | Auto-discovered LeRobot `Robot` client talking over `galaxea-a1-runtime-protocol` |
| [`lerobot-teleoperator-galaxea-a1-so-leader`](https://github.com/pengyue-polaron/lerobot-teleoperator-galaxea-a1-so-leader) | Git submodule `external/` | Auto-discovered LeRobot `Teleoperator` for the modified SO-101 leader |
| `A1_SDK` and `lerobot` | Vendored `third_party/` | A1 URDF and meshes, and unpatched LeRobot 0.6 baseline |

### Install and Launch

Install `g++`, `libeigen3-dev`, `just`, and `uv` on Linux. On CPU-only development machines, prefix setup with `UV_TORCH_BACKEND=cpu`.

```bash
git submodule update --init --recursive
just setup
just check
just build-runtime
```

Start the native runtime, persistent cameras, and unified Web Workspace:

```bash
scripts/runtime/a1_runtime.sh start
just cameras start
just web-setup
```

Collect demonstrations, launch guarded skills, or command motion directly from Python:

```bash
# Collect episodes with Web Workspace controls or terminal controls
just collect <experiment> "<exact prompt>"
just collect-cli <experiment> "<exact prompt>"

# Guarded HTTP skill server and MCP stdio bridge
just skill-server dryrun
just skill-mcp --skill-url http://127.0.0.1:8780
just skill-server real
```

```python
from galaxea_a1_runtime.kinematics import A1MotionClient

with A1MotionClient() as arm:
    arm.goto_xyz(0.45, 0.0, 0.32, profile="normal")
```

### Repository Map

| Path | Purpose |
| --- | --- |
| `scripts/runtime/cpp/` | Native C++17 A1 driver, relay, dynamics, trajectories, and Cartesian planner |
| `src/galaxea_a1_runtime/kinematics/` | Control parameters, URDF dynamics, motion utilities, and `A1MotionClient` |
| `src/galaxea_a1_runtime/hardware/` | Direct serial and camera bridges plus `FastLmIkSolver` |
| `src/galaxea_a1_runtime/apps/` | Teleop, Web Workspace, GraspGenX, LingBot, pi0.5, reset, and operator panel apps |
| `configs/` | Tracked system, camera, grasp, pose, and model deployment contracts |
| [`docs/CONTROL_AND_KINEMATICS.md`](docs/CONTROL_AND_KINEMATICS.md) | A1 OptControl architecture and hardware benchmarks |
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md) | Bring-up, verification, and recovery procedures |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layer boundaries, ownership, and artifact layout |
