<h1 align="center">Galaxea A1 Runtime</h1>

<p align="center">
  Optimized control, teleoperation, LeRobot data collection, and policy deployment for the Galaxea A1 arm.
</p>

<p align="center">
  <img alt="A1 OptControl" src="https://img.shields.io/badge/Control-A1_OptControl-0F766E">
  <a href="https://huggingface.co/docs/lerobot/v0.6.0/en/integrate_hardware"><img alt="LeRobot 0.6" src="https://img.shields.io/badge/LeRobot-0.6-2C5E8A"></a>
  <img alt="Ubuntu 22.04" src="https://img.shields.io/badge/Ubuntu-22.04-E95420?logo=ubuntu&amp;logoColor=white">
  <a href="https://arxiv.org/abs/2607.08283"><img alt="arXiv 2607.08283" src="https://img.shields.io/badge/arXiv-2607.08283-B31B1B?logo=arxiv&amp;logoColor=white"></a>
</p>

<p align="center">
  <img src="assets/images/a1-teleoperation-setup.png" width="88%" alt="Galaxea A1 follower and modified SO-101 leader">
</p>

The Galaxea A1 stack runs on an Ubuntu 22.04 host. The C++17 `a1-runtime` controls `/dev/a1` at 500 Hz over the reverse-engineered MIT serial protocol. A separate host service owns both RealSense cameras and feeds the host Viser Workspace, collection, and policy inference. `FastLmIkSolver` solves Cartesian endpoints in process.

- **A1 OptControl** controls the arm through a fail-closed relay. Apps use `A1Client` on `a1-control.sock` and read observations through `a1-telemetry.sock`.
- **Teleoperation and LeRobot recording** pair the A1 with a modified SO-101 leader. `just collect` records raw episodes and exports canonical LeRobotDataset v3.0.
- **Unified Skills & MCP** expose guarded A1 manipulation through the shared `embodied-ops` HTTP and MCP stdio contracts with `just skill-server` and `just skill-mcp`.
- **Policy and grasp deployment**: Run LingBot, OpenPI pi0.5, and continuous GraspGenX pick-and-place through unified streaming and timed-chunk interfaces.
- **Live observability**: Monitor cameras, 3D joint feedback, skills, diagnostics, and logs in the unified Web Workspace (`:8767`).

---

## A1 OptControl

**A1 OptControl** uses calibrated dynamics and online disturbance rejection. The table and figures show historical hardware measurements against the official controller.

- **Faster and tighter tracking**: A 500 Hz control loop reduces overshoot and corner lag.
- **Online payload compensation**: Full inverse dynamics, calibrated friction, and a bounded disturbance observer cancel gravity droop and unmodeled load sag during lifts.
- **Continuous motion and far-reach IK**: G2 corner blending, time-optimal path timing, and position-priority IK let multi-waypoint tasks flow without pauses or workspace stalls.
- **Smooth tracking without vibration**: High-damping contact gains remove wrist whine, a passive stream tracker suppresses noisy policy micro-deltas, and timed action chunks splice cleanly.
- **Fast GraspGenX planning**: In-process analytical IK and cached arm collision geometry support candidate screening and waypoint planning.

| Benchmark | Official Controller | A1 OptControl |
| --- | --- | --- |
| Fast 4-corner box | 0.18 m/s peak, 19.8 mm error | **0.41 m/s peak, 1.3 mm error** |
| Far reach at 0.58 m | 11.5 mm error | **2.3 mm error** |
| Fine micro-tracking RMS | 2.7 mm | **1.0 mm** |
| 20-cycle large sweep | 81.9 s, 10.5 mm far error | **55.9 s, 1.8 mm far error** |
| Heavy bottle lift sag | -7.0 mm constant | **-5.5 mm adapting to -2.8 mm** |

### Fast Motion, Far Reach, and Vibration Rejection

<p align="center">
  <img src="docs/assets/a1_control/ab_side_by_side.webp" width="84%" alt="Zoomed side-by-side comparison of Official Controller shaking and drifting vs A1 OptControl gliding smoothly">
</p>

<p align="center">
  <img src="docs/assets/a1_control/fig1_vendor_vs_smooth_ab.png" width="100%" alt="Official Controller vs A1 OptControl across fast box, far reach, fine path tracking, and command smoothness">
</p>

### Repeatability and Unmodeled Payload Adaptation

<p align="center">
  <img src="docs/assets/a1_control/water_bottle_payload.webp" width="84%" alt="Zoomed heavy water bottle lift test showing Official Controller constant sag vs A1 OptControl online adaptation">
</p>

<p align="center">
  <img src="docs/assets/a1_control/fig2_repeatability_and_payload.png" width="100%" alt="20-cycle sweep repeatability and heavy water bottle 3x lift payload sag comparison">
</p>

### Continuous GraspGenX Pick, Lift, and Place

<p align="center">
  <img src="docs/assets/a1_control/graspgenx_fluid_pick.webp" width="60%" alt="Continuous zero-stop GraspGenX multi-object pick, lift, and place with A1 OptControl">
</p>

See [A1 OptControl](docs/CONTROL_AND_KINEMATICS.md) for the controller architecture, single-source parameter export, and full benchmark details.

---

## Quick Start

Install `g++`, `libeigen3-dev`, `just`, and `uv` on Ubuntu 22.04. `just setup` provisions Python 3.12 and the main environment. On CPU-only dev machines, use `UV_TORCH_BACKEND=cpu just setup`.

```bash
git submodule update --init --recursive
just setup                         # Or `UV_TORCH_BACKEND=cpu just setup` on headless/CPU hosts
just check
just build-runtime
```

Start the runtime and inspect its status.

```bash
scripts/runtime/a1_runtime.sh start
scripts/runtime/a1_runtime.sh status
```

After the workspace and acceptance checks in the [Runbook](docs/RUNBOOK.md),
use the Python motion client to arm, move, and disarm.

```python
from galaxea_a1_runtime.kinematics import A1MotionClient

with A1MotionClient() as arm:
    arm.goto_xyz(0.45, 0.0, 0.32, profile="normal")
```

The motion and benchmark commands are documented in [A1 OptControl](docs/CONTROL_AND_KINEMATICS.md).

### Unified Skills & MCP

The `embodied-ops` HTTP/MCP skill surface accepts six-joint A1 payloads in dry-run and live modes.

```bash
# Hardware-free dry-run skill server (:8780) using URDF + FastLmIkSolver
just skill-server dryrun

# MCP stdio bridge forwarding to the HTTP server (or `--backend dryrun` in-process)
just skill-mcp --skill-url http://127.0.0.1:8780

# Live hardware (connects to running UDS robot service + read-only :8088 camera preview)
just skill-server real
# Optional overrides: `just skill-server real --port 8780 --camera-preview-url http://127.0.0.1:8088`
```

The shared skill contracts and robot-specific adapters are described in [Unified Runtime Architecture](docs/DEROS_ARCHITECTURE.md).

---

## Unified Web Workspace & Collection

Enable the unified Web Workspace (`embodied-ops[web]`) with `just web-setup` and open `http://<runtime-host>:8767` on the trusted LAN.

```bash
just collect <experiment> "<exact prompt>"
```

Use **Start collection** in the Web Workspace (`:8767`) or `just collect-cli <experiment> "<exact prompt>"` for terminal keys. Collection writes raw episodes from the host camera and telemetry sockets and exports canonical LeRobotDataset v3.0 in the background via `embodied_ops.export_queue`. Run `just cameras start` to start the persistent camera service and read-only preview on `:8088`.

---

## Supported Baseline & Dependencies

| Component | Baseline |
| --- | --- |
| Motion controller | C++17 `a1-runtime` with A1 OptControl and a direct serial driver |
| Host runtime | Ubuntu 22.04, Python 3.12, `uv`, and `embodied-ops[lerobot-dataset,web]>=0.14.4` with separate model environments |
| Robot framework | Vendored LeRobot 0.6 (`third_party/lerobot`) with LeRobotDataset v3.0 canonical recording |
| Hardware interfaces | `/dev/a1`, private control and telemetry sockets, and the host Camera Bridge |

| Package | Source | Responsibility |
| --- | --- | --- |
| [embodied-ops](https://github.com/pengyue-polaron/embodied-ops) (`>=0.14.4`) | PyPI | Shared runtime snapshots, `ThreadedCameraPreviewServer` / `HttpCameraReader`, guarded HTTP/MCP skills, inference leases, unified Web Workspace (`WorkflowProvider`) & operator panel, `IdleExportWorker`, `AtomicLeRobotEpisode`, and LeRobot v3/v2.1 mechanics |
| [lerobot-robot-galaxea-a1](https://github.com/pengyue-polaron/lerobot-robot-galaxea-a1) | Git submodule (`external/`) | Auto-discovered LeRobot `Robot` client talking over `galaxea-a1-runtime-protocol` |
| [lerobot-teleoperator-galaxea-a1-so-leader](https://github.com/pengyue-polaron/lerobot-teleoperator-galaxea-a1-so-leader) | Git submodule (`external/`) | Auto-discovered LeRobot `Teleoperator` for the modified SO-101 leader |
| `A1_SDK` & `lerobot` | Vendored (`third_party/`) | A1 URDF and meshes, and the unpatched LeRobot 0.6.0 baseline |

---

## Hardware

The reference workstation pairs a Galaxea A1 follower with a modified SO-101 leader, an Intel RealSense D405 wrist camera, and an AgentView camera.

<p align="center">
  <img src="assets/images/a1-d405-wrist-camera.png" width="520" alt="Intel RealSense D405 wrist camera mounted on the Galaxea A1">
</p>

- [D405 wrist-camera holder](assets/cad/d405_wrist_camera_holder/README.md)
- [Modified SO-101 leader parts](assets/cad/so100_leader/README.md)

---

## Repository Map & Documentation

| Path | Purpose |
| --- | --- |
| `scripts/runtime/cpp/` | C++17 A1 driver, relay, dynamics, trajectories, and Cartesian planner |
| `galaxea_a1_runtime/kinematics/` | Shared control parameters, URDF dynamics, motion utilities, and `A1MotionClient` |
| `galaxea_a1_runtime/hardware/` | Hardware drivers and sub-millisecond `FastLmIkSolver` |
| `galaxea_a1_runtime/apps/` | Teleop, GraspGenX, LingBot, pi0.5, camera, reset, and operator panel apps |
| `scripts/` | Thin runtime, build, benchmark, and application entrypoints |
| `configs/` | Tracked system, camera, grasp, pose, and deployment contracts |
| `external/`, `third_party/` | Pinned SDK and LeRobot submodules and vendor snapshots |

| Document | Covers |
| --- | --- |
| [Unified Runtime Architecture](docs/DEROS_ARCHITECTURE.md) | Host services, shared Skills/MCP contracts, and OpenArm parity |
| [A1 OptControl](docs/CONTROL_AND_KINEMATICS.md) | Controller architecture, dynamics, VLA streaming, and hardware A/B benchmarks |
| [Runbook](docs/RUNBOOK.md) | Setup, operation, expected results, and recovery |
| [Safety](docs/SAFETY.md) | Control paths, fail-closed relay invariants, and debug constraints |
| [Architecture](docs/ARCHITECTURE.md) | Layers, ownership, data contracts, and artifact layout |
| [GraspGenX](docs/GRASPGENX.md) | Multi-object grasp perception, fast IK planning, and execution |
| [Model registry](models/README.md) | Model artifacts and inference backends |

---

## Research

The real-robot experiments in [TFP: Temporally Conditioned Memory-Fusion Policies for Visuomotor Learning](https://arxiv.org/abs/2607.08283) used this Galaxea A1 platform.

Yushen Liang, Yue Peng, Baosheng Jin, et al. · SemRob 2026 @ RSS 2026
