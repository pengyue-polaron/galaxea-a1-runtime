<h1 align="center">Galaxea A1 Runtime</h1>

<p align="center">
  Native 500 Hz zero-ROS real-time control, teleoperation, LeRobot data collection, and policy deployment for the Galaxea A1 arm.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.08283"><img alt="arXiv 2607.08283" src="https://img.shields.io/badge/arXiv-2607.08283-B31B1B?style=flat-square&logo=arxiv&logoColor=white"></a>
  <a href="https://github.com/pengyue-polaron/embodied-ops"><img alt="embodied-ops >=0.15" src="https://img.shields.io/badge/embodied--ops-%3E%3D0.15-2E5F8A?style=flat-square&logo=pypi&logoColor=white"></a>
  <a href="pyproject.toml"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-334155?style=flat-square&logo=python&logoColor=white"></a>
  <a href="https://huggingface.co/docs/lerobot/index"><img alt="LeRobot v3.0 | v2.1" src="https://img.shields.io/badge/LeRobot-v3.0_%7C_v2.1-D97706?style=flat-square&logo=huggingface&logoColor=white"></a>
</p>

<p align="center">
  <img src="assets/images/a1-teleoperation-setup.png" width="88%" alt="Galaxea A1 follower arm paired with modified SO-101 leader arm">
</p>

## Overview

`galaxea-a1-runtime` is the native host runtime for the six-degree-of-freedom Galaxea A1 arm, built on [`embodied-ops`](https://github.com/pengyue-polaron/embodied-ops). It removes the vendor ROS and Docker stack completely in favor of a standalone C++17 `a1-runtime` speaking the MIT USB-CDC serial protocol directly, paired with an in-process `FastLmIkSolver` and a clean `src/galaxea_a1_runtime/` Python package. Operational workflows including the Web Workspace, camera previews, background LeRobot export, and guarded HTTP and MCP skills come directly from `embodied-ops`.

## Hardware Setup

The reference workstation pairs a Galaxea A1 follower arm with a modified SO-101 leader arm for teleoperation, an Intel RealSense D405 mounted on the wrist, and a stationary AgentView RealSense camera framing the tabletop workspace. A dedicated host camera service owns both cameras and fans out frames to the Web Workspace, raw episode recorder, and policy servers without device contention.

<p align="center">
  <img src="assets/images/a1-d405-wrist-camera.png" width="54%" alt="Intel RealSense D405 wrist camera mounted on the Galaxea A1">
  <br>
  <em>Printed hardware files: <a href="assets/cad/d405_wrist_camera_holder/README.md">D405 wrist-camera holder</a> · <a href="assets/cad/so100_leader/README.md">Modified SO-101 leader parts</a></em>
</p>

## Core Capabilities

- **Native Real-Time Control**: `A1 OptControl` runs inside `a1-runtime` behind a fail-closed relay. Applications command motion over private Unix sockets via `A1Client` and observe state over `a1-telemetry.sock`.
- **Teleoperation and Background Collection**: Pair the A1 follower with the SO-101 leader for smooth human demonstrations. Raw episodes stream directly to disk and export into canonical LeRobotDataset v3.0 in the background through `embodied_ops.export_queue`.
- **Policy Inference and Continuous GraspGenX**: Deploy LingBot, OpenPI pi0.5, TFP, and continuous fluid GraspGenX pick-and-place pipelines through unified timed-chunk and streaming interfaces.
- **Unified Web Workspace and Guarded Skills**: Monitor cameras, 3D joint telemetry, inference framing overlays, diagnostics, and logs in the shared `embodied-ops` Web Workspace, and expose guarded A1 manipulation to AI agents through `just skill-server` and `just skill-mcp`.

## Optimizations Over the Official Stack

The official Galaxea controller exhibits corner overshoot, wrist vibration, workspace drift at extended reach, and persistent static sag under unmodeled payloads. **A1 OptControl** replaces the vendor loop with a 500 Hz native C++17 controller combining full URDF inverse dynamics, calibrated joint friction, a bounded online disturbance observer, G2 corner blending, and position-priority damped least-squares IK.

| Benchmark | Official Controller | A1 OptControl |
| --- | --- | --- |
| Fast 4-corner box | 0.18 m/s peak, 19.8 mm error | **0.41 m/s peak, 1.3 mm error** |
| Far reach at 0.58 m | 11.4 mm error | **2.3 mm error** |
| Fine micro-tracking RMS | 2.7 mm | **1.0 mm** |
| 20-cycle large sweep | 81.9 s, 10.5 mm far error | **55.9 s, 1.8 mm far error** |
| Heavy bottle lift sag | −7.0 mm constant | **−5.5 mm adapting to −2.8 mm** |

### Trajectory Precision, Command Smoothness, and Payload Adaptation

<p align="center">
  <img src="docs/assets/a1_control/fig1_vendor_vs_smooth_ab.png" width="100%" alt="Official controller vs A1 OptControl measured 50x40 mm fine rectangle path, 500 Hz command acceleration smoothness, and endpoint error across four regimes">
  <br>
  <em>Measured 50×40 mm fine rectangle path in horizontal–vertical workspace offsets, 500 Hz command acceleration smoothness, and endpoint accuracy across four benchmark regimes.</em>
</p>

<p align="center">
  <img src="docs/assets/a1_control/fig2_repeatability_and_payload.png" width="100%" alt="20-cycle sweep landing scatter at far reach and three-lift unmodeled water bottle payload sag adaptation">
  <br>
  <em>20-cycle far-reach landing dispersion around the target bullseye and online disturbance-observer sag recovery across consecutive unmodeled water-bottle lifts.</em>
</p>

### Hardware Demonstrations

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/a1_control/ab_side_by_side.webp" alt="Side-by-side comparison of official controller vs A1 OptControl on fast motion" width="100%">
      <br>
      <sub><strong>Fast Motion A/B</strong> · Official controller ringing and drifting versus A1 OptControl gliding smoothly.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/a1_control/water_bottle_payload.webp" alt="Heavy water bottle lift test showing official controller constant sag vs A1 OptControl online adaptation" width="100%">
      <br>
      <sub><strong>Unmodeled Payload Adaptation</strong> · Constant −7.0 mm vendor sag versus online DOB recovery to −2.8 mm.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/a1_control/graspgenx_fluid_pick.webp" width="58%" alt="Continuous fluid GraspGenX multi-object pick, lift, and place with A1 OptControl">
  <br>
  <em>Continuous fluid GraspGenX multi-object pick, lift, and place executed with A1 OptControl.</em>
</p>

Controller design, tuning summary, and benchmark comparisons are documented in [`docs/CONTROL_AND_KINEMATICS.md`](docs/CONTROL_AND_KINEMATICS.md).

## Research

The real-robot manipulation experiments in **[TFP: Temporally Conditioned Memory-Fusion Policies for Visuomotor Learning](https://arxiv.org/abs/2607.08283)** (Yushen Liang, Yue Peng, Baosheng Jin, et al., SemRob @ RSS 2026) were developed and evaluated on this Galaxea A1 platform.

<details>
<summary><strong>BibTeX Citation</strong></summary>

```bibtex
@inproceedings{liang2026tfp,
  title     = {TFP: Temporally Conditioned Memory-Fusion Policies for Visuomotor Learning},
  author    = {Liang, Yushen and Peng, Yue and Jin, Baosheng and Zhang, Tianluo and Zhang, Xinyu and Zhou, Shuyi and Chen, Zhuoran and Liu, Xinqi and Wan, Shenji},
  booktitle = {SemRob Workshop at Robotics: Science and Systems (RSS)},
  year      = {2026},
  eprint    = {2607.08283},
  archivePrefix = {arXiv}
}
```

</details>

## Quick Start

Install `g++`, `libeigen3-dev`, `just`, and `uv` on Linux. On CPU-only development machines, prefix setup with `UV_TORCH_BACKEND=cpu`.

```bash
git submodule update --init --recursive
just setup
just check
just build-runtime
```

First-time hardware bring-up installs udev rules (`just udev`) so `/dev/a1` is accessible to your user (see [`docs/RUNBOOK.md`](docs/RUNBOOK.md)). Then start the native runtime, persistent cameras, and unified Web Workspace:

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

# Start one Skill Server backend in the foreground (:8780): either dryrun or real
just skill-server dryrun
# or: just skill-server real

# In a second terminal, attach the MCP stdio bridge
just skill-mcp --skill-url http://127.0.0.1:8780
```

```python
from galaxea_a1_runtime.kinematics import A1MotionClient

with A1MotionClient() as arm:
    arm.goto_xyz(0.45, 0.0, 0.32, profile="normal")
```

<details>
<summary><strong>Dependency Matrix &amp; Repository Map</strong></summary>

### Dependencies

| Package | Source | Responsibility |
| --- | --- | --- |
| [`embodied-ops[lerobot-dataset,web]`](https://github.com/pengyue-polaron/embodied-ops) `>=0.15.0,<0.16` | PyPI | Unified Web Workspace, camera preview transport, guarded HTTP and MCP skills, inference leases, background export worker, and LeRobot v3/v2.1 mechanics |
| [`lerobot-robot-galaxea-a1`](https://github.com/pengyue-polaron/lerobot-robot-galaxea-a1) | Git submodule `external/` | Auto-discovered LeRobot `Robot` client talking over `galaxea-a1-runtime-protocol` |
| [`lerobot-teleoperator-galaxea-a1-so-leader`](https://github.com/pengyue-polaron/lerobot-teleoperator-galaxea-a1-so-leader) | Git submodule `external/` | Auto-discovered LeRobot `Teleoperator` for the modified SO-101 leader |
| `A1_SDK` and `lerobot` | Vendored `third_party/` | A1 URDF and meshes, and unpatched LeRobot 0.6 baseline |

### Repository Map

| Path | Purpose |
| --- | --- |
| `scripts/runtime/cpp/` | Native C++17 A1 driver, relay, dynamics, trajectories, and Cartesian planner |
| `src/galaxea_a1_runtime/kinematics/` | Control parameters, URDF dynamics, motion utilities, and `A1MotionClient` |
| `src/galaxea_a1_runtime/hardware/` | Camera bridges, preview servers, and `FastLmIkSolver` |
| `src/galaxea_a1_runtime/apps/` | Teleop, Web Workspace, GraspGenX, LingBot, pi0.5, reset, and operator panel apps |
| `configs/` | Tracked system, camera, grasp, pose, and model deployment contracts |
| [`docs/CONTROL_AND_KINEMATICS.md`](docs/CONTROL_AND_KINEMATICS.md) | A1 OptControl architecture and hardware benchmarks |
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md) | Bring-up, verification, and recovery procedures |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layer boundaries, ownership, and artifact layout |

</details>
