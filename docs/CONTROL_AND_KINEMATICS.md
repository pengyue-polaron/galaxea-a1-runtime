# A1 OptControl

The C++17 `a1-runtime` runs **A1 OptControl** and owns `/dev/a1`. Its 500 Hz loop uses the reverse-engineered MIT serial protocol on the Ubuntu 22.04 host. The runtime stages targets through its fail-closed relay and serves separate control and telemetry sockets.

## Architecture

| Component | Path | Responsibility |
| --- | --- | --- |
| Parameter source | `src/galaxea_a1_runtime/kinematics/control_params.py` | Single source of truth for URDF inertials, MIT gains, friction terms, and motion profiles |
| Kinematics & dynamics | `scripts/runtime/cpp/a1_model.hpp` | Forward kinematics, geometric Jacobian, and recursive Newton-Euler inverse dynamics |
| Trajectory generator | `scripts/runtime/cpp/a1_trajectories.hpp` | 7-segment S-curves, TOPP path timing, and C2 quintic VLA chunk blending |
| Cartesian planner | `scripts/runtime/cpp/a1_planner.hpp` | G2 corner blending, far-reach position-priority IK, capsule self-collision, and table clearance |
| Controller and relay | `scripts/runtime/cpp/a1_runtime.cpp` | 500 Hz MIT control, disturbance observer, stream tracking, and fail-closed lease and safety gates |
| Serial transport | `scripts/runtime/cpp/a1_serial_transport.hpp` | Serial frame decoding, feedback merge, and control writes |
| Python motion client | `src/galaxea_a1_runtime/kinematics/client.py` | Safe context-managed arming, waypoint flight, streaming, and timed joint chunk execution |
| Cartesian endpoint IK | `src/galaxea_a1_runtime/hardware/fast_ik.py` | In-process Levenberg-Marquardt IK with independent URDF FK acceptance checks |

## Control behavior

- **Serial feedback loop**: The runtime merges serial feedback and evaluates the relay before writing arm commands at 500 Hz.
- **Calibrated inverse dynamics and disturbance observer**: Recursive Newton-Euler gravity and inertial feedforward pair with Coulomb friction, viscous damping, rotor inertia, and a bounded disturbance observer that compensates unmodeled payload sag online.
- **Continuous multi-waypoint motion**: Waypoints are corner-blended with G2 quintic fillets and retimed with TOPP so the arm flows through pick, lift, and place sequences without stop-and-go pauses.
- **Far-reach workspace accuracy**: Position-priority damped least squares with multi-seed transit fallback resolves targets out to extended reach without branch flips or steady-state droop.
- **Quiet contact and vibration-free VLA streaming**: High-damping MIT gains with capped inertia scaling prevent wrist resonance during grasps. High-frequency policy streams pass through a critically damped third-order tracker that eliminates velocity-derivative noise spikes, while timed action chunks splice with C2 continuity.
- **GraspGenX planning**: `FastLmIkSolver` and cached link-local arm clouds in `CachedArmSurface` support batched grasp planning.

## Parameter Export and Auto-Rebuild

`just build-runtime` exports the System configuration, URDF, and `control_params.py` values into a generated C++ header, builds `.cache/a1_runtime`, and runs the binary's hardware-free self-test. The service launcher rebuilds the binary when its inputs change.

## Real-Hardware Benchmarks

These historical tests compared the official controller and A1 OptControl on the same physical arm with the same safety gates.

<p align="center">
  <img src="assets/a1_control/fig1_vendor_vs_smooth_ab.png" width="100%" alt="Official Controller vs A1 OptControl across fast box, far reach, fine path tracking, and command smoothness">
</p>

<p align="center">
  <img src="assets/a1_control/fig2_repeatability_and_payload.png" width="100%" alt="20-cycle large-amplitude repeatability and heavy water bottle payload sag comparison">
</p>

| Benchmark | Official Controller | A1 OptControl |
| --- | --- | --- |
| Fast 4-corner box peak speed | 0.18 m/s | 0.41 m/s |
| Fast 4-corner endpoint error | 19.8 mm | 1.3 mm |
| Fast 4-corner orientation drift | 17.3 deg | 0.6 deg |
| Far reach 0.58 m accuracy | 11.5 mm | 2.3 mm |
| Fine square path RMS at 0.52 m | 2.7 mm | 1.0 mm |
| 20-cycle large sweep duration | 81.9 s | 55.9 s |
| 20-cycle far target mean error | 10.5 mm | 1.8 mm |
| Heavy bottle lift payload sag | -7.0 mm constant | -5.5 mm adapting to -2.8 mm |

## Quick Usage

The motion and benchmark commands start and stop their own driver. Run them
with a clear workspace and the relay under their exclusive ownership.

```bash
just stop
scripts/runtime/a1_joint_runtime.sh goto --xyz 0.45 0.0 0.32 --execute
scripts/runtime/a1_joint_runtime.sh bench --profiles fast --execute
```

Use `scripts/runtime/a1_runtime.sh start` to start a runtime for scripted Python
motion. `A1MotionClient` holds the command lease for the context lifetime.

```python
from galaxea_a1_runtime.kinematics import A1MotionClient

with A1MotionClient() as arm:
    arm.goto_xyz(0.45, 0.0, 0.32, profile="normal")
```
