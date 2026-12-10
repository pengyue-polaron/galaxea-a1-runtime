# 500 Hz Control and Kinematics

`scripts/runtime/a1_joint_runtime.sh` defaults to the native C++17 smooth controller instead of the closed-source vendor `mobiman/jointTracker_demo_node`. The CAN driver, ROS 1 control topics, and fail-closed `safe_arm_command_relay.py` remain unchanged. Set `A1_TRACKER_BACKEND=vendor` to switch back to the official tracker at any time.

## Architecture

| Component | Path | Responsibility |
| --- | --- | --- |
| Parameter source | `galaxea_a1_runtime/kinematics/control_params.py` | Single source of truth for URDF inertials, MIT gains, friction terms, and motion profiles |
| Kinematics & dynamics | `scripts/runtime/native/a1_model.hpp` | Forward kinematics, geometric Jacobian, and recursive Newton-Euler inverse dynamics |
| Trajectory generator | `scripts/runtime/native/a1_trajectories.hpp` | 7-segment S-curves, TOPP path timing, and C2 quintic VLA chunk blending |
| Cartesian planner | `scripts/runtime/native/a1_planner.hpp` | G2 corner blending, far-reach position-priority IK, capsule self-collision, and table clearance |
| 500 Hz controller node | `scripts/runtime/native/a1_controller_node.hpp` | Lockstep MIT control, disturbance observer, and passive third-order VLA stream tracker |
| Command relay | `scripts/runtime/safe_arm_command_relay.py` | Event-driven command pass-through behind fail-closed lease and safety gates |
| Python motion client | `galaxea_a1_runtime/kinematics/client.py` | Safe context-managed arming, waypoint flight, streaming, and timed joint chunk execution |
| Fast grasp IK | `galaxea_a1_runtime/hardware/fast_ik.py` | Sub-millisecond in-process Levenberg-Marquardt IK replacing Docker TRAC-IK calls |

## Key Improvements over the Official Controller

- **500 Hz lockstep execution**: The C++17 node steps 1:1 on incoming `/hdas/feedback_arm` frames and forwards through an event-driven relay, removing control-loop beat jitter and rate bottlenecks.
- **Calibrated inverse dynamics and disturbance observer**: Recursive Newton-Euler gravity and inertial feedforward pair with Coulomb friction, viscous damping, rotor inertia, and a bounded disturbance observer that compensates unmodeled payload sag online.
- **Continuous multi-waypoint motion**: Waypoints are corner-blended with G2 quintic fillets and retimed with TOPP so the arm flows through pick, lift, and place sequences without stop-and-go pauses.
- **Far-reach workspace accuracy**: Position-priority damped least squares with multi-seed transit fallback resolves targets out to extended reach without branch flips or steady-state droop.
- **Quiet contact and passive VLA streaming**: High-damping MIT gains with capped inertia scaling prevent wrist resonance during grasps. High-frequency policy streams pass through a critically damped third-order tracker that avoids velocity-derivative noise spikes, while timed action chunks splice with C2 quintic continuity.
- **Fast GraspGenX planning**: `FastLmIkSolver` and cached link-local arm clouds in `CachedArmSurface` cut grasp planning latency from multi-second container round trips to sub-second batch execution.

## Parameter Export and Auto-Rebuild

`scripts/runtime/build_smooth_controller.sh` hashes all native headers, C++ sources, and `control_params.py`. When any source changes, `a1_joint_runtime.sh` automatically regenerates `.cache/smooth_controller/a1_model.txt` and recompiles the binary with `-O3 -march=native`.

## Real-Hardware Benchmarks

All tests ran on the same physical Galaxea A1 arm under identical safety gates, comparing the official vendor tracker against the default 500 Hz C++ controller.

<p align="center">
  <img src="assets/a1_control/fig1_vendor_vs_smooth_ab.png" width="100%" alt="Official vendor controller vs 500 Hz C++ controller across fast box, far reach, and fine micro-tracking">
</p>

<p align="center">
  <img src="assets/a1_control/fig2_repeatability_and_payload.png" width="100%" alt="20-cycle large-amplitude repeatability and heavy water bottle payload sag comparison">
</p>

| Benchmark | Official Vendor | 500 Hz C++ Controller |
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

Start the stack with the default 500 Hz smooth backend, move to a pose, or run the built-in benchmark:

```bash
scripts/runtime/a1_joint_runtime.sh services
scripts/runtime/a1_joint_runtime.sh goto --home
scripts/runtime/a1_joint_runtime.sh bench --profile fast
```

Use `A1MotionClient` from Python for scripted manipulation or VLA chunk execution:

```python
from galaxea_a1_runtime.kinematics import A1MotionClient

with A1MotionClient() as arm:
    arm.goto_xyz(0.45, 0.0, 0.32, profile="normal")
    arm.execute_joint_chunk(timestamps_s, joint_positions)
```
