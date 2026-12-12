# Safety

This document is authoritative for live control paths, relay gates, A1 status
handling, and hardware diagnostics. Treat any command lease on a powered arm
as live hardware.

A user's explicit request to run or restart authorizes the standard startup
and documented reset sequence. Run preflight and proceed without a second
power/workspace confirmation. Runtime checks and workflow input gates still
apply; report and diagnose actual startup or hardware failures.

## Managed control paths

The host Camera Bridge owns both configured RealSense devices. Live consumers
require fresh synchronized pairs. Source clock steps stop the synchronizer.

The C++17 `a1-runtime` owns `/dev/a1`. The control socket accepts staged joint
targets in System order and optional physical gripper stroke. The runtime
validates them before writing any motor command.

```text
EEF policy -> FastLmIkSolver -> ordered joint target
Teleop or reset -> A1 Robot service -> ordered joint target
Ordered joint target + optional gripper stroke
  -> A1Client / a1-control.sock -> a1-runtime planner and relay -> /dev/a1
a1-runtime -> a1-telemetry.sock -> read-only clients
```

The requesting process stages a hold at the current measured joints before
arming. The runtime ties the command lease to the Unix peer PID and checks
alignment before enabling writes. The same process refreshes the target while
motion is active and disables motion at exit.

`FastLmIkSolver` searches within the intersection of absolute joint limits and
`current_joint +/- eef_ik.max_solution_delta_rad`. It checks the solution against
independent URDF FK and the System Cartesian tolerances. The bridge rechecks
fresh feedback and endpoint displacement before staging the result. The
Cartesian tolerances and displacement bound apply to endpoints. Trajectory
timing and collision clearance have separate checks.

Teleop composes the LeRobot Teleoperator and Robot with the Runtime-owned pair
processor. Read-only observation sessions can coexist with a command session.
The A1 Robot service requires fresh healthy feedback and a `LOCKED` relay before
it stages measured joints and gripper stroke as a hold and waits for `ACTIVE`.
The first paired command retains that measured hold. Leader-relative mapping,
configured bias, and leader gripper normalization begin on the following frame.

Every command carries a session id, contiguous sequence, and monotonic timestamp. A
command-inactivity deadline is independent of session heartbeats, so a live but idle
client cannot retain control indefinitely. Closing, expiring, or failing the command
lease disables motion and releases its command resources while read-only observers may remain
attached. A cleanup failure terminates the service before another command owner can be
accepted. The local socket is current-user-only and a pre-existing path blocks startup.
The relay's stricter input-freshness checks remain independent of both RPC deadlines.

The private telemetry socket serves read-only snapshots for collection,
Workspace, policy observation, and diagnostics. Synthetic validation can use
isolated fixture sockets.

## Relay gates

- The relay starts `LOCKED`. A process must stage a fresh valid hold and request
  `A1Client.arm(True)`. The relay checks the hold against measured joints
  within the System startup tolerance.
- Arm control requires fresh joint feedback, target, and motor status. The
  runtime checks joint and gripper limits and finite values before applying the
  target. An arm-only request can omit gripper stroke.
- The command lease limits motion ownership to one client process at a time.
  Lease expiry, stale relay inputs, and motor faults stop forwarding.
  The relay does not send an explicit power-off command on this path. The
  resulting motor torque depends on the device firmware and watchdog settings.
  A late release from a different PID cannot revoke a live command lease.
  A failed read-only telemetry listener reports an error independently of
  the control listener.

- Absolute joint, workspace, and physical gripper limits come from System
  config. The operator manually adjusted the workspace on 2026-09-10 after
  reviewing `workspace_boundary_20260910`, episode 0 (3092 frames).
  `configs/system/a1.toml` holds the current bounds; the original measurement
  report is `outputs/calibration/workspace_boundary_20260910/xyz_extrema.json`.
  These values apply to every EEF consumer of that System config.
  The fixed policy action transform caps each finite absolute XYZ coordinate
  to `xyz_min..xyz_max` before IK.
  Policy bridges log requested and capped XYZ, and LingBot conditions its next
  inference on the capped action. Observed poses and startup holds are not
  projected. Non-finite targets and invalid quaternions remain errors, and
  normalized gripper bounds are enforced. The gripper endpoint projection uses the implementation-owned
  `2e-6` normalized gripper tolerance that absorbs LingBot's explicit `1e-6`
  quantile de-normalization offset; larger overshoots are rejected. No hidden
  tracking-error, speed, or action-step clamp is applied.
- Chunk-end waits retain the last guarded target and continue relay, fresh
  feedback, and joint-limit checks. Fixed mode waits the deployment-owned
  duration without asserting stillness; measured mode also checks motion ranges.
  Both require a new camera pair after the wait gate before final KV capture.
  Timeout or interruption stops through normal fail-closed cleanup.
- A missing valid camera pair may be retried within the deployment's
  `observations.wait_timeout_s` while retaining the last target and continuing
  feedback, joint-limit, and relay checks. No further policy target or partial
  KV commit is issued during that wait. Expired or skewed images remain invalid;
  camera transport faults, robot feedback faults, and shutdown are not retried.
  A settled capture cannot extend the existing total settling deadline.
- The complete episode-relative model pose is always composed into the absolute
  IK target; its quaternion is never replaced with current feedback.
- LingBot projects only its gripper diffusion latent from the model contract's
  trained envelope (currently `[-1.5, 1.5]`) into the quantile interval
  `[-1, 1]` before de-normalization. Non-finite or farther-out latent values
  are rejected. The Runtime still independently enforces the normalized
  physical gripper range and its narrow endpoint-roundoff tolerance.
- Verbose action logging reports IK residuals and maximum joint deltas when
  enabled by the deployment; the operator-approved Cartesian tolerances are
  10 mm and 0.05 rad, for the configured System. The maximum single-joint IK solution delta from fresh feedback is 1.70 rad.
- Gripper forwarding occurs only while `ACTIVE` and healthy. State/action above
  hardware is continuous `0..1`, mapped exactly once to physical stroke. The measured stroke comes from
  runtime telemetry.
- LingBot-family deployments may explicitly enable `execution.gripper_binary`.
  Validated policy gripper values above the configured normalized threshold
  become fully open (1); equal or lower values become fully closed (0).
  Invalid model actions still fail before thresholding. Both endpoints use
  System stroke limits and the existing guarded publication path. Startup holds,
  reset poses, and arm-only IK recovery subgoals are not thresholded.
- Normal completion, errors, and `Ctrl+C` must disable motion and stop the
  owning runtime.
- LingBot treats only typed IK non-convergence, solution-delta rejection, and
  finite target workspace rejection as a clean `safety_stopped` attempt when
  they propagate out of the rollout. The foreground bridge's explicit
  `execution.ik_replan_max_attempts` permits bounded replanning for typed IK
  rejections only (Diffusion2One: 3, existing LingBot deployments: 0). Recovery
  replaces the previous target with fresh current joints, requires a healthy
  ACTIVE relay and staged alignment, discards the remaining chunk and its
  partial KV state, then resets the model and reanchors the episode to fresh
  feedback. It never clears or reactivates a relay fault. Full chunk execution
  and cache synchronization reset the consecutive replan counter; retries count
  against the total model-call cap. Exhaustion or any recovery failure stops
  the run. It
  never publishes the rejected target; unexpected runtime and hardware
  exceptions remain failures. Workspace validation remains mandatory. After a
  batch safety stop, the operator explicitly counts the evaluation or discards
  it for a reset/retry; resume honors that durable decision.
- `execution.ik_solve_max_attempts` bounds numerical attempts per policy target
  (Diffusion2One: 3; existing LingBot: 1), with retries limited to typed IK rejections. Before retrying, the executor stages a fresh
  current-joint hold; each solve and publication still validates live feedback
  and relay health. Successful retries preserve the original action/cache.
- The foreground LingBot bridge supports the deployment-owned
  `execution.ik_subgoal` recovery (enabled for Diffusion2One). Following a typed
  IK rejection, it first holds fresh current joints, then tries progressively
  shorter interpolated position/orientation targets. Each subgoal retains
  System IK precision and absolute limits, additionally restricts the joint
  displacement, and checks both target and solved FK endpoint against the
  workspace. The complete original orientation determines interpolation;
  current orientation is not substituted for it. No gripper change accompanies
  a subgoal. Both the solved FK endpoint before publication and new joint
  feedback must exceed at least one deployment-owned progress threshold
  (`min_translation_progress_m` or `min_rotation_progress_rad`) and reduce the
  original goal error normalized by those thresholds. Measured arrival uses explicit deployment-owned
  `arrival_position_tolerance_m` and `arrival_orientation_tolerance_rad`
  (Diffusion2One: 20 mm / 0.05 rad). System numerical IK precision
  is 10 mm / 0.05 rad. Arrival precision does not change the progress
  thresholds or permit a numerical hold to count as a move. The bridge continues
  toward the same original pose for at most deployment-owned `max_steps`
  feedback-confirmed steps (currently 12). Only arrival at that original pose
  completes recovery. It then resets the model and reanchors to fresh feedback;
  it never commits the rejected chunk's requested-action cache. Feedback timeout
  or infrastructure faults stop execution. No-progress search or exhausted step
  budget uses the existing bounded rejection retries. Every recovery reset,
  successful or otherwise, consumes the consecutive replan allowance and model
  call budget; only a completed chunk with synchronized cache replenishes it.
  This adds no collision or velocity guarantee, and never clears relay faults.
- A scripted LingBot plan remains operator-gated: every attempt requires Enter,
  then moves A1 through the same tracked staged reset before inference. Reset or
  infrastructure failure aborts the plan; an IK safety stop returns to the next
  Enter gate, and repetitions never auto-bypass a fault.

## Observed A1 status semantics

Status `64` alone is the observed idle ECU-to-ACU timeout and is accepted as
non-blocking. Any additional fault bits remain blocking; for example, `68` is
not equivalent to idle `64`.

The only tracked compatibility exception is gripper bit 3, Position Jump
(`8`). The relay may ignore it only through
`relay.gripper_ignored_error_mask`. Idle bit 6 remains acceptable; every other
additional gripper bit latches `FAULT`.

## Resource ownership

- Parse and validate all tracked configuration before opening hardware or
  creating processes.
- One process owns each driver, camera, and serial bus. The persistent Camera
  Bridge owns both camera handles.
- Teleop unwraps periodic leader degree feedback before relative mapping. The
  tracked bridge action-step threshold rejects a remaining discontinuity before
  the Robot submits that frame to the Runtime; normal absolute joint limits and
  relay checks remain independent.
  Camera-consuming apps attach to its local raw-frame channel and never reopen
  the physical devices.
- The bridge preserves source sequence numbers and monotonic timestamps on
  uncompressed BGR/depth pairs. Inference, paired-camera run recording, and formal
  collection retain their freshness and paired-skew validation. The Web encoder
  is a separate latest-frame consumer; Web JPEGs are never policy or collection
  inputs.
- Automatic workflow cleanup checks the launch identity of managed driver
  and robot-service processes. It leaves a reused driver in place. If shutdown
  times out, the PID file remains available for inspection.
- After partial startup failure, check which workflow owns the driver before
  issuing an explicit `just stop`. That command also stops shared services.
- The configuration-independent shutdown fallback may stop only marked
  repository-owned host process groups and tmux sessions. `just stop` stops the
  motion runtime and preserves the camera service and Workspace.
  `just cameras stop` closes camera acquisition and preview. `just viser stop`
  closes Workspace.
- The camera preview is read-only LAN HTTP/MJPEG. It has no authentication or
  encryption and must not be port-forwarded or gain control endpoints.
- The Web Workspace uses `NoAuth()` on the trusted LAN over unencrypted HTTP. It reads
  the camera preview and telemetry snapshots and communicates with the
  current-user Operator Session. Its episode buttons
  use the exact active collection run, semantic phase, declared action,
  and input revision shown in the browser. Reset, discard, and session stop
  request confirmation. Reset takes the existing tracked staged-reset path.
- Workspace uses read-only observation channels and shows missing or stale
  telemetry as unavailable. Viewers can stop independently of collection.
- The workspace validates browser workflow requests before forwarding them to
  the private Operator Session. The supervisor permits one owned workflow
  subprocess at a time and may invoke only validated tracked
  Collect, LingBot, Batch, Camera, Driver feedback, Reset, and hardware-free
  Dataset entrypoints.
- The collection registry accepts same-origin, create-only
  Task Name requests. Registration preserves existing prompt records and
  leaves hardware workflow ownership untouched. Host USB status checks only the
  configured character devices. Live feedback requires a fresh measurement
  from the driver or SO Leader bridge.
- The standalone driver workflow opens the A1 driver to report joint feedback.
  It starts `a1-runtime` in read-only mode. A confirmed browser
  collection start validates the form and stops the exact displayed standalone
  driver run before collection takes ownership. A failed stop blocks the
  launch. Driver startup rejects a second managed driver.
- Interactive Web input is fail-closed. A child must announce the exact accepted
  input actions at each prompt; one accepted action clears that permission until
  the child announces another prompt. Repeated clicks cannot queue decisions for
  a later reset or inference step.
- Guided web collection finalizes the raw recording and queues the dataset
  export before announcing the post-stop reset choices. Resetting from that
  screen requires an explicit, revision-gated choice. The terminal collection
  keeps its configured Save/Discard reset policy and explicit overrides.
- Every Web, local-session, or Viser input carries the current workflow run
  id and input-gate revision. Stale snapshots, cross-run commands, double clicks,
  undeclared actions, and actions sent in the wrong collection phase fail closed.
- Child progress announcements are display-only latest-state events. They cannot
  grant input, launch a workflow, publish commands, or alter safety decisions.
- Operator-panel child events are schema-versioned and invalid or undeclared
  input actions are rejected visibly. Form submissions reject unknown or
  unavailable values before the adapter is called. An ownership supervisor
  terminates the owned workflow process group if the panel process disappears.
- Web workflow buttons have the same authority as running their displayed CLI
  command. Reset, Collect, Evaluation, and Batch move hardware through the
  staged runtime relay path. Stop sends `SIGINT` to the owning
  process group so normal fail-closed cleanup runs. The panel stays alive after
  an incomplete stop and requires `just stop` before another attempt.
- The A1-only Web/CLI reset validates System and pose before process creation.
  It owns the runtime and Robot service and stops them on success, failure, or
  interruption.
- Collection reads camera and telemetry sockets into raw parts. Offline
  export reads those files in host Python. The tracked raw retention policy
  governs disposal of raw recordings.
- Guided web collection uses the tracked dual-arm reset before starting the
  SO Leader control bridge and opening the first recording. Leading-stillness
  trimming changes only which
  already-validated frames enter the dataset; it never changes or publishes an
  action.
- SO Leader reset caps the volatile Feetech torque registers before enabling
  any motor. It checks the register readback and retains lower existing limits.
  The previous limits are restored after torque-off is verified. Reset checks
  encoder feedback before each position goal and after enabling each motor.
  It uses separate configured tolerances for the final joint position and for
  departures from the planned joint path. Joints listed in the reset pose's
  `leader.passive_joint_keys` rely on a mechanical rest. Reset never enables
  their torque or uses their angle for reset motion or completion. It verifies
  their torque-off state along with the other motors.
  On a fault it attempts to disable torque on every motor, then checks each
  torque flag and releases the serial port. A failed readback reports the
  affected motor and blocks successful reset completion.
  Leader-only web resets save an encoder and goal trace under
  `outputs/leader-reset/`, independent of later workflow logs.

## Hardware diagnostics

Use `just hardware` to check configured devices, `just camera-check` to inspect
the camera bridge, and `scripts/runtime/a1_runtime.sh status` to inspect the
runtime and Robot service. Workspace displays fresh state, relay, and motor
telemetry. Run `just stop` before any diagnosis that requires exclusive serial
access.

The EEF acceptance test **moves hardware**. With the work area clear, run
`just eef-test` to exercise the same endpoint solver and runtime relay used by
the policy bridges.

## Static disclosure

Print current safety settings without opening hardware:

```bash
.venv/bin/python -m galaxea_a1_runtime.cli safety-report
.venv/bin/python -m galaxea_a1_runtime.cli safety-report --json
```

### Grasp controls

For the skill server, use the local System endpoint and host camera bridge.
Keep the CLI pick controller stopped to avoid competing for the runtime.
Grasp observations require a LOCKED relay and stationary telemetry.
Planning never resets or arms the robot. Only `execute_grasp` may consume
the current plan, after a fresh scene and starting-joint check. STOP cancels
the active skill and requires a new capture. A completed path alone cannot
verify that the object was lifted.

The Grasp execution session keeps one command lease across movement segments.
Its owner has a configured command-inactivity timeout independent of publishing;
stale feedback, inactive/faulted relay or owner timeout disables motion. Initial
alignment occurs once while LOCKED; final cleanup disarms and waits for LOCKED. RGB-D capture occurs outside
ACTIVE execution. Grasp progression requires measured arrival.

With CLI pick `keep_runtime_alive`, successful workers leave the runtime running
with the relay locked. Subsequent workers validate managed process identity
and System configuration before acquiring a new command lease. Cancellation,
failure, or graceful controller shutdown removes the owned runtime.
