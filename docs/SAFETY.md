# Safety

This document is authoritative for live control paths, relay gates, A1 status
handling, and direct hardware debug. The arm may be powered and reachable while
the repository is open; treat every ROS publisher as live hardware.

A user's explicit request to run or restart authorizes the standard startup
and documented reset sequence. Run preflight and proceed without a second
power/workspace confirmation. Runtime checks and workflow input gates still
apply; report and diagnose actual startup or hardware failures.

## Managed control paths

The ROS 2 camera container owns only configured camera devices, never the A1
serial bus. ROS 2 camera migration does not change the ROS 1 driver/tracker/relay
control path below. Live consumers reject stale or invalid synchronized pairs;
source clock steps stop the synchronizer. Offline MCAP playback must run in an
isolated network/domain and must not publish into the live camera graph.

Normal EEF-policy applications solve their reviewed Cartesian target into a
named joint target through the tracked URDF IK adapter, then
publish only:

```text
/arm_joint_target_position
  -> isolated jointTracker
  -> /arm_joint_command_a1_staged
  -> safe_arm_command_relay.py
  -> /arm_joint_command_host
```

Before enabling motion, the bridge publishes the current named joints as a hold;
the relay alone validates the resulting fresh staged command against feedback.
IK rejects
non-convergence, joint-limit violations, non-finite results, and solutions whose
maximum joint delta exceeds the System-owned limit.
TRAC-IK Distance is the sole endpoint solver. It searches within the intersection
of absolute joint limits and `current_joint +/- eef_ik.max_solution_delta_rad`,
anchored to fresh feedback. Native Cartesian norm checks and independent Runtime
FK acceptance remain mandatory. Native axis-envelope candidates that all fail
norm acceptance permit narrower search envelopes on subsequent same-target
attempts (90%, then 80%); the first search always covers the full envelope.
This changes numerical search only, not Cartesian norm or joint acceptance.
Worker failure or timeout stops the app.
After every solve, the bridge requires fresh valid feedback and rechecks endpoint
displacement before staging it. Search bounds and seed-distance preference do not
provide trajectory velocity/acceleration or swept-path collision guarantees.

Teleop publishes joint targets only:

```text
/arm_joint_target_position
  -> isolated jointTracker
  -> /arm_joint_command_a1_staged
  -> safe_arm_command_relay.py
  -> /arm_joint_command_host
```

Normal gripper applications publish only:

```text
/a1_gripper_target
  -> safe_arm_command_relay.py
  -> /gripper_position_control_host
```

App and policy code must never publish host commands directly. The relay is the
only normal owner of both host command topics.

The tracked Teleop bridge composes the out-of-tree LeRobot Teleoperator and
Robot with the Runtime-owned pair processor. The plugins never import ROS or
publish host commands. The Robot uses the lightweight A1 protocol client to
reach the Runtime-owned service; the server, leases, watchdog, and socket
security stay here. An observation session attaches only read-only feedback and relay-status
subscribers and does not require the relay to be `LOCKED`. Acquiring the exclusive
command lease separately requires fresh feedback and a fresh `LOCKED` relay, refuses a
competing `ACTIVE`/`ARMING` owner, and only then creates staged-control resources. The
first command stages the current named-joint hold before enabling motion.
That first paired command copies the current observed gripper as well as every
current joint; leader-relative mapping, configured bias, and leader gripper
normalization begin only on the following frame.

Every command carries a session id, contiguous sequence, and monotonic timestamp. A
command-inactivity deadline is independent of session heartbeats, so a live but idle
client cannot retain control indefinitely. Closing, expiring, or failing the command
lease disables motion and releases its publishers while read-only observers may remain
attached. A cleanup failure terminates the service before another command owner can be
accepted. The local socket is current-user-only and a pre-existing path blocks startup.
The relay's stricter input-freshness checks remain independent of both RPC deadlines.

The ROS 1-to-ROS 2 observation bridge creates only ROS 1 subscribers and ROS 2
publishers. Its compiled entrypoint uses upstream `create_bridge_from_1_to_2`
with an exact generated standard-message topic list. It has no reverse bridge,
service bridge, motor-device mount, motion-enable or raw host-command topic.
Measured state and validated command mirrors in ROS 2 are display data, never
control input to the ROS 1 relay. Synthetic state/TF/command validation must use
an isolated ROS master and DDS network; never inject it into the live graph.

## Relay gates

- The relay starts `LOCKED`; an app must explicitly enable
  `/a1_arm_motion_enable`.
- Joint feedback, staged tracker commands, and motor status must be fresh before
  arm forwarding. A gripper target is forwarded only while it is fresh; its
  absence does not block arm activation.
- Every named driver vector is reordered against configured joint names and
  must have the expected DOF and finite values. Gains must be non-negative and
  control mode must be allowed by System config.
- The relay validates the staged current-joint hold against fresh joint feedback
  within the configured startup tolerance before becoming `ACTIVE`.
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
  10 mm and 0.05 rad, with a 100 ms search budget. These System values apply
  to all EEF consumers. The
  maximum single-joint IK solution delta from fresh feedback is 1.70 rad.
- Gripper forwarding occurs only while `ACTIVE` and healthy. State/action above
  hardware is continuous `0..1`, mapped exactly once to physical stroke;
  `/gripper_stroke_host` is the only feedback source.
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
  (Diffusion2One: 3; existing LingBot: 1), each using the System search budget.
  Only typed IK rejection is retried. Before retrying, the executor stages a fresh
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
- One process owns each driver, tracker, camera, serial bus, and command
  publisher. The persistent Camera Bridge is the only camera-handle owner.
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
- After partial startup failure, run `just stop` before retrying.
- The configuration-independent shutdown fallback may stop only marked
  repository-owned containers, host process groups, and tmux sessions. Normal
  `just stop` preserves the marked camera monitor and its shared
  roscore, telemetry bridge, native ROS 2 observation, and viewers. Explicit `just cameras stop`
  closes camera acquisition and Foxglove. It leaves the authenticated workspace
  and any active execution runtime under their existing owners.
- The camera preview is read-only LAN HTTP/MJPEG. It has no authentication or
  encryption and must not be port-forwarded or gain control endpoints.
- Foxglove is a read-only trusted-LAN view. Exact topic and asset allowlists
  constrain its access. ROS services, client publication, client-advertised
  topics, and parameter access are denied.
- The Teleop Viser workspace uses password-authenticated HTTP on the trusted
  LAN. HTTP traffic is unencrypted. It subscribes to ROS 2 display topics and communicates with the
  current-user Operator Session. Its episode buttons
  use the exact active collection run, semantic phase, declared action,
  and input revision shown in the browser. Reset, discard, and session stop
  request confirmation. Reset takes the existing tracked staged-reset path.
- The observation processes open no serial device, hold no robot command
  publisher, and take no ownership of camera USB devices. Missing or stale
  telemetry is shown as unavailable. The viewers may stop independently of
  the collection child and relay.
- The workspace gates browser access before forwarding tracked workflow requests
  to the private Operator Session. The supervisor permits one owned workflow
  subprocess at a time and may invoke only validated tracked
  Collect, LingBot, Batch, Camera, Driver feedback, Reset, and hardware-free
  Dataset entrypoints.
  It never imports ROS or publishes commands itself.
- The collection registry accepts authenticated, same-origin, create-only
  Task Name requests. Registration preserves existing prompt records and
  leaves hardware workflow ownership untouched. Host USB status checks only the
  configured character devices. Live feedback requires a fresh measurement
  from the driver or SO Leader bridge.
- The standalone driver workflow opens the A1 driver to report joint feedback.
  It starts no tracker, command relay, or motion workflow. A confirmed browser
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
  existing staged tracker and relay path. Stop sends `SIGINT` to the owning
  process group so normal fail-closed cleanup runs. The panel stays alive after
  an incomplete stop and requires `just stop` before another attempt.
- The A1-only Web/CLI reset validates System and pose before process creation,
  owns ROS master, driver, joint tracker, and relay startup for its lifetime,
  and stops those resources on success, failure, or interruption.
- Collection records original streams with read-only rosbag2 subscriptions; offline
  export runs with network disabled and never replays messages into the live graph.
  Original bags are retained even on discard or failure.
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

## Direct debug

Direct host publishing is reserved for explicit hardware diagnosis. Stop every
managed runtime first:

```bash
just stop
```

The normal acceptance test uses the same IK, jointTracker, and relay route as
the model bridges:

```bash
just eef-test
```

For explicit diagnosis of the vendor eeTracker itself, the headless debug
launch remaps that isolated tracker back to the official host topic:

```bash
roslaunch /workspace/scripts/runtime/ee_tracker_staged.launch \
  staged_command_topic:=/arm_joint_command_host \
  joint_states_topic:=/joint_states_host \
  target_topic:=/a1_ee_target \
  ee_pose_topic:=/end_effector_pose \
  tracker_node:=/eeTracker_demo_node
```

Mount the repository read-write in the debug container because `mobiman` may
write generated CppAD files. Do not start the managed relay or another tracker
at the same time. The tracker is MPC/IK-style and may couple axes or under-track
small Cartesian targets; never assume a published EEF target was reached.

`/end_effector_pose` is feedback in `base_link`; `/a1_ee_target` is a
`geometry_msgs/PoseStamped` command accepted in `world`. The managed launch
currently supplies an identity `world -> base_link` transform.

Explicit direct gripper checks, also only after `just stop`, use the physical
stroke from System config. With the current rig that range is `0..104 mm`:

```bash
rostopic pub /gripper_position_control_host signal_arm/gripper_position_control \
  "{header: {stamp: now}, gripper_stroke: 104.0}"
rostopic pub /gripper_position_control_host signal_arm/gripper_position_control \
  "{header: {stamp: now}, gripper_stroke: 0.0}"
```

Useful read-only ROS inspection inside the runtime environment:

```bash
rostopic echo -n1 /end_effector_pose
rostopic echo -n1 /joint_states_host
rostopic echo -n1 /arm_status_host
rostopic info /a1_ee_target
rostopic info /arm_joint_command_host
```

## Static disclosure

Print current safety settings without opening hardware:

```bash
.venv/bin/python -m galaxea_a1_runtime.cli safety-report
.venv/bin/python -m galaxea_a1_runtime.cli safety-report --json
```

### Grasp demo controls

The Grasp demo reuses the supervised Operator Panel server and its token, exact
run-id stop and single-workflow ownership gates. Its only actions are structured
chat intent and reset. Read-only Codex subprocesses return intent or a bounding
box; they have no robot command tools. Boxes are bound to the current capture
request and image hash. The serialized pick service cancels work when its owning
frontend exits, and all motion retains the staged tracker/relay path above.

The Grasp execution session keeps one staged publisher across movement segments.
Its owner has a configured command-inactivity timeout independent of publishing;
stale feedback, inactive/faulted relay or owner timeout disables motion. Initial
alignment occurs once while LOCKED; final cleanup joins the publisher and waits
for LOCKED. RGB-D capture remains outside ACTIVE execution. This does not permit
host-topic publishing or bypass measured grasp-arrival acceptance.

With Grasp `keep_runtime_alive`, successful workers leave only the driver,
tracker and LOCKED relay running, not a motion publisher. Subsequent workers
verify controller process identity, System file digest and exact container IDs,
and still reject competing command publishers. Cancellation/failure or graceful
controller shutdown removes the owned runtime. An unexpected ownership or
configuration change is rejected rather than adopted.
