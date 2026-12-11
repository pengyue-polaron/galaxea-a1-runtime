# Runbook

## Diffusion2One / Distill-WAM

### A1 teacher

The teacher is registered independently as
`diffusion2one/a1_fruit_blocks_teacher_eef`, step 1000, from
`SeanZheng/Distill-WAM` revision `d1fa5b95b41fa96408be5c37cfae2ce900d1c615`
(`galaxea-a1-teacher/`). It was imported from Torch
`/scratch/yp2841/models/Distill-WAM/galaxea-a1-teacher/` through Globus; its
registered manifest pins the published release contents. Import receipts belong
under `outputs/model_imports/`.

`configs/inference/backends/diffusion2one_teacher.toml` owns the teacher's
20 video steps, 50 action steps, video guidance 5, and action guidance 1.
It shares the pinned Diffusion2One checkout/environment and registered LingBot
foundation components. Its independent backend identity prevents selection by
the single-step student deployment. Teacher inference is considerably slower
than the student and is intended for quality comparison.

```bash
just diffusion2one-teacher verify       # hashes, environment, release semantics
just diffusion2one-teacher smoke        # two synthetic inferences and KV replay
just diffusion2one-teacher              # model server only, 127.0.0.1:1117
just diffusion2one-teacher server-logs
just diffusion2one-teacher server-stop  # stops only the shared policy-server owner
```

These commands do not open cameras, ROS, or robot hardware. The default command
starts only the model server. `smoke` leaves that server available afterward;
use `server-stop` when finished. The teacher and student retain the existing
exclusive LingBot-family server owner and cannot run together.

The teacher deployment is
`configs/deployments/diffusion2one/fruit_blocks_teacher_eef.toml`, with
`execution.execute = true` and `execute_frames = 2` (8 actions per replan).
The `run` and `batch` actions execute on the real arm through the staged tracker
and relay. Select a registered task for a single attempt:

```bash
just diffusion2one-teacher run --task banana_to_red_plate  # MOVES HARDWARE
```

Use `server` or `smoke` for offline work. Single-task/count combinations are
run inputs, not permanent deployment files. Keep only deliberate multi-task
or benchmark protocols under `configs/runs/`; one-off plans and resolved run
records belong under `outputs/`. Create any new tracked batch plan with the
configuration CLI.

### A1 student

The registered A1 student is `SeanZheng/Distill-WAM` at immutable revision
`66d5902432d9715af8d6d4104943b5bb30f42d89`, using the `galaxea-a1/` files only.
Its source is the repository's `galaxea-a1` branch pinned at
`91abcc0db4cd5e282bf155a2ffb71de99b85d37f`. Deployment settings live in
`configs/deployments/diffusion2one/fruit_blocks_eef.toml`. The deployment has
`execution.execute = true`: the runtime command moves hardware. An explicit
user request authorizes the standard launch without another workspace
confirmation; use `execution.execute = false` for
camera-input testing without action execution.

```bash
just diffusion2one-env-setup # install/verify Python and CUDA imports; no model download
just diffusion2one-setup   # isolated environment and verified model components
just diffusion2one-verify # environment, artifact hashes, and release semantics
just diffusion2one-smoke  # synthetic images, GPU inference; no robot/cameras/ROS
```

The backend locks the official PyPI PyTorch 2.9.0 distribution and its CUDA
12.8 dependencies in a separate Python 3.12 environment. Environment-only setup
does not require the student checkpoint and does not start ROS or cameras.

Setup reuses content-verified local foundation files where available. Downloads
are staged under `models/artifacts/` and published only after hash validation.
An interrupted staging directory blocks the normal create-only fetch workflow;
inspect the active download and its logs before retrying. Do not delete model
files or start a competing downloader against the same destination.

After hardware-free smoke passes, review the deployment before running:

```bash
just diffusion2one --task red_block_to_red_plate
# Or: --task banana_to_red_plate
just stop
```

The runtime command attaches the cameras and robot runtime even when action
execution is disabled; follow the usual power/workspace checks. It uses the
same guarded EEF execution, CLI interaction, and run recording as LingBot.
Only the two registered training prompts are accepted. Keep the student at one
video step, one action step, and guidance 1; teacher sampling settings are
rejected. The standard launcher manages the local service at port 1116 and
shares LingBot's exclusive server owner. Remote-host lifecycle and MoT attention
diagnostics are not part of this adapter.

Finite absolute policy XYZ targets are capped to the System workspace:
each coordinate is capped to its configured minimum/maximum before IK. This
applies to all EEF policy bridges using that System
config. `EEF workspace cap` logs show the original and capped targets; LingBot's
temporal cache receives the capped action. Non-finite values, invalid joint
feedback, and relay faults still stop the run.

Diffusion2One sets `[execution] ik_solve_max_attempts = 3`: each normal target
gets at most three numerical searches, each with the System search budget.
After a typed rejection it holds fresh current joints before retrying the same
action, retaining the episode origin and cache. A successful retry continues the
chunk. There is no fixed retry delay. Infrastructure and feedback failures are
not retried. Existing LingBot deployments use one search. `ik_solve_retry`
records each additional attempt. Exhausted searches use the recovery below.

Diffusion2One sets `[execution] ik_replan_max_attempts = 3`. A typed IK
non-convergence or solution-delta rejection discards the remaining chunk,
stages fresh current joints as a hold on the already healthy ACTIVE relay,
resets model KV state, and captures a fresh episode origin. The next request
reads new camera observations and follows first-chunk indexing. The rejected
chunk's partial cache is not committed. Three consecutive replans are allowed;
only a fully executed chunk with successful cache synchronization replenishes
the allowance. Each inference still counts toward `max_model_calls`. Exhausted
allowances or hold/reset/feedback failures stop the run. The existing LingBot
deployments explicitly use `0`, preserving immediate IK safety stops.

Diffusion2One also enables `[execution.ik_subgoal]` in its deployment. After an
IK rejection it establishes a fresh hold and tries a short intermediate pose
toward the requested position and shortest-arc orientation. The initial target
step is at most 0.03 m / 0.1 rad; up to five attempts halve that step. Each solve
tightens the joint displacement bound to 0.05 rad and retains the System IK
convergence tolerances and absolute joint limits. Both the intermediate target
and its solved FK endpoint must lie in the configured workspace. The gripper
command is unchanged during this recovery move. The candidate step exceeds the
System numerical tolerance so the initial candidate does not always accept a hold.

Each enabled subgoal table requires `arrival_position_tolerance_m` and
`arrival_orientation_tolerance_rad` for measured arrival. Diffusion2One
deployments use 20 mm / 0.05 rad. Both values must be
positive. System numerical IK uses 10 mm / 0.05 rad and a 100 ms search budget.
Numerical acceptance and measured arrival remain separate checks.

Each enabled subgoal table also requires `min_translation_progress_m` and
`min_rotation_progress_rad`; both must be positive and below the respective
maximum step. Current deployments use 3 mm / 0.02 rad to distinguish actual
progress from a hold, independently of arrival tolerances. The solved
FK endpoint must make progress toward the original pose before publication.

After each intermediate target, the bridge waits up to 2 s for new joint
feedback confirming arrival and measurable progress. It continues toward the
same original target without resetting the model between steps. Enabled tables
require a positive `max_steps` (currently 12), separate from `max_attempts`
(currently five candidate sizes per step). Only measured arrival at the original
pose within the deployment tolerances completes recovery. A numerical hold
cannot complete a step, even when the arrival tolerance exceeds its size.

Recovery then discards the remaining chunk and partial KV state and re-infers
with fresh observations and origin. Every such reset consumes the consecutive
replan allowance, including successful recovery; only a fully executed chunk
with synchronized cache replenishes it. Each inference consumes
`max_model_calls`; no subgoal is attempted on the last call. A failed search or
exhausted step budget uses the same bounded hold/replan path. Stale feedback,
relay faults, or feedback timeout stop the run. `subgoal_recovery_progress`
records the original goal and remaining errors after every step;
`subgoal_feedback_timeout` records arrival errors, motion, remaining errors,
and thresholds. Existing LingBot deployments disable this feature. These
endpoint and joint checks do not implement swept-path collision checking.


This document is the operator procedure for setup, hardware acceptance, Teleop
collection, dataset conversion, recovery, and policy deployment. Commands that
can move the arm are labeled **MOVES HARDWARE**.

## Workspace measurement and review

This procedure measures an application workspace; it does not reset encoder
zeros or change mechanical joint limits. The current box bounds the origin of
`arm_seg6` in `base_link`, in meters. It does not directly bound the fingertips,
table clearance, other arm links, or the swept path. The historical Z limits
0.06 and 0.50 m were inherited defaults; no measurement record establishing
their clearance was found in the audited configuration history. X minimum
0.04 and Y maximum 0.17 came from outward-rounded demonstrated data in commit
`95e04898`. X maximum 1.0 and Y minimum -1.0 were changed after the operator
reported remeasurement on 2026-09-09; that report is not independent verification.
Those earlier bounds were replaced on 2026-09-10 using the per-axis extrema
of all 3092 saved frames in `workspace_boundary_20260910`, episode 0, then
manually adjusted by the operator. The operator confirmed checking combinations
of the extrema. `outputs/calibration/workspace_boundary_20260910/xyz_extrema.json`
retains the original measurements and source frames. Edit `[eef] xyz_min` and
`xyz_max` in `configs/system/a1.toml` for subsequent manual adjustments; the
runtime reads that file rather than the measurement report.

1. End autonomous inference before measuring. An explicit measurement/Teleop
   request authorizes the existing guarded path. Do not push a powered
   arm by hand or deliberately seek mechanical stops. Preserve existing joint
   limits while measuring; an actual encoder-zero error needs a separate,
   hardware-version-specific calibration procedure.
2. Identify the physical `base_link` origin and axes from the installed URDF
   and mounting geometry. Independently measure several accessible reference
   points and compare them with fresh joint-feedback forward kinematics. Record
   the joint vector, `arm_seg6` position/quaternion, tool geometry, mounting, URDF
   revision, and measurement error. Resolve systematic offsets before choosing
   new bounds; recording FK alone does not verify its calibration.
3. Measure at least three non-collinear table points in the same base frame,
   plus table edges and relevant obstacles. Use additional points to check the
   fitted plane and measurement uncertainty. Measure the offset and occupied
   volume of the open/closed gripper and carried object relative to `arm_seg6`.
   A tilted table needs a plane constraint or a conservative box for the whole
   task region; a constant Z threshold is not a general table-plane check.
4. Using guarded Teleop, record the intended pick, place, approach, and retract
   poses, including their orientations. Select a conservative task region
   inside the measured free region, with inward margins accounting for tool
   extent, measurement error, tracking error, and stopping distance. Do not use
   the independent extrema of reachable samples as proof that every point in
   their bounding box is reachable or collision-free. For a horizontal table,
   the required link-origin Z floor depends on table height and the lowest
   rotated tool/object point; a fixed floor must cover every permitted pose.
5. Save the measurements and assumptions under `outputs/calibration/<session>/`.
   Review the six resulting bounds in `configs/system/a1.toml`; keep the source
   record with the review. Run the static configuration doctor and
   `safety-report` below before starting any live validation. Static validation
   verifies configuration consistency, not physical clearance.
6. Check representative boundary poses and transitions offline for IK and
   joint limits. This runtime has no collision planner, so inspect link/tool
   clearances separately. Only after review, validate small motions from well
   inside the region through the guarded path and compare actual feedback with
   targets. Do not start a full autonomous rollout as the calibration test.

```bash
.venv/bin/python -m galaxea_a1_runtime.cli doctor
.venv/bin/python -m galaxea_a1_runtime.cli safety-report
```

TRAC-IK searches within absolute joint limits intersected with the System-owned
joint displacement bound around fresh feedback. Runtime independently checks
joint limits, FK position/orientation error, and displacement before staging the
endpoint. This displacement bound does not implement a time-based velocity or
acceleration limiter.

## 1. Static preflight

On a new checkout:

```bash
git submodule update --init --recursive
just setup
just check
```

`just check` runs the static doctor, shell syntax/style checks, and the generated
Foxglove layout verification. Individual app preflights stay with their app command
instead of being repeated here. `just models` is an optional deployment
preflight; missing checkpoints do not block Teleop collection.

Install the tracked serial and RealSense rules once per machine with `just
udev`, then start a new login shell and verify that `/dev/a1` exists and the
current user belongs to `dialout`.

## 2. Hardware and cameras

Power the arm, clear its workspace, and connect the configured leader and
cameras. These checks enumerate or read devices but do not command motion:

```bash
just hardware
just camera-check
```

`just camera-check` writes snapshots and FPS results to the output path printed from
System config. Resolve missing devices, stale frames, wrong image shapes, or USB
bandwidth failures before continuing.

Start or verify the persistent scoped LAN monitor once. This command also
ensures the shared roscore, telemetry adapter, and Foxglove Bridge:

```bash
just cameras
```

The live app entrypoints also ensure this monitor automatically, so the command
is only needed when monitoring without starting an app.

Open the printed URL and leave the page open. It contains only the AgentView and
wrist streams. The marked background Camera Bridge, not a tmux session, remains
the sole camera owner while LingBot, pi0.5, or Teleop collection runs. Those apps
consume the bridge's local uncompressed BGR/depth pairs with the original source
sequence numbers and monotonic timestamps. Web JPEG encoding is a low-rate,
latest-frame-only side branch and is display-only, so a slow browser drops Web
frames instead of queuing or changing inference and collection data.

`just camera-check` is the one explicit exception: the direct hardware diagnostic
temporarily stops the bridge so it can exercise camera construction and USB/FPS
checks, then restarts it. Normal inference and collection do not perform this
handoff.

To close Camera Bridge, the camera preview, and the read-only Foxglove endpoint:

```bash
just cameras stop
```

Use `just cameras status` or `just cameras logs` for the combined monitoring
stack. Normal `just stop` stops motion/inference resources but deliberately
leaves this stack running.

The preview is unauthenticated, unencrypted, and LAN-only. Do not port-forward
it.

### Persistent observation and Teleop Viser

The Viser workspace listens on `0.0.0.0:8767`. Open
`http://<runtime-host>:8767` from the trusted LAN and sign in.
**Collection** keeps the front and wrist streams beside the collection controls.
Camera status appears beside each preview and uses fresh driver timestamps.
The short SO-Leader and A1 follower row uses successful Teleop reads and
measured A1 joint feedback. **Diagnostics** shows paired-preview and relay health.
**3D & TF** shows the A1 model and transforms. **Signals & logs** shows joint and gripper plots, raw
diagnostics and workflow status, and ROS 2 logs. GraspGenX Viser viewers have
their own launchers and ports.

To inspect cameras without starting the A1 driver, tracker, relay, or any
command publisher, start the combined persistent observation stack:

```bash
just cameras start
```

The cameras and observation adapters run in ROS 2 Jazzy. Build the Jazzy
image with Viser and the isolated Jazzy/ROS 1 observation bridge before using
a new checkout or upgrading the observation image:

```bash
just ros2-setup
just cameras start
just ros2 status
just ros2 record 10
just ros2 info outputs/ros2/<capture-directory>
```

`record` runs a bounded raw-camera MCAP capture (the duration includes recorder
startup/discovery) without opening devices again or recording command topics.
It stores original image headers, camera calibration, driver metadata and sync
status under `outputs/ros2/`. Use the standard rosbag2 tools for offline replay
in an isolated domain/network; never replay recorded camera topics into the live
observation domain. Formal collection uses its own bag-first workflow below;
this camera-only diagnostic command does not produce a complete collection bag.

`ros2.domain_id` owns the ROS 2 domain. Normal launch uses local-host
discovery, with no ambient domain override. The tracked pair tolerance is 20 ms;
source freshness remains 500 ms. Clock steps fail closed and require a camera
restart. After changing camera configuration, stop/start `just cameras` so both
the ROS 2 owner and its consumers reload the same contract.
`just stop` preserves the persistent camera/observation stack; `just cameras stop`
also stops its ROS 2 container. `just camera-check` remains an exclusive direct
SDK diagnostic: it stops the regular owner first and restores it afterwards.

The A1 driver, trackers, safety relay and robot service remain ROS 1. The
observation bridge forwards standard telemetry to ROS 2 in one direction.
See [ROS 2 migration](ROS2.md) for the data path.

Use `just viser start` to start the viewing and telemetry processes without
starting the driver, tracker, relay, or camera owner. `just viser status`,
`just viser logs`, `just viser restart`, and `just viser stop` manage the
viewer. Use the runtime host's LAN address from another device.

For other workflows, Foxglove remains available for read-only monitoring.
Connect to `ws://<runtime-host>:8766` and select **Galaxea A1 Operations** or
import [the tracked layout](../foxglove/layouts/a1_observability.json).
Pushes to `main` publish the generated layout to the organization.

To open the session and select its prompt:

```bash
just collect <experiment> "<exact prompt>"
```

The command only starts the backend: tracked services, cameras, and the single
Operator Session, then follows the child log. Operate the episode gates in the Viser
**Collection** tab. Keep the command running; `Ctrl+C` stops the
session through the same supervised boundary. To accept the episode keys in the
terminal instead, use CLI mode:

```bash
just collect-cli <experiment> "<exact prompt>"
```

CLI mode prints the currently available terminal keys at each gate. In an
interactive terminal, Enter starts an episode at Ready and stops/saves it at
Recording; `n` + Enter saves without reset, `o`/`f` + Enter toggle Reset after
save, `d` + Enter discards, `r` + Enter resets, and `q` + Enter ends the
session. Save before quitting if the episode should be kept. Redirected/non-TTY
stdin is display-only and cannot start recording.

The shared menu omits evaluation deployments and batch plans with missing
referenced files, logging the missing path. If none remain, that evaluation
form is hidden. These unavailable inference entries do not block collection;
collection configuration validation and live safety gates still apply. Static
repository validation continues to report the broken references for repair.

Running the same configuration, experiment, and exact prompt in another
terminal attaches to the existing collection without resetting hardware, and
attaching with `collect-cli` adds terminal controls to that session. A different
active workflow is rejected. Both terminal and Viser use the same
run/revision-guarded input gate; typed or pasted input is not queued across
phases. In Viser:

- **Ready** offers **Start recording**, **Reset position**, **Reset after saving**,
  and **End session**.
- **Preparing to record** means the dataset transaction is open and both cameras must produce a
  new frame; episode controls remain disabled. Keep the A1 still: this window
  is not part of the episode, and motion during it aborts the start as a
  discard.
- **Recording** offers **Save episode** and **End session**. **More actions** contains
  **Save and hold pose** and **Discard episode**. The progress details show sampled/stored frame
  counts and effective FPS. Keeping position skips Reset for that Save. Discard
  still runs its configured Reset.
- `Saving`, `Discarding`, `Resetting`, and other busy phases disable episode
  buttons until the child announces the next one-shot input gate.
- An unavailable session, stale telemetry, rejected command, or failed workflow
  is shown explicitly. Reset, discard, and end-session actions ask for
  confirmation.

If the workspace service is already running, `just collect` submits the collection to its
existing workflow owner. Otherwise, the command starts only a private
current-user Operator Session for that collection; it does not open another LAN
HTTP server. `Ctrl+C` stops the exact active run through the same supervised
boundary.

Standalone mode is intentionally partial: camera images are available when the
persistent Camera Bridge is running, while joints, relay status, motor status,
and TF remain unavailable until their owning execution runtime exists. This may
show red relay/motor diagnostics with the arm off; it does not open or probe the
arm. No `CameraInfo` or camera-to-robot calibration is currently tracked, so the
layout keeps images in 2D panels instead of inventing a 3D camera transform.

The shared observation stack survives `just stop`. Use `just cameras stop` to
close the camera owner and Foxglove. The authenticated workspace and its local
workflow service remain available. Use `just foxglove status`, `just foxglove logs`,
`just foxglove restart`, and `just foxglove stop` to manage the Foxglove endpoint.

Foxglove is trusted-LAN telemetry only. The bridge grants the configured topic
and asset allowlists and denies ROS service calls, client publication, parameter
access, and client-advertised topics. Regenerate the tracked layout with
`just foxglove-layout` after changing System topics, joint names, or the URDF.
Restart the affected camera and observation processes when changing their
shared System configuration. Custom System files require the
`observability.viser_bind` and `observability.viser_port` keys and should
remove the former `operator_panel.services` table.

### Persistent web workspace

After building the observation images, install Node.js 22.12+ (or Node.js 20.19+ on
the 20.x line) and npm. Then build the workspace and install the per-user service:

```bash
just web-setup
```

Run `just web-build` after frontend changes. It installs locked dependencies,
checks TypeScript, and builds the React and shadcn/ui assets. The Viser workspace
serves the build from the checkout over the existing HTTP endpoint. Restart
`a1-workspace.service` when the host Operator Session or workflow code changes.

The user service starts at host boot and owns the private Operator Session.
It starts observation processes without launching an arm, leader, or collection
workflow. Check it with `systemctl --user status a1-workspace.service` and
`journalctl --user -u a1-workspace.service`. The workspace's **Operations**
tab provides camera start and stop, hardware checks, reset, evaluation, batch,
and dataset tools.

First setup stores the initial password in
`~/.config/galaxea-a1-runtime/web/initial-password` outside the repository.
To add a second password from the host, run
`.venv/bin/python -m galaxea_a1_runtime.runtime.web_access add-password`, enter
a different password at the hidden prompt, and run `just viser restart`.
Both passwords follow the same 12-character minimum. Existing browser sessions
need to sign in again when the second password is added.
The **Password** menu changes the password supplied in its current-password
field and signs out other sessions. Re-running setup preserves both passwords. Normal sign-in lasts for the browser session,
with an eight-hour server limit. **Remember this browser** keeps that browser signed in for
seven days across browser and workspace restarts, using a login cookie. Signing
out revokes that cookie. Changing the password invalidates all remembered logins.
The workspace uses HTTP on the trusted LAN, so network traffic remains unencrypted.

On **Collection**, each arm shows **USB detected** when the host sees its
configured serial device and **Live feedback** when it receives fresh readings.
Before a collection starts, either arm can be detected without live feedback.
**Agent View** and **Wrist View** fill the main preview area. Open
**Diagnostics & 3D view** below the cameras for device details. **Signals & logs**
shows the SO Leader positions after its bridge starts.

Use **Leader joints** to identify a physical joint from its encoder ID.
**Start readings** opens only the leader serial bus and requires all torque
flags to be off. Support the arm, choose **Set baseline**, then move one joint
at a time. **Stop readings** releases the bus before collection or reset.
**Prepare reset** releases the inspection session and opens a leader-only reset
with **Start reset** and **Stop reset**. Stop requests cancel the motion and
attempt to verify torque-off. Keep the physical power cutoff accessible.

Use **Task Name** to find an existing task or enter a name and choose
**Create task**. The page shows its **Collection** and exact **Prompt**. A new
task uses the entered name as its prompt and gets a stable collection ID. Select
the same registered task in a later session to record into that collection.

Choose **Start collection**, then confirm **Reset and record**. The runtime
starts the cameras and A1 driver, resets both arms, and starts the first
recording automatically. Hold still until **Recording** appears.
**Stop recording** closes the take and queues its dataset export. Then choose
**Reset both arms** or **Keep current pose**. Use **Record next episode** for
another take, or **End session** to close the collection runtime. Use
**Operations → Hardware check** for a device probe and **Operation log** for
startup failures.

Buttons that start Collect, Evaluation, Batch, or Reset **MOVE HARDWARE**. They
launch the existing repository entrypoints and never publish ROS messages from
the Web server. Only one workflow may run at a time. Input buttons appear only
when the child is at the corresponding prompt; one click locks them until the
next prompt, so decisions cannot queue through a later step. **Stop operation** sends
`SIGINT` so the owning script can lock the relay and clean up. If cleanup does
not finish, the panel stays available and requires `just stop` before retrying.
The Reset view is A1-only: it validates the selected System and pose first,
starts ROS, the driver, joint tracker, and locked relay, performs the staged
reset, and always stops those owned services afterward.

Reset and LingBot inference progress appears above the session terminal and
updates in place. The terminal keeps durable lifecycle output in its own scroll
area, follows new lines while it is at the bottom, and preserves the current
position when you scroll up to inspect history.

The unified CLI can register exact prompts and maintain other repository
configuration:

```bash
just configs
just prompts
just prompt-catalog-create \
  configs/tasks/my_collection/catalog.json my-collection arrange_blocks \
  "arrange the blocks in the tray" train
just prompt-register \
  configs/tasks/my_collection/catalog.json stack_blocks \
  "stack the blocks from largest to smallest" ood
.venv/bin/galaxea-a1-runtime config template batch \
  configs/runs/lingbot/fruit_placement.toml > /tmp/new_batch.toml
# Edit /tmp/new_batch.toml, including a unique batch.id, then:
.venv/bin/galaxea-a1-runtime config validate batch new_batch /tmp/new_batch.toml
.venv/bin/galaxea-a1-runtime config create batch new_batch /tmp/new_batch.toml
.venv/bin/galaxea-a1-runtime hardware
.venv/bin/galaxea-a1-runtime collect EXPERIMENT --task "TASK"
.venv/bin/galaxea-a1-runtime dataset doctor EXPERIMENT
.venv/bin/galaxea-a1-runtime dataset doctor EXPERIMENT --json
.venv/bin/galaxea-a1-runtime dataset export-v21 EXPERIMENT
.venv/bin/galaxea-a1-runtime dataset export-v21 EXPERIMENT --json
.venv/bin/galaxea-a1-runtime evaluate TASK_ID --scene-note "SCENE"
.venv/bin/galaxea-a1-runtime batch configs/runs/lingbot/mango_placement.toml \
  --scene-note "SCENE" --resume
.venv/bin/galaxea-a1-runtime reset configs/poses/a1_collection_start.toml
```

Prompt registration is hardware-free and create-only: it rejects duplicate ids
or exact text, validates the complete catalog, assigns the next stable display
order, and writes one JSON record. Use `train` only for a prompt known to belong
to the training set; otherwise use `ood`. Review and commit the generated file.
New configurations follow the same agent-owned pattern: start from a same-kind
template, validate the candidate, then create and commit it.

The control panel uses a random per-process request-integrity token, but that
token is delivered to every browser that opens the page and is not user
authentication. Bind it only on a trusted LAN, restrict port `8765` with the
host firewall when the LAN is shared, and never proxy or port-forward it. The
separate Camera Web remains read-only and has no control endpoints.

The reusable Web/process/configuration core is provided by the pinned
`embodied-ops` dependency and documented in its
[`operator_panel/README.md`](../external/embodied-ops/src/embodied_ops/operator_panel/README.md).
Another repository provides its own adapter and child input announcements;
A1-specific loaders and commands are not part of that core.

Optional EEF acceptance **MOVES HARDWARE**:

```bash
just eef-test
```

This step-gated check sends each accepted Cartesian nudge through the same
bounded URDF IK, named joint target, isolated jointTracker, and fail-closed relay
used by both policy bridges. A target outside the tracked workspace stops the
rollout before that target is published and reports the offending axes and bounds.

Run it only with a clear workspace. After any partial startup failure, use
`just stop` before retrying.

Optional read-only ROS bag capture while an A1 runtime is already running:

```bash
just rosbag start SESSION_NAME
just rosbag status
just rosbag stop
```

The recorder does not publish commands. It records the configured state,
target, staged, host, relay, gripper, telemetry-camera, mirror, diagnostics, and
TF topics under `outputs/rosbags/`. Stop it with `just rosbag stop` so the active
bag is finalized cleanly. These bags can be opened directly in Foxglove with the
same committed layout.

## 3. Reset and Teleop acceptance

Reset **MOVES BOTH DEVICES**:

```bash
just reset
```

It loads the tracked reset pose, moves A1 through the staged joint runtime,
moves the SO leader, closes both grippers, disables leader torque, and stops the
runtime. Do not manually move either device during reset.

Optional Teleop acceptance **MOVES THE A1** without recording:

```bash
just teleop-test
```

Exercise all six joint directions and the continuous gripper over a small
range. This starts the modified leader Teleoperator, the Runtime-owned
relative-anchor processor, the narrow A1 Robot protocol client, and the
supervised A1 Runtime service as one owned control chain. The first submitted
command must exactly hold the A1's observed six joints and normalized gripper;
relative mapping, configured bias, and leader gripper input begin on the second
frame. Leader degree feedback is unwrapped across the encoder zero; a
remaining processed joint jump above the tracked per-frame threshold stops the
session before publication. The Robot reaches the Runtime-owned backend through
the lightweight `galaxea-a1-runtime-protocol` package and tracked local Unix
socket; it does not load ROS or Runtime Python code. Do not substitute the
generic `lerobot-teleoperate` command: in
LeRobot 0.6 it uses identity processors and cannot safely pair leader degrees
with A1 radians. Use `just logs` for failures and `just stop` when finished.
The Teleop bridge log reports p50/p95 milliseconds for the A1 observation RPC,
the leader serial read, and the elapsed time from a completed leader read to
the A1 command acknowledgement. The startup hold is excluded from those
latencies. Acknowledgement confirms target submission to the runtime. Use the
recorded staged command, forwarded command, and measured joint feedback to
estimate the remaining tracking delay.

Use `just teleop-test high` for a standalone comparison with the A1 SDK's
higher-response joint tracker. It uses the same staged relay and moves the A1
with different tracking dynamics. Use small movements for the comparison and
finish with `just stop`. Collection, reset, and policy runs use standard tracking.

## 4. Record episodes

Collection **MOVES THE A1**:

```bash
just collect EXPERIMENT "put the fruit into the bowl"
```

`collect` starts the tracked services and cameras, then automatically resets A1
and the SO leader before exposing the first episode prompt. Episode gates come
from the Viser Teleop view by default; `just collect-cli EXPERIMENT
"<exact prompt>"` enables the terminal keys instead. The Teleop Viser section above describes both surfaces and the shared input gate. A
separate `just reset` remains available for acceptance and recovery, but is not
part of the normal collection sequence.

Reuse the same `EXPERIMENT` for related prompts. For example, four socket
positions belong to one `plug_insertion_v1` dataset:

```bash
just collect plug_insertion_v1 "pick up the charger and insert it into the first socket from the left on the power strip"
just collect plug_insertion_v1 "pick up the charger and insert it into the second socket from the left on the power strip"
```

Each invocation appends episodes to the same dataset while standard LeRobot
task metadata keeps the prompts distinct. The web collection dialog offers
collection task sets, registered prompts and a one-time prompt.

Collection first records timestamped ROS 2 streams using the official rosbag2
MCAP recorder. The two color streams are encoded as independent JPEG frames
at quality 90. Depth and numeric telemetry remain lossless.
Each color stream has a bounded encoding worker. The recorded ROS 2
`sync_status` includes per-camera queued, published, overflow and failed
counters. Check these alongside source frame gaps to locate dropped frames.
`observability.enabled` must be true. Before starting the robot runtime,
collection checks actual delivery of both JPEG streams and the depth stream
from the recorder's ROS 2 environment. If a stream is missing, collection
refreshes the managed Camera Bridge once and checks again before proceeding.
The recorder also checks all required streams before opening the recording
gate and monitors live camera and robot freshness during collection.
Recording begins only when the child announces the recording gate; the
preparation window before it is not part of the episode. Keep the A1 still until
the console shows `Recording`: motion in that window aborts the start as a
discard, so a partially recorded motion never enters the dataset. The
raw episode is written at `data/recordings/EXPERIMENT/BAG_ID/`, including
`episode.json`, exact task, configuration snapshots/hashes, operator boundaries,
and `bag/`. MCAP chunks use lossless Zstd compression at the Default level.
The recorder rotates to a new MCAP file every 30 seconds and the collector syncs
completed files to disk.
A storage split leaves the collection as one take.

One recording can span several repetitions. When `max_duration_s` is zero,
the recording stays open until the operator stops it. For training on
individual repetitions, export the selected time ranges directly from the
raw bag into a separate dataset. The slice bounds are relative to recording
start and apply to the output clock and selected camera frames. Adjacent
slices can share a boundary. Overlapping slices from the same raw bag are
rejected in one dataset. A batch shares the source reads and content hashes.

`[collection.raw_retention]` owns raw-bag retention. An explicitly discarded
or quit recording is removable under the enabled policy. When usage exceeds
`max_bytes`, oldest saved originals with a committed whole-take export are
eligible for rotation. A slice or recovered prefix does not authorize
rotation of its original. Pending, failed, interrupted, and in-use recordings
are protected. When protected data fills the allowance, archive recordings
before starting another take. Do not use validation-only bags as training
demonstrations.

Save finalizes the bag and records its export request on disk. The persistent
workspace runs one export process while idle. Starting a workflow interrupts an
automatic export, which resumes from its raw input when the workspace is idle
again. The collection and exporter share a lock to avoid overlapping data work.
The page reports raw save immediately and shows the latest export outcome
when idle. `just bag-export-pending` processes queued saves on hosts without
the persistent workspace. Use `just bag-export-pending --enqueue RAW_BAG` to
add a previously saved recording to the queue.

Export builds a physical-time grid at the configured
collection FPS, interpolates bounded state samples and holds causal commands.
Camera reuse is explicit; source frames are never relabeled as new exposures. A
stationary prefix is trimmed with configured preroll, and an entirely stationary
recording creates no training episode. Timing and raw-source records commit
atomically with images and numeric rows. The export streams selected images
from the MCAP reader into the dataset writer and releases each decoded image
after its last use. Each export reports source FPS, maximum gaps, clock offsets,
and frame reuse. Automatic export requests review when a camera gap exceeds
three native frame periods, an image offset exceeds three output frame periods,
or three consecutive output rows reuse a camera frame. Reviewed intervals can
be exported explicitly. An export error preserves the raw recording and its
report. Interrupted staging directories are moved into
`data/datasets/.interrupted-exports/` during repair. Reset after save or discard
retains its guarded policy.

Retry a finalized, saved raw episode without ROS discovery or hardware access:

```bash
just bag-export data/recordings/EXPERIMENT/BAG_ID
# Reproduce into a separate dataset instead of appending the same source twice:
just bag-export data/recordings/EXPERIMENT/BAG_ID --experiment EXPERIMENT_REEXPORT
# Export two adjacent demonstrations to one dataset from their original clocks.
just bag-export data/recordings/EXPERIMENT/BAG_ID --experiment EXPERIMENT_SLICES \
  --slice 12.5 34 --slice 34 51
```

After an interruption, recover closed MCAP parts before exporting:

```bash
just bag-recover data/recordings/EXPERIMENT/BAG_ID
just bag-export data/recovered_recordings/EXPERIMENT/BAG_ID
```

Recovery keeps the original untouched and uses hard links on the data filesystem.
It rebuilds ROS bag metadata, retains the recording start and clips the end to
the available data with room for timestamp alignment. The last unclosed part
may be lost. The exporter still checks timestamp coverage and data quality.
Older recordings with raw RGB can still be exported.

The exporter requires the recorded Teleop/System configuration hashes to match.
Retain those configurations when collecting; restore the exact tracked versions
before retrying an older bag. It rejects incomplete/discarded bags, duplicate bag
IDs in a dataset, unknown clocks, missing required streams, excessive gaps,
clock reversal and action discontinuities. Conversion uses a network-isolated
Jazzy reader and needs temporary disk space for selected decoded images.
Delivery-latency checks cover the operator recording interval plus each stream's
configured freshness window on both sides, preserving boundary samples needed
for alignment. Delayed messages farther away in preparation or teardown do not
reject the recording; clock validity, output coverage and selected-sample
freshness remain required.

Raw-bag retention can rotate an older bag away before a retry. The already
committed canonical dataset is unaffected, but that bag can no longer be
re-exported.

`meta/timing/episode-NNNNNN.parquet` contains each output frame's integer
nanosecond sampling time, camera source/receive times, image message indices and
reuse flags, state interpolation endpoints, and causal command timestamps.
The matching JSON file records the raw bag identity, location, file hashes and
capture boundaries. LeRobot `timestamp` remains the relative fixed-FPS training
clock; it now corresponds to a grid in real time. Unstamped legacy robot messages
explicitly use receive time while retaining source timestamp zero. Such rows do
not imply hardware sampling-time accuracy.

Use a new experiment for this capture contract; existing pre-migration datasets
remain inspectable but cannot be silently appended with bag-aligned episodes.

The collector loads ROS1 from the tracked Python 3.12 overlay and A1 SDK without
adding Ubuntu's system Python packages. This keeps LeRobot resume isolated from
ABI-incompatible optional packages such as the system SciPy build.

Do not hand-edit a dataset while collecting. The exact feature contract and
atomic append behavior are documented in
[Architecture](ARCHITECTURE.md).

## 5. Inspect the direct LeRobot dataset

After quitting:

```bash
just stop
just dataset-doctor EXPERIMENT
just dataset-doctor EXPERIMENT --json
find data/datasets/EXPERIMENT -maxdepth 3 -type f | sort | head
.venv/bin/python - <<'PY'
from pathlib import Path
from lerobot.datasets import LeRobotDatasetMetadata

root = Path("data/datasets/EXPERIMENT")
meta = LeRobotDatasetMetadata("OWNER/REPO-ID", root=root)
print(meta)
print(meta.features)
PY
```

Replace `OWNER/REPO-ID` with the ID printed by the collector. Joint-action
training can consume this v3 dataset directly; it already contains canonical
state/action vectors, paired cameras, per-frame task text, stats, and episode
metadata. Hidden sibling staging directories indicate an interrupted append;
inspect them before removal.

### Derive EEF or LeRobot v2.1 from canonical v3

Joint-action v3 training consumes the recorded dataset directly. For EEF action
semantics or an older LeRobot reader, create a strict tracked config such as
`configs/datasets/EXPERIMENT_derivatives.toml` with these owners:

```toml
[system]
config = "configs/system/a1.toml"

[derivation]
overwrite = false

[source]
root = "data/datasets/EXPERIMENT"

[outputs.joint_v21]
target_root = "data/processed/EXPERIMENT_joint_v21"
archive_path = "data/exports/EXPERIMENT_joint_v21.tar.gz"
repo_id = "OWNER/EXPERIMENT"

[outputs.eef_v3]
target_root = "data/processed/EXPERIMENT_eef_v3"
archive_path = "data/exports/EXPERIMENT_eef_v3.tar.gz"
repo_id = "OWNER/EXPERIMENT"

[outputs.eef_v21]
target_root = "data/processed/EXPERIMENT_eef_v21"
archive_path = "data/exports/EXPERIMENT_eef_v21.tar.gz"
repo_id = "OWNER/EXPERIMENT"

[kinematics]
urdf = "third_party/A1_SDK/install/share/mobiman/urdf/A1/urdf/A1_URDF_0607_0028.urdf"
base_link = "base_link"
tip_link = "arm_seg6"
```

Then build all derivatives, or one independently:

```bash
just derive configs/datasets/EXPERIMENT_derivatives.toml
just derive configs/datasets/EXPERIMENT_derivatives.toml eef-v3
just export-v21 EXPERIMENT
just export-v21 EXPERIMENT --json
just derive configs/datasets/EXPERIMENT_derivatives.toml eef-v2.1
```

The source repo ID and task are read from its committed provenance instead of
being duplicated in the derivative config. Every final output derives from the
canonical v3 root. Joint v2.1 exports directly; the temporary EEF v3 workspace
used for EEF v2.1 export is removed.

### Hugging Face task-collection repositories

Use one repository per task collection, with exact prompts distinguished by
`task_index`. Repository names describe the collection; action representation
and storage format belong in branches, not `-eef-v21` or `-joint-v30` suffixes.
Where available, `main` contains EEF LeRobot v2.1 and `v3` contains EEF LeRobot
v3.0. Additional existing representations use explicit names such as
`joint-v2.1`, `joint-v3`, or `raw-v3`. A legacy raw-v3 branch is not an EEF
LeRobot v3 dataset. Joint-only or raw-only collections retain their actual
representation on `main`; never relabel them as EEF without conversion.

`just derive` builds local packages and does not upload or select a Hub branch.
Its outputs share the collection `repo_id` while retaining separate local
paths. Select the correct revision explicitly when publishing or loading a
non-default format. Preserve existing visibility, exact prompts, curation,
source mappings, media and numerical semantics during repository migrations.
Record verified source and destination commits under `outputs/quality/` before
removing superseded repositories with explicit user authorization.

## 6. Failure recovery

First stop repository-owned resources:

```bash
just stop
```

Then diagnose the narrow layer:

| Symptom | Command or action |
| --- | --- |
| serial/device missing | `just hardware` |
| camera missing, stale, or slow | `just camera-check`; inspect USB topology |
| Teleop process exited | `just logs` |
| A1 Robot service socket already exists | run `just stop`, verify the service is absent, then inspect and remove only the exact socket configured in System config |
| model missing | `just models` |
| configuration or test failure | `just check` |
| derivation rejected a dataset | inspect its metadata and files; do not weaken validation |

Never run two apps that own the same driver, tracker, camera, serial port, or
publisher. A1 status interpretation and direct-debug procedures are maintained
only in [Safety](SAFETY.md).

The A1 Robot service deliberately refuses to unlink a pre-existing socket at startup. This
keeps a second runtime from taking over an endpoint that may still be owned. Treat a
leftover socket as crash evidence and remove it only after the owning process is proven
stopped.

## 7. Policy deployment

### EEF IK

TRAC-IK Distance is the sole numerical IK implementation.
`configs/system/a1.toml` keeps the URDF, base/tip links, solve timeout,
Cartesian acceptance tolerances and joint displacement bound under `[eef_ik]`.
The operator-requested 2026-11-05 settings use 10 mm position, 0.05 rad
orientation, and 100 ms search time. The joint displacement bound remains
1.70 rad. These numerical settings apply to all consumers of this System;
measured subgoal arrival and minimum progress remain deployment-owned.
A larger IK tolerance can admit a stationary solution for a nearby target;
recovery independently rejects such holds. Offline replay validates endpoint
solves, not live tracking or task completion.
TRAC-IK uses per-axis search envelopes while acceptance uses Cartesian vector
norms. If all native candidates fail those norm checks, a repeated request for
the same pose/joint-delta bound searches 90%, then 80% axis envelopes. The first
attempt always uses the full envelope, and every attempt retains the same
System norm tolerances, absolute joint limits, displacement limit, and search
time budget. Success, a changed target, or a rejection without norm candidates
returns to the full envelope. This is numerical search diversification, not a
relaxation of acceptance. Rejection diagnostics include the native return code,
candidate count, norm-rejected count, and search scale.
The adapter owns its cache path, numerical epsilon and worker protocol deadlines.
Model chunk size, recovery, reset, tracker and relay remain separate concerns.

Build and check the numerical adapter without hardware:

```bash
just trac-ik-setup
just trac-ik-check
just check
```

The build uses the System runtime image's installed `ros-noetic-trac-ik-lib`.
The cache receipt records the immutable image and source/binary hashes. Rebuild
after changing the native adapter or runtime image. Static config parsing and
`just check` do not require this local build. EEF run/batch launchers check it
before opening cameras or robot services; the solver also verifies it before
starting its private worker. Missing or stale builds stop execution.

The solver uses fresh feedback and independently checks FK, absolute joint limits
and displacement. Bridges recheck feedback after solving. Worker errors stop the
application. Recordings include the fixed `trac_ik_distance` identity and solve
time. The solver returns endpoints, not velocity-limited or collision-checked
trajectories. The retired numerical backends are not fallback options.

### One-shot model release registration

A family of checkpoints from one pinned Hub revision is registered from one
tracked release plan (`configs/releases/*.toml`): the source revision, one
entry per model with its release folder, checkpoint step, runtime class, and
task catalog, plus the deployment port bases.

```bash
just model-register-release configs/releases/distill_wam_a1_pour_water_20261105.toml \
    --from-local models/Distill-WAM
# iterate on one model at a time
just model-register-release configs/releases/distill_wam_a1_pour_water_20261105.toml \
    --only kitchen_pour_water_student
```

The registrar fetches the pinned revision's tree and requires every release
folder to carry exactly the reviewed file set. Local content is hard-linked
into hidden artifact staging and checked once against the release LFS SHA-256
(git blob hash for small metadata files); a missing local folder downloads from
the Hub instead. It then generates the model descriptor, manifest, contract,
and deployment as create-only files, publishes the artifact by atomic rename,
and validates the deployment and checkpoint metadata. An edited generated file
is a conflict, not an overwrite. Receipts land under
`outputs/model_registration/<release-id>_<timestamp>/`.

Afterwards, `just model-verify configs/models/diffusion2one/<name>.toml`
hash-checks one artifact, `just models` validates every registered artifact,
and the static doctor parses every release plan.

### Selecting a registered model

```bash
just infer-list            # copyable model/task commands for ready targets; starts nothing
just inference --list       # deployments, models, prompts, and artifact state
just inference              # numbered target selection, then prompt selection
just inference <selector>   # deployment id or path, model id, or descriptor name
```

`just infer-list` requires `jq` and prints one `just inference MODEL_ID --task
TASK_ID` command per catalog task for deployments marked ready whose model files
are present with the expected sizes. It does not run inference or verify weight
hashes/GPU readiness. Copy a printed line to launch that model/task. This list
covers the same LingBot-family targets as `just inference`; TFP uses `just tfp`.
Each output line is a plain command without labels or surrounding quotes, e.g.:

```bash
just inference diffusion2one/a1_nyush_relation_left_eef --task place_teapot_left_of_cup
```

A catalog with one prompt starts directly; a multi-prompt catalog asks for the
tracked task id, and `--task` makes that choice explicit. `--action server` and
`--action smoke` stay hardware-free; `run` (the default) **MOVES HARDWARE**
through the staged tracker and relay. `--dry-run` prints the exact runtime
command and starts nothing. The equivalent explicit form is
`just lingbot --config <deployment> --task <task>`.

### Model setup

Set up either pinned EEF-policy backend and its immutable Hugging Face artifact,
then exercise the complete model-service protocol without ROS, cameras, or arm
I/O:

```bash
just lingbot-setup
just lingbot-smoke
just lingbot-attention
scripts/apps/lingbot/a1_lingbot_runtime.sh server-stop

just pi05-setup
just pi05-smoke
scripts/apps/pi05/a1_pi05_runtime.sh server-stop

just tfp-setup
just tfp-smoke
```

LingBot smoke validates reset, inference, temporal-cache synchronization, and
reinference. `just lingbot-attention` loads the tracked real teacher-forcing
episode without opening hardware, populates the actual-observation KV cache,
decodes the model's exact paired-camera prediction, aligns the four latent
attention frames to RGB anchors 0/4/8/12 of the 13-frame VAE decode, and writes
source images plus 30-layer WAM overlays under
`outputs/inference/lingbot-fruit-placement-eef/attention-audits/`. The audit
separates action-to-predicted-future, predicted-future-to-actual-history,
direct action-to-actual-history, and the composed
action-via-predicted-future-to-history paths. The four cached real
observations produce one new streaming-VAE latent, so actual-history maps align
to raw frame anchors 0/4 rather than inventing maps for frames 1–3. Every
front/wrist 8×8 map is overlaid on the actual or decoded future image that owns
those tokens. These are diagnostic associations: the rollout averages heads,
averages only the configured executed-action queries, and omits text
cross-attention, MLP/gating, cached-action, and other unselected cache paths. It
is not causal attribution.
Pi0.5 smoke runs one synthetic two-camera/state inference and validates the
returned horizon. TFP smoke loads the transferred step-1500 checkpoint with
the pinned TFP-Ultra checkout, runs synthetic RGB inference on CUDA, and sends
no robot command. The LingBot and Pi0.5 smokes leave their managed GPU server available for log
inspection; the matching `server-stop` command releases it. Follow the
[Model registry](../models/README.md) to review the exact input/action contract.
A new weight revision gets a new model descriptor and manifest; do not repoint
a mutable alias or edit an existing revision in place.

For a hardware-free replay against the real processed training episodes:

```bash
just offline-eval
# or assign a durable run identity
just offline-eval REVIEW_ID
```

This command starts only one managed GPU model service at a time. It does not
initialize ROS, cameras, serial devices, or robot publishers. It validates all
130 episode tables, checkpoint provenance, trim/RGB alignment and normalization,
then runs LingBot first-frame inference plus teacher-forced cache replay and
Pi0.5 first/middle/late-frame inference. Results and contact sheets are written
under `outputs/offline_evaluation/fruit_placement/RUN_ID/`. This is a
training-set regression check, not evidence of held-out generalization or live
closed-loop task success.

For a focused sequential Teacher Forcing replay of the tracked episode, with a
per-step prediction-to-ground-truth action report for both models:

```bash
just teacher-force
# or assign a durable run identity
just teacher-force REVIEW_ID
```

LingBot receives ground-truth post-action images and ground-truth actions in
each temporal-cache update. Pi0.5 receives the ground-truth image and full state
at every step; its service has no action-history input. The result is written as
`TEACHER_FORCING_REPORT.md` beside the detailed per-step JSON files under the
offline evaluation output root.

Starting either app may **MOVE THE A1** when its tracked execution setting is
enabled:

```bash
just lingbot
# select another registered LingBot checkpoint without editing a deployment
just lingbot --model mango_placement_eef
# plug insertion uses its own model and task catalog
just lingbot --config configs/deployments/lingbot/plug_insertion_eef.toml

just pi05
tmux attach -t pi05-a1

# Absolute-joint TFP-Ultra checkpoint; runs in the invoking terminal.
just tfp
```

`just lingbot` first asks for an optional scene note (press Enter to leave it
blank; `q` cancels), then starts a fresh marked
policy-server process and the A1 services and runs the bridge directly in the
invoking terminal. Before the first policy call the bridge stages a current-joint
hold and waits for the staged tracker to answer it, because `jointTracker`
publishes no staged command until it receives a target; the relay stays LOCKED
until that hold is confirmed, so a single run needs no separate reset to produce
staged commands. Its single `[RUN]` line
updates in place with inference, execution, EEF, and paired-camera recording
progress. `Ctrl+C` stops the foreground bridge, locks the relay, and tears down
the policy server and A1 services. LingBot has no tmux attach/detach lifecycle.

`just tfp` verifies the pinned source, isolated package versions, metadata, and
full checkpoint SHA256 before opening hardware, then performs the tracked
smooth A1-only reset to the checkpoint's training start pose. Diffusion sampling
uses the pinned seed after model construction, matching the upstream deployment
smoke. It then reads the same raw
Camera Bridge pair and sends the checkpoint's seven absolute joint/gripper
values through the local A1 Robot service. The service reuses the shared current
hold, exclusive lease, finite/absolute-limit checks, staged tracker, and
fail-closed relay. TFP targets are not clipped or projected at action-chunk
boundaries; the operator has accepted the reviewed checkpoint's discontinuity
at its first replanning boundary. The tracked `max_actions=0` means unlimited
execution at 30 Hz; `Ctrl+C`, camera staleness, an invalid action, or a service timeout
all close the command lease and lock the relay.
At each eight-action policy query, the tracked diagnostics print the LTC belief
norm/update, cosine retention, effective-time-constant and write-gain percentiles,
and aggregate per-layer memory-FiLM contribution. The complete 256-dimensional
before/after belief and all 12 layer ratios are written under
`outputs/inference/tfp-press-button/diagnostics/<run-id>/belief.jsonl`. These are
continuous hidden-state diagnostics, not labeled event probabilities. Collection
reuses the existing forward pass and never submits an additional diagnostic action.

The persistent AgentView/wrist dashboard remains at
`http://0.0.0.0:8088` (replace `0.0.0.0` with this host's LAN address from
another machine) before, during, and after a run. The bridge records the full,
unoverlaid AgentView and wrist streams from the same atomic raw-frame pair used
by inference. Normal completion, an execution error, and `Ctrl+C` all lock the
relay before closing the camera and atomically publish both named MP4s plus
their source timeline under
`outputs/inference/lingbot-fruit-placement-eef/recordings/`.
Every selected run,
including a startup that later fails, gets one timestamped task directory. A
successful recorded run contains
`SCENE_NOTE__INPUT_PROMPT__YYYYMMDD_HHMMSS__front.mp4`, the matching
`__wrist.mp4`, `camera_timeline.jsonl`, `camera_recording.json`, `runtime.log`,
`policy_server.log`, and `metadata.json`. Filename components retain Unicode
letters/digits and replace punctuation or whitespace with `_`. The metadata
stores a skipped scene note as an empty string; its filename component uses
`note`. CLI `--scene-note ""` skips the prompt explicitly. Evaluation and batch
Web forms also allow a blank scene note. The metadata
binds the original scene note, exact prompt, task id and distribution,
deployment/System/model configuration, model and Git revisions, timestamps,
exit status, and artifact names to that run. The final absolute run directory
and video frame count are printed after finalization.

LingBot and Diffusion2One rollouts also always save a read-only `motion/` journal,
independently of the camera-video switch. It starts when the policy bridge opens
(after the batch reset) and closes after motion is disabled. `events.jsonl`
retains measured joint position/velocity/effort and names, EEF and gripper
feedback, named joint targets, tracker staged commands, relay forwarded commands
and status, model targets, exact IK input joints, solutions/rejections, and
recovery origins. It records delivered messages without periodic sampling. Each event has a
contiguous journal sequence, host monotonic/wall timestamps, and original ROS
header stamps. Divide `monotonic_ns` by 1e9 to align receipt times with the
camera timeline's source monotonic clock; source capture and callback receipt
times are distinct. `robot.urdf`, `system.toml`, and `deployment.toml` snapshot
the reconstruction inputs with SHA-256 receipts. Journal metadata reports
written stream counts and completion; `source_sequence_stats` separately flags
source sequence discontinuities (upstream/ROS receive loss or publisher restarts).
Completion means received events were drained to disk, not guaranteed delivery
of every source publication. Same-process ROS subscribers share the control
subscriber's existing receive policy. Callbacks use a bounded asynchronous
writer, and overflow/write failures stop the rollout at the next recording
health check. An absent completion manifest indicates an interrupted recorder,
not a complete trajectory. This journal does not include the preceding reset.
While running it is in `.<run_id>.motion/`; finalization moves it into the run
directory. It creates no ROS command publishers and changes no IK limits.

For an Enter-gated sequence of multiple prompts and repeated trials:

```bash
just lingbot-batch
# or use another tracked plan
just lingbot-batch configs/runs/lingbot/fruit_placement.toml
# run all six catalog tasks with the registered step-200 mango checkpoint
just lingbot-batch --model mango_placement_eef configs/runs/lingbot/mango_placement.toml
# three Enter-gated attempts of the trained first-socket plug prompt
just lingbot-batch configs/runs/lingbot/plug_insertion.toml
```

Edit `retries_per_prompt` and the ordered `task_ids` in the tracked run plan.
`retries_per_prompt=0` means one attempt per prompt; `2` means one initial
attempt plus two repetitions. Enter one optional scene note for the batch;
press Enter to leave it blank for all attempts. Before every
attempt, the command displays its task/repetition index and waits: `Enter`
starts the tracked A1-only reset and then inference, while `q` stops before the
next reset. The SO leader is not opened. Every attempt gets its own paired
videos, camera timeline, metadata, and logs. An IK target that does not converge
or exceeds the tracked
solution-delta bound safely locks the arm without publishing the rejected target, finalizes the
attempt with `status=safety_stopped`, and asks for an evaluation decision.
`Enter` counts it and advances, `d` records it as discarded and returns the same
slot to the Enter/reset gate, and `q` stops with that slot pending. The decision
is stored in `metadata.json`. Reset, model, ROS, camera, serial, and other
infrastructure failures still abort the batch and remain pending.

The plug-insertion checkpoint was trained only on `charger_socket_1`. Its
dedicated model-bound catalog exposes only that prompt; the separate collection
catalog retains the other socket prompts without claiming that this checkpoint
trained on them. The tracked 286-call budget covers the longest 1143-frame
source episode at four executed actions per model call, so the policy replans
twice as often while retaining the original 1144-action budget. Use the
dedicated deployment; selecting `plug_insertion_eef` on the default fruit
deployment would retain the wrong task catalog.

Resume the same scene without repeating durable completed slots:

```bash
just lingbot-batch-resume
just lingbot-batch-resume --model mango_placement_eef configs/runs/lingbot/mango_placement.toml
```

Enter the exact same scene note (or leave it blank again if previously skipped).
Resume validates the current plan's batch id,
task position, attempt number, both videos, camera timeline/sidecar, shared frame
count, and both logs. It skips
`completed` slots and `safety_stopped` slots explicitly counted by the operator;
discarded, undecided, interrupted, and infrastructure-failed slots run again.
Earlier runs made before typed safety-stop metadata are also recognized when
their valid runtime log contains a known IK or workspace target rejection
message and their operator decision is recorded as counted.

Inspect which slots are valid at any time:

```bash
just lingbot-batch-report randomized_A
just lingbot-batch-report randomized_A --model mango_placement_eef configs/runs/lingbot/mango_placement.toml
```

The report lists every plan slot as `VALID`, `PENDING`, or
`DUPLICATE_VALID`, including the selected run id and evaluation decision. A
normal completed rollout is valid automatically; a target safety stop is valid
only after the operator counts it. Discarded and undecided runs are excluded.

After all slots are valid, export exactly one run per slot:

```bash
just lingbot-batch-export randomized_A
just lingbot-batch-export randomized_A --model mango_placement_eef configs/runs/lingbot/mango_placement.toml
```

Export refuses incomplete or duplicate-valid batches. It atomically writes one
`.tar` under `outputs/exports/lingbot/` containing a manifest plus each selected
run's MP4, `metadata.json`, `runtime.log`, and `policy_server.log`. The manifest
records prompt/task provenance, attempt indices, status/decision, file sizes,
and SHA-256 hashes. MP4s are already compressed, so the tar is intentionally not
gzip-compressed.

Run one live app at a time and use `just stop` when switching.

Both commands first display the approved prompts from
`configs/tasks/model_contracts/fruit_placement/prompts/`: five training prompts and the explicitly
marked OOD `lemon_bowl` evaluation prompt. Select by number, tracked task id, or
the exact prompt; `q` cancels before the model server, ROS, cameras, or hardware
are opened. The selected task id, train/OOD provenance, and exact prompt are
printed again by the bridge.

The reviewed fruit-placement deployments are currently live-enabled. After
task selection, they start their first inference automatically when fresh
observations are available. Each deployment reads its operator-selected rollout
cadence directly from its tracked `[execution]` table; edit that owning config
when changing how much model output is consumed before replanning. Both solve
EEF targets with the tracked first-party IK and publish named joint targets
through jointTracker. Neither deployment waits for inference or action
confirmation. Their tracked finite call budgets cover the longest 526-step
training episode. Use `Ctrl+C` in the foreground LingBot terminal when its
rollout should end, or `just stop` from another terminal; normal completion and
manual stop both lock the relay, finalize AgentView recording, and end
successfully. A
genuine feedback or safety failure remains a nonzero error and identifies the
stale feedback source.

### Kitchen Object Placement π0.5

Open **Inference** in the signed-in workspace. Select **Collection**, **Weights**,
and an object and destination. **OOD** marks combinations outside training. Choose **Dry run** for live camera
and feedback checks or **Start inference**
to execute after confirming the work area is clear. Live inference has no
action-step limit by default. Set **Max action steps** or pass `--max-steps N`
to stop after an explicit budget. **Dry run** uses the deployment's finite
dry-run budget. **Stop** interrupts the active run or reset.
Once it has stopped, **Reset A1** moves A1 to the tracked
collection start pose. The panel shows the run log and camera framing.
**Raw recording** shows the full captured frames with the front crop marked.
**LeRobot crop** previews the dataset image geometry. **Model input** shows
the last RGB pair used by the actor, with a live resize preview before the first
inference. Every camera view is read-only.

The last π0.5 actor remains loaded for ten minutes after its last inference
connection, so repeated runs can reuse it through reset. Selecting another
weight replaces the cached actor. Stopping inference ends the command session
and locks the relay; the idle actor contains no robot connection and releases
its GPU memory after the timeout. The operation log reports actor load/reuse
and runtime startup times. Reset logs include alignment, gripper and motion
timings.

Live inference records synchronized front and wrist MP4s. The panel log gives the
output paths. Files are finalized when the run ends or is stopped; each run also
has camera timestamps and recording metadata.

`just kitchen` validates the checkpoint receipt and deployment configuration.
`just kitchen dry-run milk` reads fresh state and paired raw cameras while the
relay stays locked. `just kitchen run milk` starts the bounded execution workflow
from the current pose, using the exclusive A1 Robot command lease. Use `banana`,
`milk`, or `oreo` to select the corresponding training prompt. Ctrl+C closes the
lease and stops the workflow.

The policy predicts 32 steps. It uses the training quantiles and adds back the
six joints measured for that observation. The gripper result is capped to 0–1
before the command is submitted. Every joint in the configured execution prefix
must be within the System limits before the first command of that chunk.
Select 8, 16, or 32 under **Steps per replan**. The default is 8 steps at 30 Hz.
When an action-step budget is set, the final chunk is trimmed to fit it.
The model stays loaded during the run and replanning is synchronous.

### Banana Placement and Stove Operation π0.5

Select **Banana Placement** or **Stove Operation** in **Inference**. Both
offer **π0.5**, **π0.5 (Earlier)** and **ERIC Reverse**. The default π0.5
option is the later raw checkpoint.

These collections predict EEF targets. Each run captures its initial
measured EEF pose once. Every chunk reuses that pose for base-frame
translation offsets and relative XYZW quaternions. Before executing an
action, the workspace check and TRAC-IK validate the reconstructed target.
The joint command and gripper target go through the A1 Robot command lease.
For recorded EEF inference, supply an "episode_origin" array in the input NPZ,
with the episode's initial measured XYZ and XYZW for each observation.

### G1 Milk offline inference

`just g1-milk` validates the registered G1 Milk π0.5 and ERIC Reverse weights.
The offline command takes an original 1280×720 Action4 RGB image and a JSON
object keyed by the 28 registered arm and Dex3 joint names, in radians.
The task IDs are `grasp-and-lift` and `push-over`.

```bash
just g1-milk offline --weights pi05 --task grasp-and-lift \
  --rgb agentview.png --state state.json --output prediction.json
```

The result lists absolute targets in the weight profile's joint order.
This workflow reads files and writes predictions. G1 execution requires
a separate robot controller.

### Binary gripper for LingBot / Diffusion2One

Each deployment declares `[execution.gripper_binary]`. To use binary control:

```toml
[execution.gripper_binary]
enabled = true
threshold = 0.5
```

The threshold applies to the validated, de-normalized `0..1` model gripper
output: strictly greater than the threshold opens fully; equal or lower closes
fully. Current System endpoints are 0 and 104 mm. The threshold must be finite
and strictly between 0 and 1. This is a per-action switch with no hysteresis.
It does not force a grasp if the model keeps predicting values above threshold.
Existing server latent-envelope validation and quantile clipping remain in place.

To restore continuous control, replace the table with only `enabled = false`;
remove `threshold` when disabled. Configuration validation rejects unknown keys
and inactive tuning fields. Edit the deployment through the CLI, then start a
new inference session through the standard workflow. The handshake includes
the binary setting and rejects stale server contracts.

When binary mode is enabled, the `policy_target` motion event retains the
original `model_action` and the binary `absolute_action`. KV history receives
the executed binary target. Relation Left Teacher, Student, and FlashWAM step24
deployments currently disable binary mode and use continuous gripper outputs.
Their deployment configs contain only `enabled = false` in this table; other
deployments retain their configured mode.

The previously evaluated Relation Left threshold was selected from the sparse
interval between low and larger gripper commands in the 30 recorded Left-task
episodes. It was a candidate boundary, not a validated grasp classifier. Offline Student replays
showed that feeding binary targets into KV history can make predictions remain
at one endpoint; changing the threshold alone did not restore both opening and
closure. Start a new inference session to load any deployment threshold change.

### Settled observations for LingBot / Diffusion2One

All LingBot-family deployments declare `observations.wait_timeout_s = 2.0`.
An observation read returning no valid pair is retried within that budget while
retaining the last target and checking relay health, feedback freshness, and
joint limits. This applies before inference, inside each action chunk, and to
the final history image. A valid image returns immediately; this is not an
extra fixed delay. The existing System image-age and pair-skew limits still
apply. Reader/transport errors, stale robot feedback, relay faults, and shutdown
are not masked or retried. Persistent missing frames stop the rollout on timeout.
The bridge does not advance another action, insert a replacement history frame,
or commit partial KV history while waiting.

`CAMERA-WAIT` status and `camera_wait_start`, `camera_wait_complete`, and
`camera_wait_failed` motion events record transient recovery or timeout. During
chunk-end capture, the earlier of the observation deadline and the existing
settle deadline applies, so retries do not extend the total settling budget.

Each deployment declares `[execution.settle]`. Disabled mode contains only
`enabled = false`. Diffusion2One Student and FlashWAM deployments, including the
Student release-registration template, keep this optional debug wait disabled:

```toml
[execution.settle]
enabled = false
```

To enable a 500 ms wait once after each executed chunk for debugging, replace
that table with the following and restart inference. Camera-pair retries under
`observations.wait_timeout_s` remain active independently of this switch.

```toml
[execution.settle]
enabled = true
mode = "fixed"
min_wait_s = 0.5
timeout_s = 2.0
```

When enabled, the bridge holds the last target for at least 500 ms, then captures a new camera
pair for the final history frame before KV synchronization and the next inference.
Camera arrival and scheduling can add a small delay. The two-second timeout covers
both the wait and fresh-image capture; it is not an additional sleep. Fixed mode
checks feedback freshness, joint limits and relay health throughout the wait,
but does not claim measured stillness or target arrival. It applies once per
successfully executed chunk (normally eight actions), not once per action;
non-executing previews and rejected/incomplete chunks do not perform this wait.

The kitchen pour-water teacher and student deployments execute three model
frames (twelve actions) per call and disable chunk-end settling. Other teacher
deployments retain `mode = "measured"` with their existing timing and motion
bounds. Measured mode additionally requires `stable_window_s`,
`joint_range_rad`, and normalized `gripper_range`, and waits for joint/gripper
ranges to remain within those bounds for a continuous stable window. Fixed mode
rejects these inactive tuning fields. Both modes require `timeout_s > min_wait_s`;
measured mode also requires `timeout_s > stable_window_s`.
Timeout, interruption, or invalid feedback uses normal fail-closed cleanup.

The final history image is captured from both cameras strictly after the
configured wait gate, preserving the earlier history images and requested-action
cache shape. Only then is `compute_kv_cache` called. The upstream service encodes
ordinary query images only on the initial call, so sleeping after cache update
does not provide a settled image to later predictions. No extra temporal token
or fabricated repeated frame is inserted. The changed final sampling interval
is an experimental deployment cadence and is not equivalent to training timing.
Motion events `settle_start`, `settle_complete`, and
`settled_history_observation` retain mode, duration, endpoint tracking error and
the camera capture lower bound; measured mode also records motion ranges. Full paired video and feedback remain
recorded. To disable it, replace the table with only `enabled = false`. The same
enabled/disabled schema rule applies to `[execution.ik_subgoal]`.

The validated native Foxglove bridge is 3.5.0 and negotiates `foxglove.sdk.v1`.
Use a Foxglove client supporting this protocol; clients that offer only the old
`foxglove.websocket.v1` handshake receive HTTP 400. This is a local WebSocket
connection, not an automatic upload to Foxglove cloud storage.

### Conversational GraspGenX pick

Start `just grasp-service` in a persistent terminal, then use `just grasp "香蕉"`
(or another visible target name). The chat agent supplies the requested object's
box from the newly captured image; the worker then generates and executes a
GraspGenX grasp. `just grasp-status` reports the current job. Observe the lift;
the robot then places the object back and resets. See [GraspGenX](GRASPGENX.md)
for artifacts, tool calibration and the exact frame-bound selector contract.
Stop the foreground service with Ctrl+C; it interrupts its worker and stops the
owned motion runtime.

For the LAN demo, keep `just grasp-service` running and start `just grasp-demo`.
Open `http://<robot-LAN-IP>:8765`, enter a target such as “抓芒果”, or use
“一键复位”. `just grasp-reset` submits the same standalone reset from the CLI.
The demo uses the authenticated local Codex CLI for structured intent and fresh
image selection, then the existing GraspGenX worker for motion. Each pick resets,
captures a new scene, grasps, returns the object and resets again. The stop button
cancels the owned workflow. Camera, live point-cloud and generated-grasp views use ports 8088/8082/8083.
Demo configuration lives in `configs/graspgenx/web/demo.toml`; keep this service
on the trusted LAN.

Demo fast-command object names are owned by `fast_targets` in
`configs/graspgenx/web/demo.toml`. Standard pick phrases for these names skip
intent inference; visual selection still runs on a fresh image for each job.

The demo currently sets `keep_runtime_alive = true` in the pick configuration.
After a successful job the control services remain warm with motion disabled.
Stop `just grasp-service` with Ctrl+C to release them before another workflow.
Set the option false to restore per-job service shutdown.

For Pick and Place, enter an explicit instruction such as
“把香蕉放到香蕉左侧的空桌面”. Both the object and destination are selected from
one fresh capture; destination support, object footprint and the complete carry/
release/retreat route must pass before grasping. Vague destinations such as “那里”
need clarification. This first version supports visible empty flat support areas,
not stacking, insertion or handover. The gripper opens above the support and
returns home closed. Physical pickup/release success still requires observation.
The equivalent CLI request (with a frame-bound selector supplying both boxes) is:
`.venv/bin/python -m galaxea_a1_runtime.apps.graspgenx.pick_service --config configs/graspgenx/agentview.toml pick 香蕉 --destination 香蕉左侧的空桌面`.
