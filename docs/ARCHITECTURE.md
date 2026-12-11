# Architecture

This document owns the repository's design, configuration graph, data
contracts, and artifact layout. Live-control invariants are defined in
[Safety](SAFETY.md); operator procedures are defined in the
[Runbook](RUNBOOK.md).

## Layers

```text
Justfile / scripts
        |
        v
galaxea_a1_runtime.apps
        |
        +----> runtime / hardware / policies
        |                 |
        +-----------------+
                          v
        configuration / schema / safety / collection contracts
```

- `scripts/runtime/` owns app-agnostic ROS, driver, staged tracker, relay, and
  process lifecycle.
- `scripts/apps/` contains thin operator entrypoints.
- `galaxea_a1_runtime/apps/` implements Teleop, LingBot, and OpenPI
  orchestration. Shared EEF-policy state and transforms live directly under
  `apps/`; model-specific packages remain adapters.
- `models/` owns A1 model descriptors, contract parsing, registry values, and
  the thin composition of generic artifact and code-environment workflows.
  `inference/` owns the A1 inference transports.
- `runtime/` and `hardware/` adapt pure decisions to ROS, RealSense, serial, and
  process APIs.
- The pinned `external/embodied-ops` package owns the standard CLI presentation,
  collection interaction, reset-point contract, streaming leading-stillness
  trimming, task selection, evaluation progress, strict Operator
  Panel catalog and Web presentation, contract digests, verified external
  artifact/code-environment workflows, sample timing, normalized camera health,
  transactional artifact primitives, and shared LeRobot v3 validation/v2.1
  format conversion behind an optional extra. It defines no robot API and has
  no ROS dependency.
- The pinned `external/lerobot-robot-galaxea-a1` and
  `external/lerobot-teleoperator-galaxea-a1-so-leader` packages own only their
  LeRobot adapters. The Robot plugin depends on the lightweight protocol/client
  distribution released from `packages/galaxea-a1-runtime-protocol`; this
  Runtime owns the server, sessions, leases, watchdog, ROS, safety, and process
  composition.
- `configuration/`, schema, safety, and collection modules remain hardware-free.
- `lerobot/` owns direct LeRobotDataset recording, atomic episode commits, and
  deterministic derived packages, while `embodied-ops` supplies the shared
  LeRobot file-graph and format mechanics.
- `third_party/` contains pinned vendor snapshots, not A1-specific behavior.

Heavy dependencies are loaded only at hardware or model boundaries. Static
configuration validation and pure tests do not require ROS, cameras, serial
devices, Torch, or a model checkout.

`apps/lingbot/motion_recording.py` owns the per-rollout read-only motion journal
for LingBot and Diffusion2One. ROS subscriptions preserve measured/target/staged/
forwarded messages; the EEF command adapter's optional event sink adds the exact
IK seed, requested pose, and solution or rejection before staging a target.
The journal writes asynchronously, retains source clocks and URDF/config
snapshots, and is finalized alongside the existing video/log artifacts.
Recording errors are surfaced to the foreground bridge; telemetry never owns
a command publisher or alters a solved target.

`hardware/trac_ik.py` is the sole IK adapter. The native worker uses TRAC-IK
Distance, while `hardware/eef_ik.py` independently verifies URDF forward
kinematics. No alternative numerical solver or previous-target seed exists.

## Reusable workflow boundary

`embodied-ops` is deliberately an operator-workflow standard, not an
embodied-hardware abstraction. Its inputs are ordinary paths, identifiers,
timestamps, episode decisions, task IDs, declarative form catalogs, and narrow
adapter protocols. It standardizes CLI levels, task selection, Enter-to-Start/
Save collection behavior, Web layout and form structure, progress, locked
environment setup, complete artifact publication, and shared dataset-format
mechanics. It does not name joints, interpret actions, open devices, define a
robot schema/provenance policy, or execute policies.

This repository supplies the A1 semantics around those primitives: the
canonical observation/action schema, LeRobotDataset policy and provenance,
camera identities, reset behavior, task-catalog values, model contracts, ROS
ownership, and safety gates. Hardware interoperability uses LeRobot's existing `Robot`
and `Teleoperator` plugin contracts. The A1 wire schema and thin client are a
lightweight distribution in this repository; the server is Runtime-only.

## Configuration graph

`configs/system/a1.toml` is the physical root. Other tracked configs reference
it instead of copying its values:

```text
configs/system/a1.toml
  ├── configs/teleop/a1_so100.toml
  │     └── configs/poses/a1_so100_collection_start.toml
  │           └── configs/poses/a1_collection_start.toml
  ├── configs/datasets/<experiment>_derivatives.toml
  ├── configs/deployments/lingbot/<deployment>.toml
  │     ├── configs/inference/backends/lingbot_va.toml
  │     ├── configs/models/lingbot/<default-model>.toml
  │     └── configs/tasks/**/<catalog>/catalog.json
  ├── configs/runs/lingbot/<plan>.toml
  │     ├── configs/deployments/lingbot/<deployment>.toml
  │     └── configs/poses/a1_collection_start.toml
  └── configs/deployments/pi05/<deployment>.toml
        ├── configs/inference/backends/openpi_pi05.toml
        ├── configs/models/pi05/<model>.toml
        └── configs/tasks/**/<catalog>/catalog.json
```

Ownership is exclusive:

| Config | Owns |
| --- | --- |
| System | devices, ROS topics, cameras, physical limits, relay/startup safety, the A1 Robot service contract, and the Operator Panel, Viser, and Foxglove endpoints |
| Teleop | leader identity/mapping and collection behavior |
| Pose | reset targets and reset motion behavior |
| Dataset | source/output packaging and conversion policy |
| Inference backend | pinned code checkout, dependency lock, and engine behavior |
| Model descriptor and contract | immutable weight revision, full content manifest, and weight-specific tensor/action semantics |
| Task catalog | approved exact prompt strings, stable operator-facing task ids, and train/OOD provenance |
| Deployment | backend/model/task-catalog references, service lifecycle, execution, and run recording behavior |
| Run plan | ordered task ids, repetitions, and the shared tracked A1 reset pose |

A LingBot deployment names a registered default model so its configuration is
complete without command-line input. `--model` may replace only that model
reference with another strict descriptor registered for the same backend; it
never accepts an artifact path, mutable Hub label, or unregistered weights.
Every process in one run receives the resolved full model id, and durable run
metadata records its full source revision. Batch resume and export require that
exact model identity, so results from two checkpoints cannot fill each other's
slots.

Schemas require operator-owned behavioral keys and reject unknown ones.
Inference runs continuously after task selection; per-call/per-action manual
stepping is retired. LingBot-family serving is single-process; OpenPI uses its
pinned CUDA/seed contract. These are implementation facts, not selectable keys.
Implementation details (process names, cache layout, numerical roundoff and
transport buffers) have one named code owner. Disabled features accept only
`enabled = false`; their inactive parameters are not copied between deployments.
Attention rollout uses all actual transformer blocks and has no layer-list knob;
Diffusion2One advertises no attention-capture support.
TFP checkpoint identity is owned by `configs/models/tfp/`; model cadence and
horizon come from the loaded checkpoint, not redundant deployment fields. Python
apps load typed owners directly; shell exports contain only values needed for
process lifecycle. No app-specific config may mirror a physical value from the
System config.

A task registry has one `catalog.json` identity and one create-only
`prompts/<task-id>.json` record per prompt. Prompt records own their exact text,
stable id, train/OOD provenance, and deterministic display order. Registration
creates a new record atomically; it never rewrites the catalog or an existing
record. Top-level task catalogs are collection-facing and provide the workspace's
Task Name list and the default `just prompts` listing. Each choice binds an exact
prompt record to its collection ID. A web registration uses the Task Name as
the exact prompt and derives a stable collection ID from it. The web workspace
uses the shared create-only registry with OOD provenance.
A nested model-bound catalog may expose the strict
prompt subset and provenance of one checkpoint without reclassifying the
collection experiment's catalog; nested catalogs are not offered as collection
prompt suggestions. Shared model task definitions are under
`configs/tasks/model_contracts/`. Model-specific catalogs can live under their
backend's directory in `configs/tasks/`.

## Runtime composition

```text
LeRobot Robot plugin
  -> galaxea-a1-runtime-protocol client
  -> A1-specific gRPC over System-owned Unix socket
  -> Runtime-owned server/session/lease/watchdog
  -> ROS staged tracker -> locked relay -> host driver
```

The service process is the only owner of A1 ROS resources. `Describe` is static;
hardware attachment occurs only when a session opens. The first session attaches
read-only feedback and relay-status subscribers; it does not create command publishers
or require a `LOCKED` relay. One command session owns an opaque lease at a time. Only
that lease may attach the staged-command subscriber, target publishers, motion gate,
and hold timer, and it requires fresh feedback plus a fresh `LOCKED` relay before
attachment. Read-only observation sessions may coexist throughout.

Commands carry a contiguous sequence and monotonic timestamp. Successful commands
refresh the command-inactivity deadline; heartbeats refresh only session liveness.
Command failure, inactivity expiry, lease expiry, or command-session close disables
and releases command resources. Observation resources remain attached while observers
remain connected. Calibration and reset remain explicit Runtime workflows rather than
remote Robot capabilities. A failed command-resource release is process-fatal, so a
possibly stale publisher or timer can never coexist with a new owner. The socket is
published inside a current-user-owned `0700` directory with mode `0600`; existing paths
are never unlinked on startup. The relay's independent input-freshness and motor-status
gates remain authoritative.

Every managed motion path has four roles: an app publishes a named joint target,
the isolated jointTracker produces a staged driver command, the relay validates
it, and the A1 driver owns the hardware. EEF-policy apps first solve their
Cartesian target through the bounded, System-configured URDF IK adapter.
Exact topics and relay gates are defined in [Safety](SAFETY.md).

The relay starts locked. An app enables it only after its own inputs and the
shared runtime are ready. Repository-owned Docker containers, host process
groups, and tmux sessions are marked so emergency cleanup can stop them without
touching unrelated user processes. LingBot runs its bridge in the invoking
terminal and uses a marked host process group only for its background policy
server.

Each physical resource has one owner. The marked `a1-ros2-cameras` container
runs the official ROS 2 RealSense drivers and one `message_filters`
ApproximateTimeSynchronizer. System camera settings are translated into driver
parameters; D405 color uses `depth_module`, while D455 uses `rgb_camera`.
The drivers publish source-stamped images and camera metadata in the configured
ROS domain. Global-time mapping is enabled; this is software timestamp matching,
not cross-camera hardware exposure synchronization. Reliable image publishers
support raw MCAP capture, while the live synchronizer subscribes with sensor QoS.

The synchronizer rejects stale, future, repeated and backwards timestamps before
matching. Its bounded queue covers at most one configured freshness window. It
rejects expired matches and fails closed on a system clock step larger than the
pair tolerance. The paired cache is updated atomically. Source ROS timestamps
are retained separately from the mapped host-monotonic time used by live guards.

Camera Bridge protocol v3 exposes these already-synchronized BGR/depth pairs,
pair sequence numbers, source ROS timestamps and mapped monotonic timestamps
over a per-user local socket. This is the environment boundary for ROS 1 and
isolated model environments, not another driver or synchronizer.
Inference and collection attach as raw consumers; they never reopen a device or
take over the HTTP port. A separate latest-frame branch encodes the minimal Web
preview at its configured lower rate. Slow browsers or JPEG encoding may drop
preview frames but cannot queue work in, rewrite, or block the raw observation
contract. Web JPEGs are never fed back into policy, recording, or collection.

Collection, policy inference and video recording read the complete atomic pair.
The native ROS 2 observability node preserves each image's source stamp when
publishing observation previews. The A1 vendor driver, trackers, safety relay and
robot service remain ROS 1. An isolated Noble/Jazzy container composes upstream
`ros1_bridge` factories in the ROS 1-to-ROS 2 direction only. Its exact topic
plan contains measured state, TF, relay status and validated display mirrors;
it never creates ROS 1 publishers or bridges services. `ros2.domain_id` is the
single domain owner for cameras and observation services. Robot
state/action history is not yet interpolated to camera time; migrating camera
transport does not establish that stronger dataset contract. See
[ROS 2 migration](ROS2.md) for the implemented boundary and validation results.

Teleop observability runs alongside the execution runtime:

```text
ROS 1 state/status/command topics
  -> validating telemetry adapter -> one-way ROS 1 to ROS 2 bridge
  -> standard JointState, TF, and diagnostics
Camera Bridge IPC + private Operator Session
  -> native ROS 2 previews, diagnostics, and sanitized workflow heartbeat
Read-only ROS 2 telemetry
  -> Teleop Viser / scoped Foxglove WebSocket

Teleop Viser collection button
  -> current-user Unix Operator Session with exact run id and input revision
  -> embodied-ops one-shot input gate -> supervised collection child stdin
```

The Viser node subscribes to display data and resolves the System URDF and its
meshes from the mounted repository. It reorders joint feedback by configured
names and hides stale images and robot state. It uses the same Camera Bridge
owner as collection and serves its camera tiles from validated ROS 2 JPEGs.
The workspace embeds the loopback Viser model through the same browser endpoint.
The React and shadcn/ui frontend lives in `web/teleop`. Vite builds static assets
served by the workspace's aiohttp server. The browser reads the existing camera
and telemetry endpoints and submits workflow actions to the guarded HTTP API.
It tracks per-camera color metadata and named A1 feedback independently of the
paired preview. The Teleop owner reports successful SO-Leader reads through the
existing local process directory, off the control loop. The control view listens on the configured IPv4 address
for trusted-LAN access. Its buttons carry the run id and input revision of the
gate shown in the browser. The Operator Session checks both before forwarding
the declared action. Stop is scoped to that run.
Reset enters the collector's tracked staged-reset path.

The ROS 2 adapter publishes previews, diagnostics, and a sanitized workflow
heartbeat. The independent Foxglove bridge is read-only and uses System-derived
topic and asset grants. It denies service calls, parameters, client
publication, and client-advertised topics. The generated Foxglove layout is
published as **Galaxea A1 Operations** by the path-scoped workflow on `main`.

The A1 Runtime reuses one ROS master, one ROS 1 telemetry adapter, one one-way
bridge and one native observation node with independently managed viewer
containers. Teleop starts Viser automatically. The general camera workflow
continues to start Foxglove. Ordinary execution shutdown preserves cameras and
observability across runtime transitions. The camera stop workflow stops cameras
and Foxglove. The workspace stays available. Joint feedback appears when the owning
runtime supplies it. The GraspGenX application owns its existing Viser viewers.

The managed host service owns a single Operator Session over a Unix socket.
The password-protected workspace renders its controls on the same browser
surface and passes validated workflow requests to that session. Its standalone
A1 feedback workflow starts and owns a managed driver until stopped. It
subscribes to the same display feedback as collection. Managed driver startup
holds a host lock while checking for another running driver and creating its
container. The
repository-independent `embodied_ops.operator_panel` package in the pinned
`external/embodied-ops` repository owns the versioned catalog schema,
subprocess supervision, and a small child presentation protocol for input
readiness and typed progress. Child events and workflow-status snapshots have
independent versioned envelopes; each workflow run has a stable UUID, monotonic
status and input-gate revisions, semantic input phase/detail, explicit lifecycle
state, and UTC start/finish timestamps. Malformed, stale, replayed, cross-run,
or undeclared events are rejected rather than silently changing available input.
The shared terminal reader binds each input to the displayed run and input-gate
revision, flushes buffered input on phase changes, and consumes at most one
command per gate. The A1 collection follower supplies its existing action bindings
and routes terminal input through the same guarded process/session API as Viser.
Its minimal adapter owns only catalog values and workflow launch contracts;
camera health and repository-maintenance providers are independent optional
capabilities. Progress is display-only, retained by stable id as latest state,
and excluded from durable logs. The generic core has no Galaxea, ROS, camera,
model, topic, or tracked-config imports. The A1 adapter under
`galaxea_a1_runtime/apps/operator_panel/` deliberately enables only camera
health and validated runtime workflows. Repository configuration and Prompt
maintenance use the unified A1 CLI instead of Web mutation endpoints.

The A1-only reset entrypoint is self-contained: its thin app lifecycle wrapper
validates the System and pose before starting the app-agnostic joint runtime,
runs the shared staged reset implementation, and stops its owned ROS services
on every exit path. The Web panel and unified CLI use this same command.

One exclusive subprocess owner runs a workflow. Interactive buttons remain
locked until the child explicitly announces its next accepted input set; one
decision consumes that announcement, preventing Web clicks from being queued
through a later safety gate. The page embeds Camera Web MJPEG streams,
while Camera Web remains a read-only service with no control routes. Per-camera
preview rate, frame age, freshness, and errors are read from Camera Web's existing
health endpoint through the A1 adapter; the generic panel neither opens cameras nor
redefines camera-health thresholds.

Every submitted workflow value is revalidated against its declared form
immediately before reaching the adapter: unknown keys, missing required fields,
wrong JSON types, and unavailable select options fail closed.
The panel launches each workflow through an ownership supervisor. If the panel
process disappears, the supervisor interrupts the workflow process group and
escalates only that owned group after bounded grace periods, preventing an
orphaned hardware workflow from outliving its control plane.

LingBot shares the Camera Bridge's atomic raw AgentView/wrist pair with one
asynchronous H.264 run recorder; neither component opens another camera handle.
One run identity owns hidden video and log staging paths before model or hardware
startup. The recorder encodes both camera streams at one output cadence, records
the source sequence/timestamp/skew for every output frame, and publishes the two
MP4s, timeline, and camera sidecar in one atomic directory rename. The lifecycle
finalizer then adds the scene note, prompt/configuration/Git metadata and that
run's foreground and policy-server logs. Video filenames are portable
compositions of scene note, exact input prompt, start date, and camera name. A
startup or encoder failure still publishes its metadata and logs without
exposing a partial camera pair as complete. An unhandled typed IK or workspace
target rejection records `safety_stopped`; batch resume validates both videos, the
timeline/sidecar, exact scene/plan slot, and durable operator count/discard
decision before treating it as finished.

Finite absolute policy XYZ targets are capped to the System `xyz_min..xyz_max`
workspace after episode-relative composition and before IK. This is the fixed
execution behavior. The transform leaves observed feedback unchanged; LingBot
writes capped commands back to its episode-relative KV state. Non-finite values,
invalid orientation/gripper, IK failures and relay faults still reject execution.
Offline raw-action metrics report original prediction workspace violations.

The ROS-free LingBot run loop owns the deployment's bounded IK replan counter.
A typed rejection can call the executor's current-joint hold, reset the model,
and reanchor the episode before a new first chunk. Partial rejected chunks
never enter KV synchronization. The bridge retains its current run identity,
prompt and video recording throughout recovery. Other exceptions propagate
to normal fail-closed teardown. Model-call limits include replans.

The local LingBot server adapter can reconstruct a bounded cache-aware,
multi-layer WAM diagnostic on an explicit audit request. It captures all 30
self-attention layers at both the trailing video `t=0` cache commit whose
predicted KV is actually consumed by action inference and the final
scheduler-consumed action denoise. It does not use the trailing action
cache-only call as the returned action's source. Each layer performs the
full-key softmax and retains only the current-query transition and selected
visual-key blocks. Residual rollout exposes action-to-predicted-future,
predicted-future-to-each-actual-history latent anchor, and direct
action-to-each-actual-history latent anchor maps. It also composes the first
two rollouts to report an action-via-predicted-future-to-history diagnostic.
The adapter uses the model-owned temporal scale both to align cached actual
latents to raw observation anchors 0/4 and to align its four generated latent
frames to RGB anchors 0/4/8/12 of the 13-frame decode. It undoes the VAE's
front/wrist width packing for both pixels and tokens, and writes every 8×8 map
over its corresponding actual or predicted image. Action maps average only the
queries for frames the runtime will execute. Text cross-attention, MLP/gating
paths, cached-action paths, and cross-layer paths through other unselected
cache groups remain omitted, so these maps are association diagnostics rather
than causal attribution. Normal inference requests do not pay the
reconstruction or VAE decode cost.

The LingBot batch exporter derives only from those finalized recording roots.
It requires one unambiguous valid run for every tracked plan slot, then writes a
manifest and the selected videos/timeline/sidecar/metadata/logs to a hidden tar staging path
under `outputs/exports/lingbot/` before atomically publishing the completed tar.
Discarded, undecided, incomplete, and duplicate-valid results cannot enter an
export implicitly.

## Teleop and observation contract

The first-party `GalaxeaA1SOLeader` plugin exposes six arm axes,
`joint0..joint5`, plus an independent `gripper`. Leader joint motion is mapped
relative to both startup poses using the tracked signs and limits; unknown
layouts fail instead of being sorted heuristically. The plugin reports truthful
leader units; pair-specific degree-to-radian, gripper, sign, scale, bias, and
limit mapping is a LeRobot processor derived from this repository's tracked
Teleop and System configs. The processor accumulates shortest-path degree deltas
so a Feetech `4095 <-> 0` encoder crossing remains continuous, then rejects any
processed per-frame joint step beyond the tracked bridge threshold before the
Robot can submit it to the Runtime.

The production Teleop bridge is the pair composition root. It constructs the
auto-discovered Teleoperator and Robot plugins, then applies LeRobot's
teleoperator-action and robot-action processor ordering. The first processed
action is the exact current A1 joint pose and current normalized gripper state,
even when configured bias or the leader gripper differs. Only the second frame
begins relative mapping and rate checks. The Robot sends the hold through the
lightweight protocol client. The A1 Runtime service alone attaches to ROS and
requests the relay. The previous in-app joint mapping and ROS publishers are not
retained as a second control path. Generic LeRobot 0.6 CLI entrypoints use
identity processors and are not valid for this degree-to-radian hardware pair.

The Robot plugin intentionally exposes the control observation required by the
pair (six measured joints and gripper), rather than making joint Teleop depend
on EEF tracking or cameras. Formal collection is a Runtime composition because
it also observes the command actually sent, EEF feedback, and the sole-owner
Camera Bridge. Both paths consume the same canonical feature-name/schema
module; neither duplicates a physical owner or command publisher.

The default collection contract contains:

- configured AgentView and wrist RGB observations, plus optional aligned depth;
- EEF pose, six named A1 joints, and continuous gripper state;
- six absolute joint targets and continuous gripper action;
- original ROS source/receive timestamps and per-episode alignment provenance;
- configuration, topic, camera, and control-path metadata.

Application gripper state and action are continuous normalized `0..1`. The
leader input maps to that interval, which maps exactly once to the System-owned
physical A1 stroke. LingBot's model contract owns a gripper-only latent
projection: values inside the tracked training envelope are projected to the
quantile interval before de-normalization, while non-finite or farther-out
outputs are rejected. The System-owned normalized endpoint tolerance then
absorbs only quantile arithmetic roundoff before the physical mapping;
material protocol-level overshoot remains invalid. `/gripper_stroke_host` is
the only gripper feedback source.

LingBot-family deployments own `[execution.gripper_binary]`. Disabled mode
contains only `enabled = false`. Enabled mode requires a finite normalized
`threshold` strictly between 0 and 1. After normal action validation, the bridge
maps gripper values above the threshold to 1 (open), and all others to 0
(closed). System stroke limits still own the single physical conversion.
The motion journal preserves raw model output alongside the transformed target;
observed-history KV replay receives the executed binary gripper target.
The first, unexecuted conditioning frame retains its original model values.
Reset holds and IK subgoals retain their existing gripper behavior. The server
contract includes this execution setting to reject mismatched sessions.

The raw consumer applies the configured camera crop before recording or policy
input. The minimal Web preview shows both full unoverlaid images. A valid
observation requires fresh frames whose monotonic-time skew remains within the
System limit.

## Episode and dataset commit

Formal collection records authoritative rosbag2 MCAP episodes under
`data/recordings/EXPERIMENT/BAG_ID/`. A manifest preserves the exact task,
configuration hashes/snapshots, operator boundaries and disposition. The
read-only standard observation bridge includes named joint targets; recording
never owns control publishers. Discard and failure preserve the raw episode.
Finalized saves carry a durable automatic export request. The workspace runs
an independent hardware-free exporter while idle. The collector and exporter
hold an exclusive shared-data lock, and interrupted exports can resume from
the manifest. A completed source timing sidecar makes retries idempotent
even when publication precedes writing the export result.

After Save, a network-isolated Jazzy reader decodes the original messages.
The ROS-free alignment layer constructs an integer-nanosecond grid at collection
FPS, selects bounded synchronized camera pairs, interpolates state (SLERP for
quaternions) and holds the most recent valid command. It never compresses missing
frames out of the time axis. Repeated image selection is recorded explicitly.
Leading stillness removes only a prefix. All raw frames remain in the bag.
Offline slices retain the full raw bag identity and record their selected
half-open bounds separately. Slices have their own integer time grid and select
images from within those bounds. State interpolation and causal commands can
use bounded samples at the edges. Only nonoverlapping intervals of the same raw
bag can be included in a single dataset.

The converter writes `galaxea_a1_lerobot_dataset_v3_v3` under
`data/datasets/EXPERIMENT/` with capture contract `rosbag2_mcap_aligned_v1`.
The standard LeRobot feature contract remains usable by existing readers:

```text
observation.state = [EEF xyz+xyzw, joint_1_rad..joint_6_rad,
                     gripper_normalized]
action            = [joint_1_rad..joint_6_rad, gripper_normalized]
observation.images.front
observation.images.wrist
observation.images.front_depth       optional, uint16 millimeters
task                              standard LeRobot per-frame task
```

`meta/galaxea_a1.json` adds the tracked config identity, ordered task list,
topic/control path,
camera sources and crop, feature semantics, freshness limits, and gripper
mapping. It supplements rather than forks LeRobot's `info.json`, tasks, episode
metadata, stats, Parquet, and image/video layout.

Every derived episode includes `meta/timing/episode-NNNNNN.parquet` and a
matching JSON source record. Integer source/receive clocks, message indices,
interpolation endpoints, command hold times and camera reuse remain separate
from LeRobot's nominal relative `timestamp`. A zero source stamp is retained;
robot receive-time fallback is explicitly flagged, while unstamped cameras are
rejected. Clock basis changes and reversals fail conversion across the full raw
stream. Source/receive freshness is checked for samples whose effective time is
within one configured freshness window of the operator recording interval,
including boundary interpolation/hold candidates. More distant preparation or
teardown messages cannot supply output frames and their delivery latency does
not reject an otherwise valid episode. Every selected sample still passes the
existing freshness and gap checks. This does not certify hardware exposure or
sampling clocks.

An export lock serializes dataset appends. Duplicate source bag IDs are rejected.
The source record includes raw-file hashes, configuration snapshots and capture
boundaries, allowing validation without requiring an absolute raw path to exist
on the reader's machine. `dataset-doctor` validates timing row counts, contiguous
grids and causal command provenance. Old datasets without the new capture
contract remain readable; collection preflight rejects contract mixing.

Each export writes into a hidden sibling snapshot of the complete dataset.
Existing immutable `data/`, `videos/`, and `images/` payloads are hard-linked;
the sibling transaction fails clearly if its filesystem cannot preserve those
links instead of silently copying the complete dataset. Mutable metadata is
copied. LeRobot resume starts new payload files, finalizes the new episode, then
the runtime validates format, robot type, FPS, the exact feature contract,
experiment/task identities, and frame/episode counts before an atomic directory
replacement. Failure or discard preserves the previous complete dataset.
Rejected saves reuse the episode index, and crash leftovers block the next run
for inspection.

One experiment is one LeRobot dataset and may contain episodes from multiple
exact prompts. Standard `task_index`, `meta/tasks.parquet`, per-frame task, and
per-episode task metadata preserve the mapping. Starting collection again with
the same experiment and a new prompt appends that prompt and its episodes to the
same atomic dataset; it does not require a new experiment identity.

Canonical image storage is always video and is therefore not an operator
configuration option. Before ROS or cameras start, dataset preflight validates
the task table, contiguous episode graph, Parquet row counts and schemas, and
every referenced data/video payload. `just dataset-doctor EXPERIMENT` exposes
the same hardware-free validation explicitly. Shared LeRobot graph traversal,
path safety, Parquet accounting, v2.1 episode layout, and video slicing come
from `embodied-ops[lerobot-dataset]`; this Runtime supplies the A1 feature,
task, provenance, derivation, and publication constraints.

After services, bridge, ROS state, and cameras are ready, the collector invokes
the tracked A1 and leader reset lifecycle before the first episode gate. During
each episode, fresh validated samples pass through the shared bounded streaming
trimmer. A1-owned radian and normalized-gripper thresholds decide when sustained
motion begins; only the configured preroll and subsequent frames enter the
LeRobot transaction. This keeps canonical metadata, statistics, Parquet rows,
and videos consistent without a post-export rewrite. Recorded action continuity
is retained for offline curation instead of automatically discarding an
operator-saved episode; the live bridge still rejects unsafe command jumps before
publication.

This canonical dataset intentionally stores the richest model-agnostic A1
observation and the command actually sent by Teleop. A training adapter can
select channels without rewriting the recording. An EEF-action or old-version
package is an explicit derivative because it changes action semantics or file
format; it is not part of collection.

The direct-derivation pipeline accepts only a validated canonical dataset as
its source. It can produce Joint v2.1, EEF v3.0, and EEF v2.1. Each output starts
from the canonical source; Joint v2.1 exports directly, while EEF v2.1 uses a
disposable EEF v3 workspace rather than another final derivative. Source
identity comes from
`meta/galaxea_a1.json`, while output paths, repository IDs, overwrite policy,
and kinematics remain in one tracked Dataset config.
The derivative namespaces the immutable recording provenance as
`meta/source_galaxea_a1.json`; it never leaves a stale direct-dataset manifest
claiming to describe the rewritten action representation.

Raw v3 is not a supported source or intermediate. Historical files under
`data/raw/` may remain locally, but runtime and dataset tooling do not consume
them. No final derivative is used as the source of another final derivative.

Published metadata is machine-independent: provenance uses logical dataset IDs,
and external assets use portable names plus content hashes, never host absolute
paths. Model-specific channel selection, normalization rules, and checkpoint
assumptions remain in deployment or training configs, not dataset names or
manifests.

## Deployment

Diffusion2One's released Galaxea A1 Distill-WAM student uses the shared LingBot
EEF bridge, episode-relative transforms, observed-history KV replay, and guarded
IK execution. Its own backend pins the `galaxea-a1` source revision and isolated
Python environment. The reviewed student uses one Euler video step and one
Euler action step, both without classifier-free guidance. It does not use the
upstream repository's unrelated non-diffusion action head or consistency sampler.

The student transformer and its release metadata are one immutable artifact
under the Hub's `galaxea-a1/` prefix. A separate immutable foundation descriptor
owns only the shared VAE, text encoder, and tokenizer from LingBot VA base.
Loaders open those components directly from their respective validated roots;
the service handshake covers both manifests and revisions. The release's
normalization, EEF semantics, URDF identity, camera geometry, and gripper mapping
must match the A1 contract before inference. The MoT attention layout is distinct;
the adapter explicitly rejects attention-capture requests until that diagnostic
has its own verified implementation.

The released A1 teacher has a separate `diffusion2one_teacher` backend identity
using the same Diffusion2One adapter, checkout, environment, and foundation
components. Its model contract requires the `galaxea-a1-teacher/` release prefix;
the student requires `galaxea-a1/`. The teacher backend owns multi-step diffusion
and video classifier-free guidance; the student's single-step/no-guidance gate
remains enforced. Both use the Euler video/action algorithm. Their handshake
distinguishes teacher/student architecture, sampling settings, and immutable
model manifests. The teacher's registered deployment enables guarded action
execution for `run` and `batch`; its default CLI entrypoint starts only the
model server.

Diffusion2One shares LingBot's exclusive managed policy-server lifecycle. This
is still a host-managed service: the standard supervisor checks and launches the
local backend, and does not yet manage a remote inference host.

LingBot and OpenPI pi0.5 predict EEF targets through a shared first-party IK
adapter and the staged joint runtime.
TRAC-IK Distance receives the intersection of System absolute joint limits and
the displacement interval around fresh feedback. Runtime independently verifies
FK and endpoint limits, then rechecks fresh feedback before staging the target.
The bounds constrain numerical search, not trajectory speed or collision clearance.
A rejected endpoint follows the deployment's bounded replan policy.

The native C++ adapter is built against the runtime image's installed library.
`just trac-ik-setup` records source/binary SHA-256, image identity and library
version. Cache location and worker protocol parameters are implementation-owned.
Each solver owns one network-disabled, read-only worker container with no robot
or camera devices. Shutdown closes it; the managed-container fallback also owns
it. No worker failure silently switches numerical implementations. Independent
KDL/Runtime FK and Cartesian norm checks remain mandatory. Recordings include
solve time and the build receipt. Static configuration parsing is independent
of this local artifact; launch preflight and solver construction verify it.

Both reuse the System camera, gripper, topic, and safety contracts and refuse
startup until their deployment is explicitly marked ready. Execution remains
independently owned in each deployment config. The reviewed fruit-placement
deployments are live-enabled. Before any model, ROS, camera, or hardware process
starts, the operator must select one prompt from their shared tracked task
catalog. The selected session then begins inference and executes the configured
actions without additional prompts. Each checkpoint's episode-relative
quaternion is always composed onto the episode origin and preserved through IK;
there is no translation-only orientation mode. Each deployment exclusively owns
its rollout cadence under `[execution]`; cadence is an operator-reviewed runtime
choice, not a System safety setting. LingBot renders compact run progress on one
terminal line in a CLI and as typed progress in the Operator Panel. Each
deployment has a finite model-call budget sized to cover the
longest episode in the training data; reaching that budget or stopping the
bridge finalizes any owned recording, locks the relay, and tears down the
runtime.

This checkout does not train models. Reviewed weights produced or downloaded
elsewhere are registered through the local model registry described in
[`models/README.md`](../models/README.md).

Multi-model families register through a tracked release plan
(`configs/releases/*.toml`) that pins one Hub revision and lists each model
with its release folder, checkpoint step, runtime class, and task catalog.
Registration proves every folder against the revision's tree metadata, hashes
verified local content once, publishes the immutable artifact by atomic rename,
and generates the descriptor, manifest, contract, and deployment as create-only
configuration; generated files are validated after writing and are never
replaced. The resulting deployments are selected through the inference target
list, which resolves one tracked model and prompt set and hands off to the same
guarded runtime.

Managed model inference is a host-side GPU service separated from the ROS
bridge. Configuration is composed from five exclusive owners:

```text
System + inference backend + immutable model + task catalog + deployment
```

Each supervisor exposes only the repository runtime source and the pinned,
dependency-free `embodied-ops` source used by its typed task-catalog contract to
the isolated backend interpreter; it never leaks the main virtual environment
into a model environment. LingBot uses Python 3.12 and
OpenPI uses its pinned Python 3.11 environment, so the shared runtime import
surface remains Python 3.11-parseable even though the main runtime environment
is formally Python 3.12. Repository-owned ROS containers likewise receive only
the runtime source through their fixed container `PYTHONPATH`. The backend
source path is one rendered lifecycle contract shared by the LingBot and OpenPI
supervisors; model environments do not install or own a second version of
`embodied-ops`.

The backend pins source code and its dependency lock. The model descriptor pins
one Hugging Face commit, checkpoint step, artifact format, complete file
manifest, and model-specific contract. Its local directory is derived as
`models/artifacts/<model-id>/<revision>/`; no mutable `latest` alias or
hand-maintained weight path exists. Downloads are validated in a hidden sibling
and exposed by atomic rename only after the exact file set, byte sizes, and
SHA-256 digests pass. The task catalog owns the approved runtime prompt set and
explicitly records whether each prompt is from training or OOD evaluation; the
deployment owns only its catalog reference, service lifecycle, and execution
choices. Runtime input selects a tracked task id and cannot introduce an
unregistered prompt. CLI registration atomically creates and validates the new
JSON record before it becomes selectable; it cannot alter the prompt bound to a
run after startup.

LingBot training summaries normally bind the training code repository and full
revision. For older published artifacts that omit both fields, setup and verify
accept the artifact only when its embedded inference configuration is
byte-identical to the configuration in the pinned backend checkout. A summary
from an explicitly dirty training worktree must instead retain the matching
repository, a full starting revision, the dirty-worktree marker, and the claim
that its exact training files are included; its embedded inference configuration
must still be byte-identical to the pinned backend. These fallback paths prove
inference compatibility, not a clean reproducible training revision, and are
reported explicitly during validation.

At connection time both LingBot and pi0.5 bridges validate a canonical digest
covering code, model, task catalog, camera, state/action, normalization, and
engine contracts before accepting actions. Their shared pure EEF adapter owns episode-relative
pose composition, gripper conversion, review, and explicit bounds validation.
Their shared ROS-free execution coordinator enforces a staged current-joint hold
before relay enable, gripper publication only after `ACTIVE`, and fail-closed
cleanup; model bridges only supply rollout
behavior. The IK adapter reads the same URDF as the runtime, uses named System
joint limits, and rejects non-convergence or excessive joint deltas. Model
services reuse the app-agnostic tmux health/exit supervisor. Each live bridge
can publish only staged named-joint/gripper targets; the isolated jointTracker
and locked relay remain the sole path toward host motor commands.

## Artifact roots

| Root | Contents |
| --- | --- |
| `data/` | canonical LeRobot datasets, derivatives, exports, and quarantined legacy data |
| `outputs/` | durable diagnostics, logs, evaluations, and run results |
| `models/` | immutable, content-verified deployment artifacts |
| `external/` | three pinned first-party SDK/plugin submodules plus ignored machine-local external checkouts |
| `.cache/` | reproducible disposable caches only |
| `/tmp` | PID files, sockets, and process-lifecycle state |

There is no local training-output root. First-party code must not create
`train_out/`, `outputs/train/`, `artifacts/`, `video_exports/`, or nested
`scripts/**/outputs/` directories.

## Deliberate limits

- No standard MoveIt `move_group` path is provided.
- No legacy Raw v3 migration is provided. New collection originals are ROS 2 MCAP bags.
- No deployment is enabled until its checkpoint contract is registered and
  reviewed.


The LingBot bridge owns optional chunk-end settling under `execution.settle`.
It gates final KV history-image capture on either a fixed hold duration or
measured joint/gripper stillness, with fresh feedback and relay health checks,
and obtains both images after that gate through PolicyCameraSession's timestamp
lower bound. Earlier history and requested-action encoding retain their order
and shape. This is deployment cadence, not an IK change or arrival guarantee;
failures use normal fail-closed rollout cleanup.
Diffusion2One Student and FlashWAM deployments and their release template keep
the optional chunk-end wait disabled for normal inference. Debugging can enable
fixed mode with a 0.5-second minimum hold and a 2-second timeout covering the hold
and fresh camera capture. Camera-pair retries remain independent of this switch.
Teacher deployments retain measured
mode and their existing settings. Disabled mode has no inactive tuning fields;
fixed mode has no measured-stillness thresholds. The service contract records
the wait mode and values so incompatible sessions cannot be reused.

`observations.wait_timeout_s` owns the bounded retry budget for unavailable
camera pairs in the LingBot bridge. The same capture path is used before
inference, between actions, and after settling. Transient absence retains the
last guarded target and checks fresh feedback, joint limits, and relay health;
the chunk and its KV commit pause until a valid pair arrives. System freshness
and skew gates are unchanged, and transport/reader faults remain immediate
errors. Settled capture also respects the original settle deadline. The timeout
is explicit in deployments and the service handshake, with recovery events in
the motion journal; no stale-frame substitution or camera restart is attempted.

Subgoal arrival uses deployment-owned position/orientation tolerances separately
from System numerical IK precision, while deployment-owned minimum
translation/rotation progress independently rejects numerical holds and movement
away from the original goal. The bridge checks progress on the solved FK endpoint
before publishing and again on fresh measured feedback before resetting history.

IK subgoal recovery keeps its original absolute goal across a deployment-bounded
number of feedback-confirmed steps (`execution.ik_subgoal.max_steps`). Model
reset/reanchoring occurs after recovery, not between those steps. Every recovery
reset consumes the consecutive replan allowance; only normal chunk completion
with cache synchronization replenishes it. Goal arrival and minimum progress
remain independent of System numerical IK tolerance.

LingBot numerical retries are bounded by `execution.ik_solve_max_attempts`.
They retain the same policy target and cache, with a fresh hold after the first
rejection. Only exhausted typed rejections enter subgoal/model recovery; runtime
and feedback faults propagate directly to teardown.

The TRAC-IK adapter records native candidate/norm-rejection counts. Consecutive
same-target norm-only failures diversify the per-axis search envelope inside the
existing per-attempt timeout; the first attempt, successes, and changed targets
use the full envelope. Independent norm/limit/FK acceptance remains unchanged.

## Conversational geometric picking

`apps/graspgenx/pick_service.py` owns the local single-worker queue;
`pick_protocol.py` binds chat-agent selections to the exact captured image and
request. `pick_worker.py` composes existing camera capture, target preparation,
GraspGenX inference and guarded execution. `pick_geometry.py` owns frame
composition, sampled geometry screening and IK candidate selection;
`pick_motion.py` adapts measured joints to the existing reset/relay control path.
The resident queue creates no ROS publishers. Only its active worker owns motion,
and each job stops its runtime on completion or failure. `pick_config.py` is the
strict `grasp-pick` repository document kind. The read-only point-cloud viewer
may display the latest job and candidate; that status file grants no commands.

### Grasp demo adapter

`apps/graspgenx/demo_web.py` supplies the A1 demo catalog and assets to the
shared supervised Operator Panel server. `demo_frontend.py` owns the structured
Codex intent/vision calls and the lifetime of one serialized pick/reset request.
`pick_service.py` owns job serialization and worker cancellation; robot planning
and staged motion remain in the existing GraspGenX app. The demo configuration
is `configs/graspgenx/web/demo.toml`; camera and motion values stay in their
existing System/pick configuration owners.
