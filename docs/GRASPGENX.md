# GraspGenX snapshot preview and calibration review

This workflow runs geometric grasp inference on a saved RGB-D scene. It has no
ROS imports, command publishers, robot session, or execution option. It is an
offline experiment, separate from the registered live policy deployments.

The app lives in `galaxea_a1_runtime/apps/graspgenx/`. The model runs in
`external/graspgenx/.venv`; the main runtime environment is unchanged. Setup
receipts, dependency locks and logs are under `outputs/graspgenx/setup/`.

## Installed source and artifacts

- Source: `NVlabs/GraspGenX`, commit
  `b9429097728cb1c430dd78b92edf17ba318aad03`, in `external/graspgenx/`.
- Model: `adithyamurali/GraspGenXModel`, revision
  `7c834043c11a11417e31d6d5ea9355801e40a2c1`, under
  `models/artifacts/graspgenx/`. Generator and discriminator files are verified
  against the upstream LFS SHA-256 values before atomic publication. Local
  artifact manifests also record every downloaded file's size and SHA-256.
- Gripper assets: `adithyamurali/gripper_descriptions`, revision
  `19a03c00d19aeaf052d0f6801f0041982d676e8a`, under
  `external/graspgenx-grippers/`. The selected asset sets are `galaxea_g1` and
  `robotiq_2f_85`.
- The inference environment uses Python 3.12, PyTorch 2.7.1+cu128 and torchvision
  0.22.1+cu128 for the RTX 5090. It retains the model's NumPy 1.26.4 and
  huggingface-hub 0.25.2 constraints. The upstream `torch<2.7` constraint is
  replaced in the separate inference requirements, without editing upstream.
- Training/simulation-only `scene-synthesizer`, `urdfpy`, `pyrender` and
  `PyOpenGL` are excluded. Their legacy dependency constraints conflict with
  each other or modern Python. The released PTv3 model and Viser preview do not
  use them. Optional renderer/PointNet++ import warnings do not indicate that
  the released PTv3 model failed.

The final environment lock is
`outputs/graspgenx/setup/inference.requirements.lock`. To install it into an
already-created isolated environment:

```bash
uv pip install --python external/graspgenx/.venv/bin/python \
  --torch-backend cu128 \
  -r outputs/graspgenx/setup/inference.requirements.lock
uv pip check --python external/graspgenx/.venv/bin/python
```

## Prepare the selected object

`prepare` consumes the diagnostic `capture.npz` and `report.json` pair. The
snapshot must contain full-resolution RGB, depth aligned to color in meters,
and color intrinsics with their distortion model. It never opens a camera.
The box is an explicit selection in the original RGB image, before any policy
crop. GrabCut refines that selection; it is not a semantic object detector.

```bash
.venv/bin/python -m galaxea_a1_runtime.apps.graspgenx.prepare \
  --capture outputs/camera_diagnostics/agentview_20261105_202621 \
  --box 510 253 48 42 --target hamburger \
  --output outputs/graspgenx/hamburger_scene_new
```

Alternatively, supply `--mask /path/to/reviewed_binary_mask.png` instead of
`--box`. Masks must contain only 0 and 255 at the original RGB dimensions. The
reviewed hamburger scene excludes the red plate; its mask and annotation receipt
are retained under `outputs/graspgenx/hamburger_scene/`.

Inspect `segmentation.png` before inference. `scene.npz` retains the full
observed scene and a separate target mask. SDK deprojection honors the actual
intrinsics/distortion and preserves meters in the color optical frame:
X right, Y down, Z forward. No robot-base transform is invented.

## Infer and view

Use a fresh output directory per run; existing results are never overwritten.
The example uses the upstream Galaxea reference gripper. Its equivalence to
the physical A1 fingers and TCP is **unverified**.

```bash
PYTHONPATH="$PWD:$PWD/external/graspgenx" \
external/graspgenx/.venv/bin/python \
  -m galaxea_a1_runtime.apps.graspgenx.preview \
  --scene outputs/graspgenx/hamburger_scene_reviewed \
  --checkpoint-root models/artifacts/graspgenx/7c834043c11a11417e31d6d5ea9355801e40a2c1 \
  --gripper-assets external/graspgenx-grippers/19a03c00d19aeaf052d0f6801f0041982d676e8a \
  --gripper galaxea_g1 --num-grasps 200 --topk 20 \
  --collision-distance-m 0.005 --collision-samples 2000 --seed 0 \
  --output outputs/graspgenx/hamburger_preview_new \
  --serve --host 127.0.0.1 --port 8080
```

The app saves all candidate transforms, model scores, observed-surface
collision flags, sampled gripper surface points and displayed indices to
`grasps.npz`, plus timing/limitations in `report.json` and a static
`preview.png`. Open the printed Viser URL to rotate the scene and select
individual candidates. Ctrl-C stops the preview. Omit `--serve`, `--host` and
`--port` for a bounded file-only run.

Inference uses the diffusion branch. The GraspMoE OBB branch assumes a world-Z
direction that has not been calibrated for these camera-frame points.
Collision screening uses the upstream sampled-surface distance criterion,
implemented with a CPU nearest-neighbor tree against all observed non-target
points. It does not check hidden geometry, arm collisions or approach paths.
Scores are model outputs, not measured grasp-success probabilities.

## Reopen the saved result webpage

The lightweight viewer reads existing results without loading model weights or
opening cameras. Its Chinese controls provide a whole-scene view, target focus,
background/highlight/gripper toggles, point size, candidate selection, and the
original RGB/segmentation images. The data is a snapshot, not a live stream.

```bash
PYTHONPATH="$PWD:$PWD/external/graspgenx" \
external/graspgenx/.venv/bin/python \
  -m galaxea_a1_runtime.apps.graspgenx.view \
  --result outputs/graspgenx/hamburger_preview_20261105_205120 \
  --host 0.0.0.0 --port 8080
```

The running instance is owned by tmux session `a1-graspgenx-preview`. Inspect
it with `tmux attach -t a1-graspgenx-preview`; stop it with
`tmux send-keys -t a1-graspgenx-preview C-c`. Do not start a second listener on
the same port. The saved launch command is
`outputs/graspgenx/launch_viewer.sh`. The listener is for the local machine or
trusted LAN; it has no authentication and no robot controls.

The initial hamburger run generated 200 candidates; 10 passed the 5 mm
observed-surface distance filter using 2,000 gripper surface samples. Inference
took approximately 0.315 seconds on the RTX 5090. These are snapshot-specific
results, not robot grasp-success measurements.

Before live execution, establish camera-to-base calibration, physical gripper
geometry/TCP correspondence and collision-aware approach planning, then add a
registered runtime adapter through the existing guarded IK/tracker/relay path.
This preview provides none of those motion capabilities.

## Calibration and A1 offline IK integration

`calibration.py` fits measured 3D point correspondences; `robot_plan.py` converts
one calibrated candidate to A1 `arm_seg6` targets and invokes the existing
TRAC-IK worker in its isolated, device-free container. Neither command starts
the driver, attaches a command publisher, enables the relay, or executes a
grasp. Passing offline IK is not permission or sufficient evidence for motion.
The LAN snapshot viewer remains read-only.

AgentView is a fixed camera: its camera-to-base transform is the **eye-to-hand**
calibration result. This is not an additional calibration on top of a second
AgentView hand-eye calibration. A wrist-camera-to-tool transform is needed only
if wrist imagery is used for metric grasp guidance. Camera intrinsics and the
RealSense depth-to-color extrinsics are different quantities and do not locate
the camera relative to the arm.

The upstream asset is `galaxea_g1`. Galaxea documents G1 as an A1 end-effector,
but the asset name alone does not establish the physical finger variant or its
mounting transform. An exact matching URDF/CAD can supply the fixed tool
transform, followed by physical verification; a separate empirical TCP
calibration is not always necessary. Changed fingers, spacers or mounting
orientation require corresponding geometry and transform updates.

Inventory the saved candidate frames and exact geometry/URDF hashes:

```bash
.venv/bin/python -m galaxea_a1_runtime.apps.graspgenx.robot_plan inspect \
  --system configs/system/a1.toml \
  --result outputs/graspgenx/hamburger_preview_20261105_205120 \
  --output outputs/graspgenx/new_robot_inventory.json
```

### Point-correspondence measurement artifact

This implemented solver consumes a JSON measurement record with exactly:

- `schema_version`: 1; `units`: `m`; `camera_frame`: `agentview_color_optical`.
- `camera_serial` and `base_link`: match the System camera and IK base.
- `setup_id`, `measured_by`, `measured_at`: installation identity, measurement
  provenance, and ISO timestamp with timezone. Moving the camera or arm base
  invalidates the physical setup even if a file still validates numerically.
- `fit_camera_points_m`, `fit_base_points_m`: matching Nx3 points of the same
  physical locations, at least six distributed across three dimensions.
- `check_camera_points_m`, `check_base_points_m`: at least three independent,
  non-collinear point pairs excluded from the fitting set.

Base-frame points must come from a verified physical measurement or a known
rigid marker-to-tool relationship with valid FK. Do not substitute `arm_seg6`
coordinates for the visible fingertip or marker coordinates. Use the full color
optical frame associated with aligned depth, not cropped policy pixels or raw
depth optical coordinates. Every array is in meters.

Choose the maximum accepted point error and minimum spatial spread from the
measurement/task requirements, then pass them explicitly:

```bash
.venv/bin/python -m galaxea_a1_runtime.apps.graspgenx.calibration \
  --system configs/system/a1.toml --measurements "$MEASUREMENTS_JSON" \
  --max-error-m "$MAX_ERROR_M" --min-span-m "$MIN_SPAN_M" \
  --output "$NEW_CALIBRATION_JSON"
```

`min_span_m` applies to the smallest centered principal RMS spread for fitting
points and the second principal spread for independent check points. The fit
rejects reflections, mismatched identities/units, duplicated points, degenerate
geometry and excessive fit/check errors. Loading an artifact repeats the fit
and checks its stored transform and URDF identity. Artifacts are create-only.
Numerical validation does not independently verify the operator's measurements.

### Tool record and offline plan

The tool JSON requires `schema_version`, `setup_id`, `measured_at`, `measured_by`,
`units`, `tip_link`, `gripper_id`, `urdf_sha256`, `geometry_sha256`,
`tip_from_grasp`, `approach_axis_grasp`, `evidence_path`, and `evidence_sha256`.
Identity and geometry hashes must match the inventory and camera setup. Evidence
is a retained file describing the actual geometry/mount verification; relative
paths resolve beside the tool JSON. It can include verified CAD derivation.
`tip_from_grasp` maps model grasp-frame coordinates into `arm_seg6` coordinates,
not into the camera frame or an assumed fingertip frame. `approach_axis_grasp`
is a unit vector in that model frame, pointing in the direction of approach.

The composition is:

```text
base_from_tip = base_from_camera @ camera_from_grasp @ inverse(tip_from_grasp)
```

The seed JSON has exactly `name`, `position` (radians), and `source`. Names must
be unique and complete; the loader reorders them into System order. A saved
reset pose may be used for an offline study, but is not live robot feedback.

```bash
.venv/bin/python -m galaxea_a1_runtime.apps.graspgenx.robot_plan plan \
  --system configs/system/a1.toml --result "$RESULT_DIR" \
  --calibration "$CALIBRATION_JSON" --tool "$TOOL_JSON" --seed "$SEED_JSON" \
  --candidate-id "$CANDIDATE_ID" --approach-m "$APPROACH_M" \
  --lift-base-m "$LIFT_X_M" "$LIFT_Y_M" "$LIFT_Z_M" \
  --cartesian-step-m "$STEP_M" --open-gripper "$OPEN_NORMALIZED" \
  --closed-gripper "$CLOSED_NORMALIZED" --output "$NEW_PLAN_JSON"
```

The plan contains pregrasp, approach, closure and lift targets with normalized
gripper values and native IK diagnostics. Workspace violations are rejected,
not capped to a different grasp location. Both requested and solved FK
endpoints must lie inside the System workspace. System IK tolerances and
joint-displacement limits remain unchanged. Subsequent offline solves use the
previous predicted joint solution; real execution must instead use fresh
measured feedback and confirm arrival. There is no transit trajectory from the
seed to pregrasp, swept-volume collision proof, object-retention feedback,
velocity profile or live scene freshness gate in this offline tool.

The 2026-11-05 integration validation used temporary **synthetic** calibration
and tool records, the actual saved model candidate, and the real native IK
worker. It passed 16 checks, including transform direction, independent-point
fit, malformed inputs, workspace rejection and a six-waypoint IK sequence.
`outputs/graspgenx/robot_integration_checks.json` records those checks. This did
not calibrate the physical installation or perform a grasp.

### Recommended physical acquisition workflow

For this fixed AgentView installation, a rigid ChArUco board mounted on the
stationary part of the end-effector is preferable to manually touching many
points. Keep camera/base fixed and collect varied arm positions and rotations
with the board visible. Record each settled image, its actual camera calibration,
and time-matched named joint feedback/FK. Jointly solving camera-to-base and
board-to-tool avoids assuming a known marker mounting offset. Hold out several
additional poses for verification. The current point-correspondence CLI does
**not** yet implement this board-pose hand-eye solver or synchronized live
acquisition; those must be connected before this workflow can run end to end.

The printable board is
`outputs/calibration/agentview_board_20261105/agentview_charuco_a4.pdf`, with
`board_spec.json` beside it. It uses `DICT_4X4_50`, 5 by 7 squares, nominal
25 mm squares and 18 mm markers (125 by 175 mm active area), generated by
OpenCV 4.11 without the legacy pattern. Print A4 at 100% actual size, disable
fit-to-page, measure the physical dimensions and mount flat on rigid backing.
The generated board was detected as 24 ChArUco corners and 17 markers. These
are board design dimensions, not measurements of the printed sheet.

For acquisition, aim for 15–25 diverse, settled poses and at least five
additional held-out poses. Rotate about different axes as well as translating;
translation-only samples cannot determine the hand-eye relationship. Keep the
board clearly visible and retain the same camera resolution/intrinsics. Use
guarded Teleop for movement, not manual pushing of a powered arm. Driver and
fresh named feedback must be restored before acquisition: the 2026-11-05
read-only probe found stale ROS node registrations, refused driver connections,
and no joint/relay messages within the five-second observation windows.

Official references: [GraspGenX gripper assets](https://huggingface.co/datasets/adithyamurali/gripper_descriptions),
[Galaxea A1/G1 hardware](https://docs.galaxea-ai.com/Guide/A1/A1_Hardware_Guide/),
and [OpenCV hand-eye calibration](https://docs.opencv.org/4.12.0/d9/d0c/group__calib3d.html).

## CAD registration experiment (2026-11-05)

AgentView aligned depth is now enabled in System at 640x480. The persistent
ROS 2 camera owner remains the only camera process. `registration_capture`
reads its raw bridge and subscribes to ROS 1 named joints and relay status;
it requires LOCKED relay, stationary joints, fresh feedback and bounded source
timestamp skew. It does not publish robot commands. Current CameraInfo must
be captured from the matching ROS 2 color stream. Depth is the ROS driver's
aligned 16UC1 millimeter stream; deprojection uses its full color intrinsics.

`model_registration` constructs the A1 CAD surface at measured joints, fits a
manually selected table plane for initialization, and searches yaw initializations
with trimmed point registration against a reviewed arm mask. The fixed finger
placeholders are excluded; camera fixtures and cables are absent from CAD.
Results are always provisional and are not accepted by the calibration loader
or robot execution. Geometry distance is not physical targeting accuracy.

The user identified the right arm beside the hamburger. Artifacts are under
`outputs/calibration/model_registration_20261105/`: two stationary captures,
binary masks, `fit_01` and `fit_02` overlays/reports, environment lock and
`heldout_report.json`. One existing guarded EEF nudge requested +30 mm in base Z;
stable measured FK changed by about +5 mm. The gripper was not commanded.
Camera/joint timestamp differences were approximately 3 microseconds and
0.6 milliseconds. Both captures occurred with the relay LOCKED.

Using the first fit on the second pose gives median surface distances near
7–8 mm, with 95th percentiles around 44–65 mm. The poses are too similar for
an independent observability check. No operational camera-to-base calibration
was approved or installed. More diverse reviewed poses or independently known
physical reference points are needed. The motion runtime is stopped after
the experiment; cameras and the snapshot viewer are retained.

The subsequent multi-pose experiment added `stationary_03` and `stationary_04`.
The operator-authorized poses were created through config template/validate/create
as `configs/poses/graspgenx_yaw_minus_20261105.toml` and
`configs/poses/graspgenx_elbow_20261105.toml`. The existing staged reset runner
executed them with gripper control disabled. Measured changes were -16.96 degrees
at joint 1 and then -10.83 degrees at joint 3. The wrist joint also changed by
approximately 0.75 and 0.97 degrees respectively; fits use measured joints.
Sampled paths were reviewed against visible left-side and foreground geometry
(roughly 71–73 mm minimum distance), using the provisional transform. This
partial review does not certify occluded geometry or unmodeled fixtures.

`multiview_registration` fits one transform to explicitly selected training
captures and evaluates additional captures without refitting. It never publishes
commands or promotes a result to operational calibration. `multiview_fit/report.json`
fits captures 01 and 03 and holds out 04. Held-out median model-to-observation
and observation-to-model distances are about 10.1 and 6.7 mm; their 95th
percentiles are about 90 and 66 mm. Those distances include model/visibility
mismatch and must not be reported as measured camera calibration accuracy.
The result remains provisional pending independently known physical reference
points and geometry review. The arm runtime was stopped after acquisition;
the arm was left at the last sampled pose, not automatically returned home.

### LAN review webpage

The multi-pose review runs separately from the grasp-candidate page, in tmux
session `a1-registration-view` on port 8081. It displays the three views used
in `multiview_fit/report.json`, with the same joint-fit transform across all
poses, measured-joint CAD, original RGB, visibility/opacity controls and
per-view distance statistics. The last pose is held out. It loads snapshots
only and has no command publishers or motion controls.

```bash
PYTHONPATH="$PWD:$PWD/external/embodied-ops/src" \
external/graspgenx/.venv/bin/python \
  -m galaxea_a1_runtime.apps.graspgenx.registration_view \
  --system configs/system/a1.toml \
  --result outputs/calibration/model_registration_20261105/multiview_fit \
  --host 0.0.0.0 --port 8081
```

Use the trusted LAN only. Stop this viewer with
`tmux send-keys -t a1-registration-view C-c`; the separate port-8080 grasp
viewer is unaffected.

### Extended multi-axis acquisition

The next operator-authorized session added a stationary baseline (05) and
three measured multi-axis poses (06–08), for eight captures total. Tracked
`graspgenx_pose06_20261105`, `graspgenx_pose07_20261105` and
`graspgenx_pose08_20261105` reset configs disable gripper control and use
10–15 second minimum transition times. Actual joint-1 changes were about
-15.24, +31.11 and -22.57 degrees; joint-4 changes were about +9.63, -17.70
and +17.19 degrees. Actual joint-3 changes were about -10.31, 0 and -3.72
degrees. All fitting uses measured feedback, including smaller wrist drift.
An earlier pose-08 proposal was rejected before execution because projected
model visibility exceeded the chosen offscreen threshold. Path review JSONs
retain the sampled, partial observed-environment checks; they do not certify
occluded or unmodeled geometry.

`multiview_fit_v2/report.json` trains on 01, 03, 04 and 06 and holds out 07/08.
The held-out medians are 6.7–10.7 mm depending on direction/pose; raw tails
remain large. `depth_consistency.json` reports missing depths at roughly
15–27% of projected visible CAD samples, with additional closer observations
that may include unmodeled fixtures/occlusion. This diagnostic is conditional
on the provisional fit and is not an independent calibration accuracy measure.
The fit remains provisional; no operational transform or grasp execution has
been enabled. Physical reference measurements and geometry review remain
necessary for acceptance. Motion services were stopped at pose 08, with
cameras and both viewers retained.

Port 8081 now serves v2 via `launch_viewer_v2.sh` in the experiment directory.
The viewer labels each capture's training/held-out role and supports arbitrary
numbers of distinct saved views. Older result directories remain intact.

### Numerical solution audit and exported extrinsic

`solution_audit/summary.json` compares nine initializations (three independent
single-pose estimates and six 3-degree/15-mm perturbations), plus four
leave-one-training-pose-out fits. Each uses the same four training poses and
two held-out poses where applicable. Selection uses mean bidirectional training
70th-percentile surface distance; held-out measurements do not select the winner.
The best tested run is `solution_audit/initial_5`. This is not a proof of global
optimality. All original reports and run logs are retained.

Relative to the selected run, multi-start differences reach 0.190 mm and
0.170 degrees; leave-one-pose-out differences reach 1.199 mm and 0.633 degrees.
Transforming the old hamburger snapshot centroid through these estimates gives
at most 1.628 mm of spread. These measure conditional numerical stability, not
independent absolute positioning accuracy or current object location.

`camera_to_base.model_fit.json` exports the selected transforms, frame names,
serial, units, source hashes, held-out metrics and stability summary. Its
method is CAD/depth registration, not physical point-pair measurement. Do not
repackage its inferred correspondences as independent measured points for
`calibration.py`. Numerical solution and stability auditing are complete;
physical gripper mapping, fresh perception and guarded pregrasp validation
remain separate execution gates. `robot_execution_allowed` remains false.


## Accepted G1 deployment and first live pregrasp (2026-11-05)

The operator confirmed an original G1 and explicitly accepted the selected
multi-view camera extrinsic. `deployment_calibration` records that acceptance
as an immutable source/hash reference; `robot_plan` accepts this record without
fabricating measured point correspondences. The original fit and its accuracy
limitations remain unchanged. The tool record uses the upstream G1 CAD nominal
mapping, `arm_seg6 <- grasp = translation(0, 0, -0.07665014 m)`, with source
geometry hashes and derivation evidence. This is not an independent measured TCP.

Artifacts under `outputs/calibration/model_registration_20261105/`:

- `deployment.accepted.json`: operator acceptance and source hash.
- `g1_tool.nominal.json`: nominal tool transform and evidence reference.
- `g1_mount_derivation.json`: CAD comparison and limitations.

Fresh bridge RGB-D and named joint feedback are in
`outputs/graspgenx/deployment_capture_01/`. `prepare` accepts this capture format
as well as the original diagnostic format; ROS aligned 16UC1 depth is converted
from millimeters and full color CameraInfo is used for deprojection.
`deployment_scene_01` and `deployment_preview_01` contain 200 G1 candidates,
17 passing the 5 mm observed-surface screen. All 17 were evaluated with the
accepted calibration, nominal tool, a 10 cm approach, a 10 cm base-Z lift,
and 2 cm Cartesian increments. Candidate 198 alone passed this offline IK run.
Reports are in `outputs/graspgenx/deployment_plans_01/`. IK remains bounded by
the unchanged System tolerances and joint limits.

A 31-sample joint-linear pregrasp transit review found a minimum of 60.2 mm
for the open gripper against the selected visible environment. Propagating
visible points within 20 cm of the measured tip gave 55.2 mm for local fixtures.
These are partial observed-surface diagnostics, not complete swept-volume,
unseen-cable, or self-collision guarantees.

The standard guarded reset runner then executed
`configs/poses/graspgenx_pregrasp_198_20261105.toml`, with gripper disabled,
20 s minimum duration and 0.08 rad/s maximum joint velocity. It used the
existing joint target, tracker and fail-closed relay route. Fresh feedback
and stationary RGB-D afterward are in
`outputs/graspgenx/pregrasp_observation_01/`. Maximum joint tracking error was
0.03336 rad, while measured FK remained 23.13 mm from the requested Cartesian
pregrasp target, above the System 20 mm positional tolerance. This attempt
therefore ended at pregrasp validation: no descent, gripper closure, or object
lift was executed. The motion runtime was stopped, leaving camera/web services.
A fresh observation and Cartesian arrival correction are required before any
further approach; saved offline joints are never an execution authorization.

`bash outputs/graspgenx/launch_deployment_viewer.sh` serves the current snapshot,
selects candidate 198, shows the requested tip path and the post-motion photo on
port 8080. The viewer validates plan input hashes and has no robot controls.
`view --robot-plan` requires `--calibration` and `--system`; optional
`--observation` adds the corresponding arrival evidence.

Validation: System configuration, app Ruff/compile checks and `git diff --check`
passed. Repository-wide `just check` still fails in `tracked_config_graph` due
to existing deleted deployment configurations; see
`outputs/graspgenx/deployment_repository_check.log`. No deleted user files were
restored and no test files were added.


## 10 mm IK and live closure attempt (2026-11-05/06)

At the operator's request, System `eef_ik.position_tolerance_m` is now 0.01 m;
orientation remains 0.05 rad and search time remains 100 ms. This shared setting
also applies to other System consumers. Existing deployment-specific arrival
settings are not silently changed. All old 20 mm experiment measurements above
are historical.

`outputs/graspgenx/deployment_plans_03/` records re-solving candidate 19 with
fresh named joints under the new configuration. Current RGB-D is in
`deployment_capture_03`; the same scene02 target candidate was reused because
the arm partly occluded the hamburger. A visible-scene path review included
sampled arm, open G1, and observed fixture geometry. Numerical residuals for
all offline waypoints were below 10 mm. After one small corrective move,
measured FK pregrasp error was 8.27 mm; actual grasp arrival error was 9.29 mm
and 0.04731 rad before closure. The existing guarded reset runner executed
open (feedback 102.21 mm), approach, then close (feedback 3.49 mm), using
create-only validated poses. No direct host commands were published.

The red plate visibly shifted after closure. The hamburger grasp was not
confirmed, so no lift was attempted and the motion runtime was stopped.
`grasp_closed_03` contains post-closure RGB-D; its FK position residual was
6.44 mm and orientation residual 0.05642 rad. A low IK/FK residual does not
establish physical fingertip alignment or successful grasp. The nominal G1
mount mapping and actual contact location need verification before further
contact attempts. `attempt.json` and `close_feedback.json` retain the outcome.

The port-8080 viewer now shows this attempt and post-closure photograph.
System/pose validation and `git diff --check` passed; repository-wide


## Live cloud and grasp tabs

`apps.graspgenx.live_view` owns two read-only Viser servers sharing one camera
bridge reader: live point cloud and the latest generated grasp snapshot. It
never opens camera USB devices or publishes robot commands. Run
`bash outputs/graspgenx/launch_live_viewer.sh`; viewer ports are owned by
`configs/graspgenx/web/demo.toml` (`pointcloud_port`, `grasp_port`). The launcher
passes that file with `--demo-config`, plus System, CameraInfo, result root,
initial history, host, display rate and depth pixel stride (3 Hz, stride 3).

The demo page has three tabs: live RGB, live point cloud, generated grasp pose.
Each cloud occupies its own scene without a display-only offset. The grasp view
loads the frozen input cloud, target and selected gripper pose; final job status
falls back to `plan.json` to retain the actual selected candidate. Sidebars start
minimized and custom controls contain only reset-view and a short status/target.
Expired live clouds are hidden. These displays never authorize robot motion.

## Banana height refinement and closure (2026-11-06)

After the operator requested continuation, the original 1000 banana candidates
were translated along base +Z by 5, 10 and 15 mm. The original results were
preserved. All 3000 variants were checked against the same 5 mm observed
background clearance and required the canonical fingertip center to remain
within 10 mm of an observed banana point. Twenty-one passed these checks;
source model scores were retained for ranking, not re-evaluated probabilities.
`banana_height_refined_01` preserves source candidate IDs and offsets.
Fresh capture `banana_resume_capture_01` found target depth median/p90 change
of 1/2 mm from the original scene. Offline plans are in `banana_plans_02`.

Selected refined candidate 2183 (source 183, +15 mm) passed full offline IK.
Its sampled pregrasp transit had 32.0 mm minimum observed clearance. The
pregrasp move was followed by a new measured-joint-seeded solve for the final
approach; that actual joint-linear path was sampled for arm/fixture and open
G1 clearance (9.0/11.5 mm minima). These remain partial visible-surface checks.
Before closure, fresh feedback FK was 8.14 mm / 0.02577 rad from the grasp
request. The guarded runner executed closure while holding those measured
joints. Feedback was 3.53 mm opening and the banana remained on the table;
successful capture was not confirmed and no lift was executed. Motion services
were stopped; the read-only live/history web service continues on port 8082.

`banana_plans_02/attempt.json` and `banana_closed_01` preserve the attempt and
post-closure RGB-D. Actual finger contact and the nominal G1 installation
mapping need investigation before attributing this miss solely to grasp shape
or IK accuracy. The live viewer's optional `--initial-candidate` selects the
reviewed candidate at startup (currently 2183).

## Corrected G1 axes and confirmed banana lift (2026-11-06)

The earlier identity-rotation nominal tool record is superseded by
`outputs/calibration/model_registration_20261105/g1_tool.axis_corrected.json`.
CAD evidence in `g1_mount_axis_derivation.json` establishes that the canonical G1
closing direction is X, while the runtime tool's fingers close along Y. The
active `tip_from_grasp` is Rz(-pi/2), with unchanged translation
`[0, 0, -0.07665014]` metres. The operator-accepted camera extrinsic is unchanged.
Do not use the historical nominal tool file for new live plans.

Candidate 1894 in `banana_middle_refined_01` reached a measured FK error of
5.75 mm / 0.0373 rad before closure. Gripper opening was 28.70 mm after closure
and 27.26 mm after lift. Measured FK rose 47.0 mm; visible banana depth rose
approximately 43.4 mm, confirming actual pickup. Evidence is preserved in
`banana_middle_plans_01/lift_visual_depth_evidence.json`, `close_feedback.json`,
`lift_feedback.json` and the corresponding arrival/closed/lifted RGB-D captures.
The arm returned the banana to the table and opened before motion shutdown.
This establishes one successful physical case, not arbitrary-object reliability.

## Conversational pick service

`just grasp-service` runs the local controller. `just grasp "香蕉"` submits one
live request; `just grasp-status` reports it. The agent reads the request's fresh
RGB image, supplies only the target bounding box with the exact request id and
image SHA-256 via `pick_service select`, and the runner performs GraspGenX,
observed-surface screening, IK, approach, closure and lift. No category-specific
banana rules or hard-coded target coordinates are used. The service is local,
not an HTTP motion endpoint; the existing camera/point-cloud viewers stay read-only.

The effect is judged by the operator, as requested. `lifted_observe` reports
measured tool motion and opening, explicitly not semantic grasp success. After
the configured observation hold, the runner returns to its measured contact
pose, opens, retracts and resets for the next target. Empty closure is reported
without claiming success. Any failure stops motion services and preserves the
job; failed jobs are never automatically replayed. Restarting after a failure
requires a new chat request and reviewing the actual held-object/arm state.

`configs/graspgenx/agentview.toml` owns workflow behavior and artifact paths;
`config template/validate/create grasp-pick` uses the repository document store.
System remains authoritative for joint/workspace limits and IK tolerances. The
runner uses fresh named feedback, bounded numerical IK attempts, measured final
arrival and the existing staged reset/relay route. Model scores are retained
when local base-Z refinements are evaluated, not represented as probabilities.
Sampled observed surfaces exclude the current robot model and local observed
wrist fixture; occluded obstacles, flexible cables and object contact dynamics
remain limitations. This is a stationary-scene tabletop baseline, not a general
collision-free manipulation system.

Jobs, exact captures, model outputs, selected plans, arrival/closure records and
logs live under `outputs/graspgenx/pick_service/jobs/`. The selector response is
create-only, frame-bound and expiring. A single resident owner runs at most one
worker; selection waits with the relay LOCKED. Normal/error/interrupted workers
stop the owned motion runtime while preserving cameras and the read-only viewers.

The first integrated mango request (`20261106_021213_f83dcf6a`) completed
approach, closure, lift, return and reset: opening 48.60 mm and measured tool lift
46.34 mm. The operator requested less verification, so object success remains
operator-observed rather than inferred from opening alone. A fixed transit via
the earlier banana ready pose caused an unwanted visual detour. This has been
removed: `planning_seed_pose` is now an offline IK search seed only. Actual
transit is screened from current joints directly toward this candidate's
pregrasp; long transits use bounded joint subgoals on that path, followed by a
fresh-feedback IK solve. The seed pose is never commanded. Grasp arrival still
uses System tolerances; lift executes once without precision-chasing corrections.

Surface-distance checks now use a bounded nearest-neighbor query with exactly
the same rejection distance. Reported path/refinement clearances are lower
bounds capped at that threshold. Cached immutable mesh copies and single-thread
small-matrix work reduce planning time; sampled collision decisions are unchanged.

The repeated mango request after removing the fixed detour
(`20261106_021844_7e54b5b5`) completed the whole live workflow from the initial
pose. Final grasp arrival was 9.85 mm / 0.0447 rad; closure opening was 47.09 mm,
measured tool lift was 52.70 mm, and the saved lift RGB shows the mango in the
fingers. It then returned, opened, reset and stopped motion services. The local
request service and read-only live viewer remain available for the next target.
Static schema validation is separate from model/calibration artifact preflight;
local assets are validated by each worker before hardware startup.

### Immediate demo timing

The demo capture window is 1 second per fresh observation; freshness, paired
skew and stationary-joint checks still apply. `min_move_s = 0.3` removes the
1.5-second floor on small moves; displacement-based velocity limits still set
the duration of longer moves. There is no presentation pause or lifted-snapshot option in continuous execution.
The initial reset command is skipped only when fresh joint feedback is already
within the configured reset tolerance and the jaws are within 1 mm of fully open.
Motion settling, measured grasp arrival, relay acknowledgement and scene-change
checks remain active. These are timing changes, not a promise of instant motion.

The demo parks with closed jaws: after returning to the initial pose, it closes
the gripper. This also applies to one-click reset and an empty-grasp return.
A new pick explicitly opens the jaws before approaching the next target.

The demo motion profile now uses a 0.6 rad/s interpolation peak-speed bound
(previously 0.25) and 0.3-second endpoint settling (previously 1.0). This profile
applies to grasp transits and resets; the measured 10 mm grasp-arrival check,
velocity-derived duration, relay gates and collision screening remain unchanged.
Vendor controller gains are unchanged. Actual cycle timing needs a new live run.

### Shared motion session

After scene verification, transit, grasp, lift, release and park share one
ACTIVE staged-control session. Camera capture and planning still happen while
LOCKED. A single publisher holds the last validated joint target while bounded
IK/path work runs, checks fresh joint/relay feedback each tick, and disables on
failure. `session_idle_timeout_s` bounds main-thread command inactivity; it is
not refreshed by the publisher itself. Cleanup stops and joins the publisher,
disables motion, and waits for LOCKED before returning. Standalone reset uses
the same session for returning and closing the jaws.

Intermediate transit subgoals omit fixed settling. Grasp endpoint validation
remains mandatory. Gripper commands are sent once per action, without a redundant
zero-distance arm trajectory. The approach, lift/return, and retreat each use a shape-preserving joint spline.
Intermediate knots preserve continuous velocity; direction reversals necessarily
pass through zero velocity, without a dwell. Endpoint gripper actions still stop.
All IK and curved-path screening run before the execution session. Exact cubic
velocity extrema enforce the configured speed bound, and the curved route is
screened at every command sample and the configured per-segment density.
Measured contact/return acceptance remains mandatory; a tracking error can still
require a correction or stop. Trajectory timing is recorded in `trajectory.json`.

### Fast demo commands and minimal UI

`configs/graspgenx/web/demo.toml` owns `fast_targets`. Whole, unambiguous commands
for these object names (for example “抓香蕉” or “请帮我抓一下芒果”) bypass intent
inference. Exact reset/stop commands do likewise. Questions, negation, multiple
objects, longer instructions and other targets retain the AI interpretation path;
there is no substring-triggered motion. Visual selection always uses the current
frame and returns only `found` and `box`, never cached target coordinates.
Each model call records elapsed time in its private `timing.json` artifact.

The LAN page uses a neutral light palette, no decorative headings, and icon-only
controls with accessible names. Point-cloud loading is deferred until selected;
users can draft the next instruction during execution but cannot submit a second
motion job concurrently. The page and AI calls remain served by the same guarded
backend. This follows the request-count/output-reduction principles in the
[OpenAI latency guide](https://developers.openai.com/api/docs/guides/latency-optimization).

### Temporarily resident demo runtime

`keep_runtime_alive = true` in the pick configuration retains the driver,
tracker and relay after a successful job. Idle motion stays disabled/LOCKED.
A job may reuse only the same controller PID/start identity, System digest and
exact container IDs; competing command publishers still reject startup.
Failures/cancellation tear down the owned runtime. Gracefully stopping
`just grasp-service` also stops the resident runtime. A dead controller's stale
ownership marker is not silently adopted by a new controller.

When measured joints are already at the initial pose, capture and planning run
with the jaws as parked (closed). The execution session opens them only after
fresh-scene verification and before the approach. Each request still captures
and plans from its own new scene; no prior job's target or path is reused.

### Automatic pre-motion candidate recovery

`generation_attempts` bounds GraspGenX sampling rounds (currently three). Each
round samples `num_grasps` using `seed + round_index`, screens contact/clearance,
and tries up to `max_candidates`. A candidate is selected only after endpoint IK,
lift IK, and all three continuous trajectories pass. A failed complete-route
check advances to the next candidate; exhaustion generates the next batch.
Hardware/feedback faults and post-motion errors are not sampling retries.

`planning_attempts.json` retains every rejection and chosen candidate; `plan.json`
records `candidate_result` and generation round. The viewer displays only that
validated selection, not the first remaining candidate from a failed batch.
Retry phases are shown in chat. Current-scene verification still runs after all
planning, before motion. Each new request starts from a new capture. Exhaustion
asks for repositioning; it never lowers clearance or IK acceptance thresholds.

### Closed-jaw capture regression fix

Capturing with closed jaws exposed a duplicate-geometry bug: observed jaw points
were included in the rigid wrist-camera fixture and moved unchanged even when
execution opened the modeled G1. This rejected valid approaches as fixture/object
collisions. SceneGeometry now removes points inside the validated gripper asset
bounding box from the rigid fixture, while retaining them in the robot self-mask;
the gripper collision surface represents those parts. Other fixture points and
all clearance/IK thresholds are unchanged. Geometry diagnostics record counts,
and candidate failures now identify pregrasp IK, grasp IK, transit, approach or
complete-route stage.

Offline regression evidence: the failed banana capture
`20261106_163416_82f812dc` rejected candidate 1562 against captured closed fingers.
Replaying the same capture and original candidate batch with the correction
selected candidate 1562 in round 1, including all continuous-route checks.
Artifacts: `outputs/graspgenx/recovery/banana_fix_20261106_164052/`.
This was an offline replay, not a new physical pickup.

### Pick and Place

The optional `destination` on a pick request enables placement. The selection
contract additionally requires `place_box`, bound to the same request ID and RGB
hash as `box`. The agent selects an explicit empty flat support region; unknown,
occupied or ambiguous regions fail before grasping. Pick-only requests retain
the existing return-to-source behavior.

`pick_place.py` validates destination depth coverage, plane tilt/residual and
whole observed object footprint containment, then solves source lift, destination
approach, release and return. Placement searches the configured horizontal yaw offsets during transport.
Carried-object geometry is checked against observed obstacles; only locally
fitted source/destination support contact patches are excluded from that check.
Source segmentation may grow onto connected elevated points inside its object
box; those points are added to the carried shape, not merely erased. The local
source plane separates actual support contact from segmentation boundary points.
Arm/gripper screening remains active. After release, the predicted settled object
is included in retreat screening. These are visible-surface approximations, not
an occluded-scene collision certificate or proof that an object was held.

All `place_*` behavior values are owned by `configs/graspgenx/agentview.toml`:
release gap, footprint edge margin, transfer height, plane tolerance/tilt,
minimum valid depth fraction and source segmentation connectivity distance.
`place_target.json` stores support selection; `plan.json.placement` stores the
accepted route targets/durations; `place_arrival.json` stores measured FK before
opening. Destination changes after planning reject execution. Opening must be
confirmed by gripper feedback before withdrawal. Candidate recovery includes the
entire placement route and never retries an already-started physical failure.

First live placement evidence: job `20261106_175606_968f8a8e` used a new capture,
selected candidate 1566 and completed banana → left empty tabletop → closed-jaw
home. Measured release FK position error was 3.24 mm (this is controller FK error,
not independent absolute placement accuracy). The post-run AgentView image
`outputs/graspgenx/place_live_result.jpg` shows the banana relocated to the
selected area. Offline full-route evidence is in
`outputs/graspgenx/recovery/place_20261106_175438/`.

### Grasp arrival acceptance

`grasp_arrival_position_tolerance_m` in the pick configuration owns the measured
position acceptance for grasp arrival, corrective reaches and pick-only return
to that grasp. It is currently 15 mm following job `20261106_181320_dedc8540`,
which solved IK but stopped before closure at 14.3 mm measured FK error.
System IK numerical acceptance remains 10 mm, orientation acceptance remains
0.05 rad, and placement release arrival still uses the System 10 mm limit.
This permits a larger grasp positioning error; it does not improve calibration
or tracking accuracy. Each new worker loads the setting from configuration.

### Depth-aware placement selection and recovery

Placement vision receives valid depth-column ranges from the same capture.
`pick_support.supported_box` first retains an already valid semantic rectangle,
or finds a depth-supported rectangular subset inside it, trying both axes.
It does not expand the region or fill missing measurements. The existing depth
fraction, planar support and full object footprint checks still apply.
If that subset is too small, nonplanar, occupied or depth-invalid, the worker
requests another semantic selection with the failure reason, on the same capture
and with the original source object/segmentation fixed. `place_selection_attempts`
bounds total selections (currently two). Each retry has a new request ID and
separate `selection_02.json`; an old response cannot authorize a new selection.
No recovery occurs after motion begins. Fresh-scene validation precedes motion.

Offline reproduction of `20261106_182120_21f04985`: original right-side box had
73.9% valid depth. Trimming alone yielded 99.8% but insufficient footprint space.
A real vision-agent reselection within the same destination, followed by trimming,
passed support and object footprint checks at `[538,279,71,198]`.
Evidence: `outputs/graspgenx/depth_region_recovery.log` and `.json`.
This verifies destination selection only, not reachability or a physical placement.

### Placement posture selection

Placement no longer accepts only the first reachable solution with unchanged
grasp orientation. For each operator-owned `place_yaw_offsets_rad`, it rotates
the observed object footprint, erodes the destination support polygon by that
footprint plus the edge clearance, and minimizes horizontal reach within the
remaining polygon. It solves lift/above/release using the accuracy-oriented IK
search and validates full carried-object and retreat trajectories.
Feasible alternatives are ranked lexicographically by worst normalized joint-limit
usage, maximum joint displacement from the parked posture, and total joint
travel. These are posture heuristics, not a dynamics/manipulability guarantee.
`plan.json.placement` records chosen yaw, center, joint waypoints, scores and
rejected alternatives. The accepted semantic destination remains unchanged.
A narrow destination may constrain orientation options significantly.

Release arrival still requires System 10 mm / 0.05 rad acceptance. If measured
arrival fails, a bounded corrective reach uses the attached-object geometry;
release occurs only after correction passes. Grasp arrival retains its separately
configured 15 mm threshold. No collision/velocity/ownership gates are relaxed.

Offline posture regression on failed placement job `20261106_183403_d3f0a4c0`
passed full carry and retreat checks. Search selected -30 degrees yaw instead
of unchanged yaw; worst normalized joint-limit usage across waypoints improved
from 0.913 to 0.864 for the compared alternatives. Four other orientations did
not fit this narrow support region. This run took 48.9 seconds of planning;
posture search trades some planning latency for a better feasible configuration.
Evidence: `outputs/graspgenx/place_posture_check.json`. No physical motion was
performed for this regression, and it does not establish live arrival accuracy.
