# Galaxea A1 Runtime Agent Guide

Use [RUNBOOK](docs/RUNBOOK.md) for commands, [SAFETY](docs/SAFETY.md) for live
control, and [ARCHITECTURE](docs/ARCHITECTURE.md) for ownership and data contracts.
Read the relevant document; tracked configuration and executable code are authoritative.

## Working loop

1. Inspect `git status` and `git diff`; preserve user edits and submodule work.
2. Find the caller with `rg` and edit the owning layer.
3. Validate configuration before opening hardware or starting services.
4. Run static configuration validation and `git diff --check`; use `just check`
   for code/build changes. This repository does not maintain test files. Do not
   add tests or duplicate editable configuration values in assertions.
5. Report the result, checks, and whether hardware was touched.

## Running workflows

- A user's explicit request to run, restart, collect, or infer authorizes the
  standard workflow, including its documented startup/reset sequence. Proceed
  after preflight; do not ask again for power or workspace confirmation.
- Use `just collect EXPERIMENT "EXACT PROMPT"` for collection and keep its terminal
  open; it starts the backend and the guarded Operator Session/Viser controls
  own the recording actions. Use `just collect-cli` when the terminal should
  accept the episode keys instead.
  `just cameras start` starts cameras and observation services only.
- One process owns each driver, camera, and serial bus. `a1-runtime` owns the
  serial control loop and grants one command lease at a time.
  After a partial startup failure, run `just stop` before retrying.
- Stage configured targets with `A1Client` through `a1-control.sock`. Preserve
  the runtime relay's freshness, finite-value, status, alignment, limit, and
  ownership gates. Use `TelemetryIpcClient` on `a1-telemetry.sock` for observations.
- Never delete datasets, checkpoints, weights, or user files without explicit
  authorization; raw recordings are removed only by the tracked
  `[collection.raw_retention]` policy.

## Joint-space data default

Collect measured A1 joint angles and the absolute joint targets actually sent, in radians, with the normalized gripper target. Keep these signals in the recording and canonical export.

For new joint-space policy training, use the measured angles at the start of prediction as the common reference for every action in the chunk. The six measured joint channels are `observation.state[7:13]`; preserve the gripper command in its original range before normalization. Compute per-channel training quantiles on valid relative actions before policy normalization. During inference, unnormalize the policy output and add back the same chunk's measured joint reference.

Default Hugging Face joint releases to per-frame relative targets on `main`, with an `absolute-joint` branch for the source representation. Identify the reference in the dataset metadata and distinguish frame statistics from policy training statistics. End-effector data follows its own coordinate-frame, orientation and controller contract.

## Repository maintenance

- The Web panel runs tracked workflows and guarded inputs and can register
  collection task sets and prompts. Other repository/configuration editing
  belongs in the CLI. The CLI also supports `just prompt-register` and
  `just prompt-catalog-create`. Preserve exact prompt text and mark `train`
  only for checkpoint training prompts.
- Create configs with `config template`, `config validate`, and `config create`.
  Keep one owner per value, require operator-owned behavior keys, and reject
  unknown keys. Fixed implementation details belong to named code constants;
  disabled features carry no inactive tuning values. Update affected loaders, consumers, and docs with contract changes;
  do not shadow configuration with CLI/environment defaults or hidden clamps.
- Ownership flows `scripts -> apps -> runtime/hardware/policies -> config/schema/safety`.
  Entrypoints are thin; state lives in `src/galaxea_a1_runtime/apps/`. Shared operations
  belong in the PyPI `embodied-ops` package; A1 adapters and hardware stay here.
  Do not patch `third_party/lerobot` for A1 behavior.
- Keep shared runtime modules Python 3.11-parseable and load heavy optional
  imports lazily.
- Joint vectors must be named, finite, complete, duplicate-free, and reordered.
  Gripper values are normalized `0..1` and map once to System physical stroke.
  Keep safety, configuration, and mapping decisions hardware-independent.
- Collection commits canonical LeRobot v3 episodes atomically. Keep datasets in
  `data/`, results in `outputs/`, external code in `external/`, and weights in
  `models/`; never add Git LFS.
