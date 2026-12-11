"""Atomic, directly recorded LeRobotDataset v3 episode transactions."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from embodied_ops.artifacts import atomic_write_text
from embodied_ops.datasets import (
    AtomicLeRobotEpisode,
    validate_no_transaction_leftovers as validate_no_staging_outputs,
)

from galaxea_a1_runtime.constants import LEROBOT_DATASET_FORMAT
from galaxea_a1_runtime.lerobot.dataset import (
    DatasetConfig,
    LEROBOT_GENERATED_FEATURES,
    build_dataset_create_kwargs,
    create_lerobot_dataset,
    resume_lerobot_dataset,
    validate_dataset_repo_id,
)
from galaxea_a1_runtime.lerobot.dataset_package import (
    non_negative_json_int,
    read_json,
)
from galaxea_a1_runtime.lerobot.integrity import (
    read_lerobot_v3_tasks,
    validate_lerobot_v3_payloads,
)
from galaxea_a1_runtime.schema import (
    DIRECT_DATASET_SCHEMA_VERSION,
    DatasetContract,
    normalize_dataset_task,
)

PROVENANCE_PATH = Path("meta/galaxea_a1.json")


@dataclass(frozen=True)
class DirectDatasetState:
    total_episodes: int
    total_frames: int
    tasks: tuple[str, ...]


@dataclass(frozen=True)
class DirectDatasetIdentity:
    """Stable identity and feature contract for one directly recorded dataset."""

    target_root: Path
    repo_id: str
    fps: int
    contract: DatasetContract
    experiment: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "target_root", self.target_root.expanduser().resolve())
        DatasetConfig(
            repo_id=self.repo_id,
            root=self.target_root,
            fps=self.fps,
        ).validate()
        if not self.experiment or self.experiment.strip() != self.experiment:
            raise ValueError("direct dataset experiment must be a non-empty identity")


@dataclass(frozen=True)
class InspectedDirectDataset:
    """A discovered direct dataset whose complete local graph was validated."""

    identity: DirectDatasetIdentity
    state: DirectDatasetState


def dataset_repo_id(prefix: str, experiment: str) -> str:
    """Build the configured Hugging Face dataset ID for one experiment."""

    prefix = prefix.strip().rstrip("-")
    if prefix.count("/") != 1 or any(character.isspace() for character in prefix):
        raise ValueError(
            "collection.repo_id_prefix must be a whitespace-free 'owner/name' prefix"
        )
    repo_id = f"{prefix}-{experiment}"
    validate_dataset_repo_id(repo_id, label="collection dataset repo_id")
    return repo_id


def inspect_direct_dataset(
    identity: DirectDatasetIdentity,
    *,
    expected_task: str | None = None,
) -> DirectDatasetState:
    """Validate the metadata and every referenced payload without importing LeRobot."""

    target_root = identity.target_root
    validate_no_staging_outputs(target_root)
    if not target_root.exists():
        return DirectDatasetState(0, 0, ())
    if not target_root.is_dir():
        raise ValueError(f"direct dataset target is not a directory: {target_root}")

    info = read_json(target_root / "meta/info.json", label="LeRobot info")
    provenance = read_json(
        target_root / PROVENANCE_PATH, label="Galaxea collection provenance"
    )
    if info.get("codebase_version") != LEROBOT_DATASET_FORMAT:
        raise ValueError(
            f"direct dataset must use LeRobotDataset {LEROBOT_DATASET_FORMAT}"
        )
    if info.get("robot_type") != "galaxea_a1":
        raise ValueError("direct dataset robot_type must be 'galaxea_a1'")
    if info.get("fps") != identity.fps:
        raise ValueError(
            "direct dataset FPS changed: "
            f"existing={info.get('fps')}, configured={identity.fps}"
        )
    _validate_features(
        info.get("features"),
        contract=identity.contract,
    )
    if provenance.get("schema_version") != DIRECT_DATASET_SCHEMA_VERSION:
        raise ValueError("direct dataset has an unsupported Galaxea schema")
    if provenance.get("repo_id") != identity.repo_id:
        raise ValueError(
            "direct dataset repo_id does not match the tracked collection config"
        )
    if provenance.get("experiment") != identity.experiment:
        raise ValueError(
            "direct dataset experiment identity does not match its directory"
        )
    tasks = _provenance_tasks(provenance)
    if expected_task is not None and expected_task not in tasks:
        raise ValueError(
            f"collection task is absent from {identity.experiment}: "
            f"available={tasks!r}, requested={expected_task!r}"
        )
    total_episodes = non_negative_json_int(info, "total_episodes")
    total_frames = non_negative_json_int(info, "total_frames")
    if total_episodes == 0 or total_frames == 0:
        raise ValueError("a committed direct dataset must contain at least one episode")
    if provenance.get("total_episodes") != total_episodes:
        raise ValueError("Galaxea provenance episode count does not match LeRobot info")
    if provenance.get("total_frames") != total_frames:
        raise ValueError("Galaxea provenance frame count does not match LeRobot info")
    validate_lerobot_v3_payloads(
        target_root,
        info=info,
        total_episodes=total_episodes,
        total_frames=total_frames,
        expected_tasks=tasks,
    )
    from galaxea_a1_runtime.lerobot.timing import validate_timing

    validate_timing(target_root, info=info, provenance=provenance)
    return DirectDatasetState(total_episodes, total_frames, tasks)


def validate_direct_dataset_provenance(
    identity: DirectDatasetIdentity,
    expected: dict[str, Any],
    *,
    expected_task: str | None = None,
) -> DirectDatasetState:
    """Validate selected collection contracts before opening runtime hardware."""

    state = inspect_direct_dataset(identity, expected_task=expected_task)
    if state.total_episodes == 0:
        return state
    existing = read_json(
        identity.target_root / PROVENANCE_PATH,
        label="Galaxea collection provenance",
    )
    differences = sorted(
        key for key, value in expected.items() if existing.get(key) != value
    )
    if differences:
        raise ValueError(
            "direct dataset collection provenance changed; use a new "
            f"experiment identity (fields={differences})"
        )
    return state


def discover_direct_dataset(
    target_root: Path,
    *,
    contract: DatasetContract,
) -> InspectedDirectDataset:
    """Discover identity from canonical provenance, then validate the complete dataset."""

    target_root = target_root.expanduser().resolve()
    if not target_root.is_dir():
        raise ValueError(f"direct dataset source does not exist: {target_root}")
    info = read_json(target_root / "meta/info.json", label="LeRobot info")
    provenance = read_json(
        target_root / PROVENANCE_PATH, label="Galaxea collection provenance"
    )
    repo_id = _non_empty_string(provenance, "repo_id")
    experiment = _non_empty_string(provenance, "experiment")
    fps = _positive_int(info.get("fps"), label="fps")
    identity = DirectDatasetIdentity(
        target_root=target_root,
        repo_id=repo_id,
        fps=fps,
        contract=contract,
        experiment=experiment,
    )
    return InspectedDirectDataset(identity, inspect_direct_dataset(identity))


class DirectLeRobotEpisode:
    """Record one episode into a hidden dataset snapshot and commit it atomically."""

    def __init__(
        self,
        *,
        identity: DirectDatasetIdentity,
        task: str,
        provenance: dict[str, Any],
    ) -> None:
        self.identity = identity
        self.task = normalize_dataset_task(task)
        self.provenance = dict(provenance)
        self._timing = None
        # The collector already owns camera-reader threads. Avoid LeRobot's
        # fork-based parallel encoder here: forking a multi-threaded live process
        # can deadlock and provides little value for an operator-confirmed save.
        self._tx = AtomicLeRobotEpisode(
            target_root=self.identity.target_root,
            prepare_existing=lambda: (
                validate_direct_dataset_provenance(
                    self.identity, self.provenance
                ).total_episodes
            ),
            create_backend=lambda staging: create_lerobot_dataset(
                config=DatasetConfig(
                    repo_id=self.identity.repo_id,
                    root=staging,
                    fps=self.identity.fps,
                ),
                contract=self.identity.contract,
            ),
            resume_backend=lambda staging: resume_lerobot_dataset(
                repo_id=self.identity.repo_id, root=staging
            ),
            on_before_commit=self._write_metadata,
            validate_staged=lambda staging: inspect_direct_dataset(
                replace(self.identity, target_root=staging),
                expected_task=self.task,
            ),
            parallel_encoding=False,
        )

    def _write_metadata(self, staging: Path, info: dict[str, Any]) -> None:
        tasks = read_lerobot_v3_tasks(staging, info=info)
        payload = {
            **self.provenance,
            "schema_version": DIRECT_DATASET_SCHEMA_VERSION,
            "repo_id": self.identity.repo_id,
            "experiment": self.identity.experiment,
            "tasks": list(tasks),
            "total_episodes": non_negative_json_int(info, "total_episodes"),
            "total_frames": non_negative_json_int(info, "total_frames"),
        }
        atomic_write_text(
            staging / PROVENANCE_PATH,
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
        )
        if self._timing is not None:
            from galaxea_a1_runtime.lerobot.timing import write_timing

            rows, source = self._timing
            write_timing(
                staging,
                episode=self._tx.episode_index,
                rows=rows,
                source=source,
            )

    def __enter__(self) -> DirectLeRobotEpisode:
        self._tx.__enter__()
        return self

    def add_frame(self, frame: dict[str, Any]) -> None:
        self._tx.add_frame(frame)

    def attach_timing(self, rows: list[dict], source: dict) -> None:
        """Attach physical source clocks inside the same publication transaction."""
        if not self._tx.active or self._timing is not None:
            raise RuntimeError("timing attachment is not allowed in this state")
        self._timing = (rows, source)

    def commit(self) -> Path:
        return self._tx.commit()

    def discard(self) -> None:
        self._tx.discard()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._tx.__exit__(exc_type, exc, traceback)


def _validate_features(actual: Any, *, contract: DatasetContract) -> None:
    if not isinstance(actual, dict):
        raise ValueError("direct dataset info.features must be a table")
    configured = build_dataset_create_kwargs(
        config=DatasetConfig(
            repo_id="validation/dataset",
            root=Path("validation-only"),
            fps=1,
        ),
        contract=contract,
    )["features"]
    expected = {**configured, **LEROBOT_GENERATED_FEATURES}
    if set(actual) != set(expected):
        raise ValueError(
            "direct dataset feature keys do not match the canonical contract: "
            f"expected={sorted(expected)}, actual={sorted(actual)}"
        )
    for key, feature in expected.items():
        value = actual.get(key)
        if not isinstance(value, dict):
            raise ValueError(f"direct dataset is missing feature {key!r}")
        for field in ("dtype", "shape", "names"):
            if value.get(field) != _json_value(feature.get(field)):
                raise ValueError(
                    f"direct dataset feature {key!r}.{field} does not match the tracked contract"
                )


def _json_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return list(value)
    return value


def _non_empty_string(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _provenance_tasks(data: dict[str, Any]) -> tuple[str, ...]:
    value = data.get("tasks")
    if not isinstance(value, list) or not value:
        raise ValueError("direct dataset provenance has no valid tasks")
    if not all(isinstance(task, str) for task in value):
        raise ValueError("direct dataset provenance has no valid tasks")
    try:
        tasks = tuple(normalize_dataset_task(task) for task in value)
    except ValueError as exc:
        raise ValueError("direct dataset provenance has no valid tasks") from exc
    if list(tasks) != value:
        raise ValueError("direct dataset provenance tasks are not normalized")
    if len(set(tasks)) != len(tasks):
        raise ValueError("direct dataset provenance tasks must be unique")
    return tasks


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value
