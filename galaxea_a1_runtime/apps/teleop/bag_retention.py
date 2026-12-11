"""Dataset-preserving retention for authoritative raw collection bags."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from embodied_ops.export_queue import (
    MANIFEST_NAME,
    load_recording_manifest as _load_manifest,
    raw_recordings,
    recordings_root as _recordings_root,
)
from galaxea_a1_runtime.apps.teleop.bag_contract import (
    CAPTURE_CONTRACT,
    is_native_recording,
    lock_recording,
)
from galaxea_a1_runtime.console import info, warning


@dataclass(frozen=True)
class RemovedBag:
    path: Path
    bytes_freed: int
    reason: str


def recordings_root(config) -> Path:
    return _recordings_root(config.collection.dataset_root.parent)


def _native_recordings(root: Path) -> list[tuple[Path, dict]]:
    return [
        (bag, manifest)
        for bag, manifest in raw_recordings(root)
        if is_native_recording(bag, manifest)
    ]


def enforce_raw_retention(config, *, protect: Iterable[Path] = ()) -> list[RemovedBag]:
    """Rotate native recordings after discard or whole-take dataset commit."""

    policy = config.collection.raw_retention
    if policy is None:
        return []
    root = recordings_root(config).resolve()
    if not root.is_dir():
        return []
    protected = {path.resolve() for path in protect}

    removed: list[RemovedBag] = []
    retained: list[tuple[Path, dict[str, object]]] = []
    native = _native_recordings(root)
    for bag, manifest in native:
        if bag.resolve() in protected:
            continue
        if _is_abandoned(manifest):
            item = remove_raw_episode(config, bag, reason="abandoned episode")
            if item is not None:
                removed.append(item)
        else:
            retained.append((bag, manifest))

    total = sum(_directory_bytes(bag) for bag, _ in native)
    if total <= policy.max_bytes:
        return removed
    exported = _committed_whole_takes(config.collection.dataset_root)
    for bag, manifest in sorted(retained, key=_age_key):
        if total <= policy.max_bytes:
            break
        if (
            manifest.get("status") != "finalized"
            or manifest.get("disposition") != "save"
            or _take_identity(manifest) not in exported
        ):
            continue
        try:
            with lock_recording(root.parent, manifest["bag_id"], exclusive=True):
                if _load_manifest(bag) != manifest:
                    continue
                item = _remove(bag, root=root, reason="raw retention cap")
        except (BlockingIOError, ValueError):
            continue
        removed.append(item)
        total -= item.bytes_freed
    if total > policy.max_bytes:
        warning(
            f"Native raw recordings remain at {total / 1e9:.1f} GB, above the "
            f"{policy.max_bytes / 1e9:.1f} GB cap; remaining bags are "
            "protected, pending a whole-take export, or awaiting recovery"
        )
    return removed


def _take_identity(manifest: dict[str, object]) -> tuple | None:
    bag_id, start, end = (manifest.get(key) for key in ("bag_id", "start_ns", "end_ns"))
    if not isinstance(bag_id, str) or type(start) is not int or type(end) is not int:
        return None
    return (bag_id, start, end) if 0 < start < end else None


def _committed_whole_takes(dataset_root: Path) -> set[tuple]:
    exported = set()
    if not dataset_root.is_dir():
        return exported
    for dataset in dataset_root.iterdir():
        if dataset.name.startswith(".") or dataset.is_symlink() or not dataset.is_dir():
            continue
        if (
            not (dataset / "meta/galaxea_a1.json").is_file()
            or not any((dataset / "data").rglob("*.parquet"))
            or not any((dataset / "videos").rglob("*.mp4"))
        ):
            continue
        for sidecar in (dataset / "meta/timing").glob("episode-*.json"):
            if not sidecar.with_suffix(".parquet").is_file():
                continue
            try:
                source = json.loads(sidecar.read_text())
            except (OSError, ValueError):
                continue
            if (
                isinstance(source, dict)
                and source.get("capture_contract") == CAPTURE_CONTRACT
                and bool(source.get("files_sha256"))
                and "slice" not in source
                and "recovery" not in source
                and source.get("status") == "finalized"
                and source.get("disposition") == "save"
                and (identity := _take_identity(source)) is not None
            ):
                exported.add(identity)
    return exported


def remove_raw_episode(config, episode: Path, *, reason: str) -> RemovedBag | None:
    """Delete one finalized, non-training episode; disabled retention keeps it."""

    if config.collection.raw_retention is None:
        return None
    root = recordings_root(config).resolve()
    path = _check_removable(episode, root)
    manifest = _load_manifest(path)
    if (
        manifest is None
        or not is_native_recording(path, manifest)
        or not _is_abandoned(manifest)
    ):
        return None
    try:
        with lock_recording(root.parent, manifest["bag_id"], exclusive=True):
            if _load_manifest(path) == manifest:
                return _remove(path, root=root, reason=reason)
    except BlockingIOError:
        pass
    return None


def raw_recordings_usage(config) -> tuple[int, int] | None:
    policy = config.collection.raw_retention
    if policy is None:
        return None
    root = recordings_root(config)
    used = sum(_directory_bytes(bag) for bag, _ in _native_recordings(root))
    return used, policy.max_bytes


def require_raw_capacity(config) -> None:
    usage = raw_recordings_usage(config)
    if usage is not None and usage[0] >= usage[1]:
        raise RuntimeError(
            "Raw recording limit reached. Archive existing recordings before starting another take."
        )


def announce_removals(removed: list[RemovedBag]) -> None:
    for item in removed:
        info(
            f"Raw retention removed {item.reason}: "
            f"{item.path.parent.name}/{item.path.name} "
            f"({item.bytes_freed / 1e9:.2f} GB)"
        )


def _is_abandoned(manifest: dict[str, object]) -> bool:
    return manifest.get("status") == "finalized" and manifest.get("disposition") in {
        "discard",
        "quit",
    }


def _age_key(item: tuple[Path, dict[str, object]]) -> tuple[int, str]:
    path, _ = item
    try:
        return ((path / MANIFEST_NAME).stat().st_mtime_ns, path.name)
    except OSError:
        return (0, path.name)


def _directory_bytes(path: Path) -> int:
    total = 0
    for entry in path.rglob("*"):
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            total += entry.stat().st_size
        except OSError:
            continue
    return total


def _check_removable(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    if path.is_symlink() or resolved == root or resolved.parent.parent != root:
        raise RuntimeError(
            f"refusing to remove path outside the raw recordings root: {path}"
        )
    return resolved


def _remove(path: Path, *, root: Path, reason: str) -> RemovedBag:
    resolved = _check_removable(path, root)
    size = _directory_bytes(resolved)
    shutil.rmtree(resolved)
    return RemovedBag(resolved, size, reason)
