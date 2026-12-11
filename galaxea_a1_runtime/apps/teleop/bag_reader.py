"""Read indexed native parts without ROS or a decoder subprocess."""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import zlib

from galaxea_a1_runtime.apps.teleop.bag_contract import (
    CAPTURE_CLOCK,
    CAPTURE_CONTRACT,
    IMAGE_ROLES,
    MANIFEST_NAME,
    part_paths,
)

# Bound one indexed payload and its decoded depth plane.
MAX_IMAGE_BYTES = 128 * 1024 * 1024


def read_bag(
    episode: Path,
    *,
    image_end_indices: dict[str, int] | None = None,
    receive_window: tuple[int, int] | None = None,
):
    """Yield timestamped role records, materializing image bytes only on request."""
    manifest = json.loads((episode / MANIFEST_NAME).read_text())
    if (
        not isinstance(manifest, dict)
        or manifest.get("capture_contract") != CAPTURE_CONTRACT
        or manifest.get("clock") != CAPTURE_CLOCK
        or manifest.get("status") != "finalized"
        or not isinstance(manifest.get("topics"), dict)
    ):
        raise ValueError("reader requires a finalized native raw episode")
    paths = part_paths(episode, manifest)
    remaining = None if image_end_indices is None else dict(image_end_indices)
    if remaining is not None and (
        not remaining.keys() <= (set(IMAGE_ROLES) & manifest["topics"].keys())
        or any(type(index) is not int or index < 0 for index in remaining.values())
    ):
        raise ValueError("invalid image index selection")
    if remaining == {}:
        return
    indices = defaultdict(int)
    for binary, index in zip(paths[::2], paths[1::2], strict=True):
        for row in read_part(
            binary,
            index,
            roles=manifest["topics"],
            indices=indices,
            receive_window=receive_window,
            images=remaining,
        ):
            if remaining is None or row["role"] in remaining:
                yield row
            if remaining is not None and row["index"] == remaining.get(row["role"]):
                del remaining[row["role"]]
                if not remaining:
                    return
    if remaining:
        raise ValueError(f"native episode lacks requested image indices: {remaining}")


def read_part(
    binary_path,
    index_path,
    *,
    roles,
    indices,
    receive_window=None,
    images=None,
    verify_payload=False,
):
    """Verify a closed pair, preserving global role indices across part boundaries."""
    if any(
        path.is_symlink() or not path.is_file() for path in (binary_path, index_path)
    ):
        raise ValueError(f"incomplete native part {index_path.name}")
    with binary_path.open("rb") as binary, index_path.open(encoding="utf-8") as index:
        binary_size = os.fstat(binary.fileno()).st_size
        end = count = 0
        for line in index:
            if not line.endswith("\n"):
                raise ValueError(f"truncated native index {index_path.name}")
            row = json.loads(line)
            if row == {"records": count, "binary_bytes": binary_size}:
                if end != binary_size or not count or index.read(1):
                    raise ValueError(f"invalid native part footer in {index_path.name}")
                return
            if not isinstance(row, dict):
                raise ValueError(f"invalid native index row in {index_path.name}")
            role = row.get("role")
            if (
                not isinstance(role, str)
                or role not in roles
                or type(row.get("index")) is not int
                or row["index"] != indices[role]
                or any(
                    type(row.get(key)) is not int
                    for key in ("receive_ns", "source_ns", "source_stamp_ns")
                )
                or row["receive_ns"] <= 0
                or row["source_ns"] < 0
                or row["source_stamp_ns"] < 0
            ):
                raise ValueError(f"invalid native record identity in {index_path.name}")
            count += 1
            indices[role] += 1
            selected = (
                receive_window is None
                or receive_window[0] <= row["receive_ns"] < receive_window[1]
            )
            if role in IMAGE_ROLES:
                offset, size, crc = (
                    row.pop(key, None) for key in ("offset", "size", "crc32")
                )
                _validate_image(row)
                if (
                    type(offset) is not int
                    or offset != end
                    or type(size) is not int
                    or not 0 < size <= MAX_IMAGE_BYTES
                    or offset + size > binary_size
                    or type(crc) is not int
                    or not 0 <= crc <= 0xFFFFFFFF
                ):
                    raise ValueError(
                        f"invalid native image extent in {index_path.name}"
                    )
                end += size
                load = (
                    selected
                    and images is not None
                    and row["index"] <= images.get(role, -1)
                )
                if load or verify_payload:
                    binary.seek(offset)
                    data = binary.read(size)
                    if len(data) != size or zlib.crc32(data) != crc:
                        raise ValueError(
                            f"native image checksum mismatch in {binary_path.name}"
                        )
                    if role == "depth":
                        data = _decode_depth(data, row["step"] * row["height"])
                    if load:
                        row["data"] = data
            if selected:
                yield row
        raise ValueError(f"no closed footer in native part {index_path.name}")


def _validate_image(row):
    role = row["role"]
    width, height = row.get("width"), row.get("height")
    if (
        type(width) is not int
        or type(height) is not int
        or width <= 0
        or height <= 0
        or width * height * 3 > MAX_IMAGE_BYTES
        or row["source_ns"] <= 0
        or row["source_stamp_ns"] <= 0
        or type(row.get("pair_seq")) is not int
        or row["pair_seq"] < 0
        or row.get("encoding") != ("16UC1" if role == "depth" else "jpeg")
        or (
            role == "depth"
            and (row.get("step") != width * 2 or row.get("bigendian") != 0)
        )
    ):
        raise ValueError(f"invalid native {role} image metadata")


def _decode_depth(data: bytes, expected: int) -> bytes:
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(data, expected + 1)
    except zlib.error as exc:
        raise ValueError("invalid compressed depth payload") from exc
    if len(raw) != expected or not decoder.eof or decoder.unused_data:
        raise ValueError("native depth payload does not match its declared dimensions")
    return raw
