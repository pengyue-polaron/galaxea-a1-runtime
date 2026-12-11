"""Read reference Agent View frames from local LeRobot recordings."""

from __future__ import annotations

import base64
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import BoundedSemaphore
from typing import Any

from galaxea_a1_runtime.configuration.cameras import required_front_roi

FRONT = "observation.images.front"
VIDEO = f"videos/{FRONT}"
EPISODE_COLUMNS = (
    "episode_index",
    "tasks",
    "length",
    f"{VIDEO}/chunk_index",
    f"{VIDEO}/file_index",
    f"{VIDEO}/from_timestamp",
    f"{VIDEO}/to_timestamp",
)


def _episodes(files: list[Path]) -> tuple[dict, ...]:
    import pyarrow.parquet as pq

    rows = [
        row
        for file in files
        for row in pq.ParquetFile(file)
        .read(columns=EPISODE_COLUMNS, use_threads=False)
        .to_pylist()
    ]
    return tuple(sorted(rows, key=lambda row: row["episode_index"]))


class ReferenceFrames:
    def __init__(self, root: Path, crop: list[int]) -> None:
        self.root = root
        self.crop = crop
        self.shape = [crop[3], crop[2], 3]
        self.decode_slots = BoundedSemaphore(2)

    @classmethod
    def from_system(cls, root: Path, system) -> ReferenceFrames:
        crop = required_front_roi(system.cameras)
        return cls(root, [crop.x, crop.y, crop.width, crop.height])

    def _datasets(self) -> dict[str, tuple[Path, dict]]:
        result = {}
        for directory in ("data/reference-datasets", "data/datasets"):
            for candidate in sorted((self.root / directory).glob("*")):
                if candidate.name in result:
                    continue
                dataset = candidate.resolve()
                if not any(
                    dataset.is_relative_to(self.root / parent)
                    for parent in ("data", "outputs")
                ):
                    continue
                try:
                    meta = dataset / "meta"
                    info = json.loads((meta / "info.json").read_text())
                    feature = info["features"][FRONT]
                    if (
                        info["codebase_version"] != "v3.0"
                        or info["total_episodes"] < 1
                        or feature["dtype"] != "video"
                        or feature["shape"] != self.shape
                    ):
                        continue
                    provenance = json.loads((meta / "galaxea_a1.json").read_text())
                    front = next(
                        camera
                        for camera in provenance["cameras"]
                        if camera["feature_key"] == FRONT
                    )
                    if front.get("crop_xywh") == self.crop:
                        result[candidate.name] = (dataset, info)
                except (OSError, ValueError, KeyError, TypeError, StopIteration):
                    continue
        return result

    def query(
        self, dataset: str | None, episode: int | None, frame: int | None
    ) -> dict[str, Any]:
        if dataset is None:
            if episode is not None or frame is not None:
                raise ValueError("Choose a reference dataset first.")
            return {
                "datasets": [
                    {"id": name, "episodes": info["total_episodes"]}
                    for name, (_, info) in self._datasets().items()
                ]
            }
        # Keep native Parquet and video decoders outside the workflow owner.
        if not self.decode_slots.acquire(blocking=False):
            raise ValueError("Reference frames are busy. Try again.")
        try:
            command = [
                sys.executable,
                "-m",
                __name__,
                json.dumps([str(self.root), self.crop, dataset, episode, frame]),
            ]
            try:
                process = subprocess.run(
                    command,
                    capture_output=True,
                    check=True,
                    env={
                        **os.environ,
                        "OPENBLAS_NUM_THREADS": "1",
                        "OMP_NUM_THREADS": "1",
                    },
                    text=True,
                    timeout=5,
                )
                response = json.loads(process.stdout)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                raise RuntimeError("Could not read the reference dataset.") from exc
            if "error" in response:
                raise ValueError(response["error"])
            return response["result"]
        finally:
            self.decode_slots.release()

    def _read(
        self, dataset: str | None, episode: int | None, frame: int | None
    ) -> dict[str, Any]:
        if not isinstance(dataset, str):
            raise ValueError("Invalid reference dataset.")
        selected = self._datasets().get(dataset)
        if selected is None:
            raise ValueError("This dataset has no matching Agent View crop.")
        root, info = selected
        files = []
        for path in sorted((root / "meta/episodes").glob("chunk-*/*.parquet")):
            if not path.resolve().is_relative_to(root):
                raise ValueError("Invalid reference episode metadata.")
            files.append(path)
        rows = _episodes(files)
        if episode is None:
            if frame is not None:
                raise ValueError("Choose a reference episode first.")
            return {
                "episodes": [
                    {
                        "index": row["episode_index"],
                        "frames": row["length"],
                        "task": " / ".join(row["tasks"]),
                    }
                    for row in rows
                    if row["length"] > 0
                ]
            }
        if type(episode) is not int or type(frame) is not int or frame < 0:
            raise ValueError("Invalid reference episode or frame.")
        record = next((row for row in rows if row["episode_index"] == episode), None)
        if record is None or frame >= record["length"]:
            raise ValueError("The frame is outside this episode.")
        relative = info["video_path"].format(
            video_key=FRONT,
            chunk_index=record[f"{VIDEO}/chunk_index"],
            file_index=record[f"{VIDEO}/file_index"],
        )
        video = (root / relative).resolve()
        if not video.is_relative_to(root) or not video.is_file():
            raise ValueError("The episode's Agent View video is unavailable.")
        fps = Fraction(str(info["fps"]))
        if fps <= 0:
            raise ValueError("Invalid Agent View video rate.")
        start = round(Fraction(str(record[f"{VIDEO}/from_timestamp"])) * fps)
        expected = Fraction(start + frame) / fps
        if start < 0 or expected >= Fraction(str(record[f"{VIDEO}/to_timestamp"])):
            raise ValueError("Invalid Agent View video timing.")
        return self._decode(video, expected, fps)

    def _decode(self, video: Path, timestamp: Fraction, fps: Fraction) -> dict:
        import av

        try:
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                stream.thread_count = 1
                if [stream.height, stream.width, 3] != self.shape:
                    raise ValueError("The reference image has a different camera crop.")
                container.seek(
                    int(timestamp / stream.time_base), stream=stream, backward=True
                )
                tolerance = Fraction(1, 2) / fps
                for frame in container.decode(stream):
                    if frame.pts is None:
                        continue
                    delta = frame.pts * frame.time_base - timestamp
                    if delta < -tolerance:
                        continue
                    if delta > tolerance:
                        break
                    image = frame.to_image()
                    buffer = io.BytesIO()
                    image.save(buffer, format="JPEG", quality=90)
                    src = "data:image/jpeg;base64," + base64.b64encode(
                        buffer.getvalue()
                    ).decode("ascii")
                    return {"src": src, "width": image.width, "height": image.height}
        except (av.FFmpegError, IndexError) as exc:
            raise ValueError("Could not decode the episode's Agent View.") from exc
        raise ValueError("The requested reference frame is unavailable.")


def _main() -> None:
    root, crop, dataset, episode, frame = json.loads(sys.argv[1])
    try:
        response = {
            "result": ReferenceFrames(Path(root), crop)._read(dataset, episode, frame)
        }
    except (OSError, RuntimeError, ValueError) as exc:
        response = {"error": str(exc)}
    print(json.dumps(response))


if __name__ == "__main__":
    _main()
