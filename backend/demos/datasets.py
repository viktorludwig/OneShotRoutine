"""LeRobot demonstration datasets: discovery, metadata, actions and video matching."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from backend.config import (
    DATASET_DIR,
    DATASET_KEY,
    DATASET_ROOTS,
    LEROBOT_HOME,
    PAI_CUBE_DATASET_DIR,
    PAI_CUBE_DATASET_KEY,
    SIM_DATASET_DIR,
    SIM_DATASET_KEY,
)
from backend.demos import action_package
from backend.demos.replay import DemoAction, load_demo_actions, moving_arms


WRIST_VIDEO_KEY = "observation.images.wrist"
ARMS = ("left", "right")


@dataclass(frozen=True)
class DatasetSource:
    """Where a demonstration's video and joints come from.

    A two-arm XLeRobot recording (bi_so_follower: 12 joints left_*/right_*, cameras
    left/center/right) is one dataset for the user. Internally it has one view per
    arm (key ``<name>:left``/``<name>:right``): that arm's six joints and the camera
    on the same side, which is mounted on that arm's wrist.
    """
    path: Path
    video_key: str = WRIST_VIDEO_KEY
    arm: str | None = None


def _read_info(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads((path / "meta/info.json").read_text())
    except (OSError, ValueError):
        return None


def _complete_dataset(path: Path) -> bool:
    """A LeRobot dataset with at least one episode, actions and videos."""
    info = _read_info(path)
    try:
        return info is not None and int(info.get("total_episodes", 0)) > 0 and (path / "data").is_dir() and (path / "videos").is_dir()
    except (TypeError, ValueError):
        return False


def _joint_names(info: dict[str, Any], feature: str) -> list[str]:
    return list(((info.get("features") or {}).get(feature) or {}).get("names") or [])


def _sources(key: str, path: Path) -> dict[str, DatasetSource]:
    """One source per usable arm of the dataset in ``path``."""
    info = _read_info(path) or {}
    names = _joint_names(info, "action")
    features = info.get("features") or {}
    if names and all(name.split("_", 1)[0] in ARMS for name in names):
        return {f"{key}:{arm}": DatasetSource(path, f"observation.images.{arm}", arm)
                for arm in ARMS if f"observation.images.{arm}" in features}
    return {key: DatasetSource(path)}


def arm_indices(info: dict[str, Any], arm: str | None, feature: str = "action") -> list[int] | None:
    """Positions of one arm's joints in a two-arm action/state vector (None: all joints)."""
    if arm is None:
        return None
    indices = [index for index, name in enumerate(_joint_names(info, feature)) if name.startswith(f"{arm}_")]
    if not indices:
        raise ValueError(f"Dataset has no joints of the {arm} arm")
    return indices


def demo_sources() -> dict[str, DatasetSource]:
    """All usable LeRobot datasets: the fixed ones plus every dataset folder
    next to the default one (e.g. new recordings in tele-test/), in LeRobot's
    recording folder (``HF_LEROBOT_HOME``) and in ``LEROBOT_DATASET_ROOTS``
    (paths separated by ``os.pathsep``)."""
    sources: dict[str, DatasetSource] = {}
    known: set[Path] = set()
    for key, path in ((DATASET_KEY, DATASET_DIR), (SIM_DATASET_KEY, SIM_DATASET_DIR),
                      (PAI_CUBE_DATASET_KEY, PAI_CUBE_DATASET_DIR)):
        if path is not None and path.is_dir():
            sources.update(_sources(key, path))
            known.add(path.resolve())
    roots = ([DATASET_DIR.parent] if DATASET_DIR else []) + [LEROBOT_HOME, *DATASET_ROOTS]
    for root in roots:
        candidates = [root] + (sorted(child for child in root.iterdir() if child.is_dir()) if root.is_dir() else [])
        for path in candidates:
            if path.resolve() in known or not _complete_dataset(path):
                continue
            key = path.name if not any(k.split(":")[0] == path.name for k in sources) else f"{root.name}/{path.name}"
            sources.update(_sources(key, path))
            known.add(path.resolve())
    return sources


def dataset_created_at(path: Path) -> str:
    """When a recording was made (ISO time): the timestamp in its folder name
    (``<name>_YYYYMMDD_HHMMSS``, as lerobot-record and record_switch.py name them),
    else the time its metadata was written."""
    import re
    from datetime import datetime

    match = re.search(r"_(\d{8})_(\d{6})(?:_|$)", path.name)
    if match:
        try:
            return datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S").isoformat()
        except ValueError:
            pass
    try:
        return datetime.fromtimestamp((path / "meta/info.json").stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return ""


def demo_datasets() -> dict[str, Path]:
    return {key: source.path for key, source in demo_sources().items()}


def is_demo_dataset(dataset_key: str | None) -> bool:
    return dataset_key is not None and dataset_key in demo_sources()


def demo_source(dataset_key: str) -> DatasetSource:
    source = demo_sources().get(dataset_key)
    if source is None:
        raise HTTPException(422, "Unknown demonstration dataset")
    return source


def demo_dataset_dir(dataset_key: str) -> Path:
    return demo_source(dataset_key).path


def dataset_actions(dataset_key: str, start_s: float, end_s: float, episode_index: int = 0) -> tuple[Any, ...]:
    """Actions of one episode; for a two-arm recording only the selected arm's joints."""
    source = demo_source(dataset_key)
    return load_demo_actions(source.path, start_s, end_s, episode_index, arm=source.arm)


def base_key(dataset_key: str) -> str:
    """The dataset without the arm view: ``niche2:left`` -> ``niche2``."""
    name, _, arm = dataset_key.rpartition(":")
    return name if name and arm in ARMS else dataset_key


def arm_views(dataset_key: str) -> dict[str, str]:
    """Arm -> view key of a two-arm recording; empty for a single-arm dataset."""
    base, sources = base_key(dataset_key), demo_sources()
    return {arm: f"{base}:{arm}" for arm in ARMS if f"{base}:{arm}" in sources}


@lru_cache(maxsize=64)
def _episode_arms(path: Path, episode_index: int, arms: tuple[str, ...], _version: float) -> tuple[str, ...]:
    return tuple(moving_arms({arm: load_demo_actions(path, 0.0, float("inf"), episode_index, arm=arm) for arm in arms}))


def episode_arms(dataset_key: str, episode_index: int = 0) -> list[str]:
    """Arms that move in the episode of a two-arm recording, the first to move first."""
    views = arm_views(dataset_key)
    if not views:
        return []
    path = demo_source(next(iter(views.values()))).path
    return list(_episode_arms(path, episode_index, tuple(views), (path / "meta/info.json").stat().st_mtime))


def resolve_view(dataset_key: str, episode_index: int = 0) -> str:
    """The view to load for a dataset: the arm that moves first, unless the key names
    the other one and that moves too."""
    views = arm_views(dataset_key)
    if not views:
        return dataset_key
    moving = episode_arms(dataset_key, episode_index)
    if dataset_key in [views[arm] for arm in moving]:
        return dataset_key
    return views[moving[0]] if moving else next(iter(views.values()))


def is_package_reference(ref: dict[str, Any] | None) -> bool:
    return ref is not None and ref.get("_package_dir") is not None


def has_joint_reference(ref: dict[str, Any] | None) -> bool:
    """The reference frame comes with joint data (LeRobot dataset or action package)."""
    return (ref is not None and ref.get("demoStartS") is not None
            and (is_demo_dataset(ref.get("datasetKey")) or is_package_reference(ref)))


def reference_duration(ref: dict[str, Any]) -> float:
    if is_package_reference(ref):
        return float(ref["packageEndS"])
    return demo_metadata(int(ref.get("episodeIndex", 0)), ref["datasetKey"])["durationS"]


def reference_actions_by_arm(ref: dict[str, Any], start_s: float, end_s: float) -> dict[str, tuple[DemoAction, ...]]:
    """Rows of every arm of a two-arm reference; empty for a single SO-101."""
    if is_package_reference(ref):
        package = Path(ref["_package_dir"])
        return {arm: action_package.load_actions(package, start_s, end_s, arm) for arm in action_package.package_arms(package)}
    return {arm: dataset_actions(key, start_s, end_s, int(ref.get("episodeIndex", 0)))
            for arm, key in arm_views(ref["datasetKey"]).items()}


def reference_actions(ref: dict[str, Any], start_s: float, end_s: float) -> tuple[Any, ...]:
    """Demo rows for the reference: from its action package or its LeRobot dataset."""
    if is_package_reference(ref):
        return action_package.load_actions(Path(ref["_package_dir"]), start_s, end_s)
    return dataset_actions(ref["datasetKey"], start_s, end_s, int(ref.get("episodeIndex", 0)))


def demo_metadata(episode_index: int = 0, dataset_key: str = DATASET_KEY) -> dict[str, Any]:
    import polars as pl

    source = demo_source(dataset_key)
    dataset_dir = source.path
    info_path = dataset_dir / "meta/info.json"
    if not info_path.is_file():
        raise HTTPException(404, "LeRobot metadata missing")
    info = json.loads(info_path.read_text())
    if not 0 <= episode_index < info["total_episodes"]:
        raise HTTPException(422, "Episode index is outside the dataset")
    prefix = f"videos/{source.video_key}/"
    columns = ["episode_index", "length"] + [prefix + name for name in
                                              ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    row = None
    for path in sorted((dataset_dir / "meta/episodes").glob("chunk-*/file-*.parquet")):
        matches = pl.read_parquet(path, columns=columns).filter(pl.col("episode_index") == episode_index)
        if not matches.is_empty():
            row = matches.row(0, named=True)
            break
    if row is None:
        raise HTTPException(404, "Episode not found in the LeRobot metadata")
    video_path = dataset_dir / info["video_path"].format(
        video_key=source.video_key,
        chunk_index=row[prefix + "chunk_index"],
        file_index=row[prefix + "file_index"],
    )
    if not video_path.is_file():
        raise HTTPException(404, "LeRobot video for this episode is missing")
    return {"name": dataset_dir.name, "fps": info["fps"],
            "episodeIndex": episode_index, "totalEpisodes": info["total_episodes"],
            "durationS": row["length"] / info["fps"],
            "videoStartS": row[prefix + "from_timestamp"], "videoPath": video_path,
            "arm": source.arm, "camera": source.video_key.rsplit(".", 1)[-1]}


def _sha256_file(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def matching_demo_videos_by_hash(size: int, digest: bytes) -> list[dict[str, Any]]:
    """Return every episode using this exact video file, including its time offset."""
    matches: list[dict[str, Any]] = []
    checked: dict[Path, bool] = {}
    for key in demo_datasets():
        try:
            dataset = demo_dataset_dir(key)
            total = int(json.loads((dataset / "meta/info.json").read_text())["total_episodes"])
        except (HTTPException, OSError, ValueError, KeyError):
            continue
        for episode in range(total):
            try:
                info = demo_metadata(episode, key)
                path = info["videoPath"]
                if path not in checked:
                    checked[path] = path.stat().st_size == size and _sha256_file(path) == digest
                if checked[path]:
                    matches.append({"datasetKey": key, **{name: value for name, value in info.items()
                                                      if name != "videoPath"}})
            except (HTTPException, OSError, ValueError, KeyError):
                continue
    return matches


def matching_demo_videos(path: Path) -> list[dict[str, Any]]:
    return matching_demo_videos_by_hash(path.stat().st_size, _sha256_file(path))
