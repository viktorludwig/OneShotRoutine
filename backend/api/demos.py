"""Demonstration endpoints: datasets, episode video and actions, video URLs."""

from __future__ import annotations

import hashlib
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.config import DATASET_KEY, PAI_CUBE_DATASET_KEY, SIM_DATASET_KEY, VIDEO_CACHE_DIR
from backend.demos import action_package
from backend.demos.datasets import (
    arm_views,
    base_key,
    dataset_actions,
    dataset_created_at,
    demo_metadata,
    demo_sources,
    episode_arms,
    matching_demo_videos,
    matching_demo_videos_by_hash,
    resolve_view,
)
from backend.demos.replay import DemoAction, moving_arms
from backend.demos.url_videos import VIDEO_TYPES, VideoImportError, cached_video_path, import_video_url

router = APIRouter()


class VideoUrlRequest(BaseModel):
    url: str = Field(min_length=8, max_length=4096)


@router.post("/api/video-url")
def load_video_url(request: VideoUrlRequest) -> dict[str, Any]:
    try:
        video_id, path, name = import_video_url(request.url, VIDEO_CACHE_DIR)
    except VideoImportError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"videoUrl": f"/api/video-url/{video_id}", "name": name,
            "demoMatches": matching_demo_videos(path)}


@router.post("/api/demo/identify-video")
async def identify_demo_video(file: UploadFile = File(...)) -> dict[str, Any]:
    """Match a browser-selected video to local LeRobot files by exact content."""
    digest = hashlib.sha256()
    size = 0
    while chunk := await file.read(1024 * 1024):
        size += len(chunk)
        if size > 512 * 1024 * 1024:
            raise HTTPException(413, "Video is too large")
        digest.update(chunk)
    return {"demoMatches": matching_demo_videos_by_hash(size, digest.digest())}


@router.get("/api/video-url/{video_id}")
def serve_video_url(video_id: str) -> FileResponse:
    try:
        path = cached_video_path(video_id, VIDEO_CACHE_DIR)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return FileResponse(path, media_type=VIDEO_TYPES[path.suffix])


@router.get("/api/demo/datasets")
def list_demo_datasets() -> dict[str, Any]:
    labels = {SIM_DATASET_KEY: "Gazebo action demo", PAI_CUBE_DATASET_KEY: "ROS PAI · cube (wrist)"}
    entries: dict[str, dict[str, Any]] = {}
    for key, source in demo_sources().items():
        key = base_key(key) if source.arm else key  # One entry for both arms.
        entries.setdefault(key, {"key": key, "path": str(source.path), "label": labels.get(key, key),
                                 "createdAt": dataset_created_at(source.path)})
    # Newest recording first.
    return {"datasets": sorted(entries.values(), key=lambda entry: (entry["createdAt"], entry["key"]), reverse=True)}


@router.get("/api/demo/info")
def demo_info(episode_index: int = 0, dataset_key: str = DATASET_KEY) -> dict[str, Any]:
    """Episode data. ``dataset_key`` may name a two-arm recording as a whole: the
    answer's ``datasetKey`` is then the view of the arm that moves first."""
    dataset_key = resolve_view(dataset_key, episode_index)
    info = demo_metadata(episode_index, dataset_key)
    return {**{key: value for key, value in info.items() if key != "videoPath"},
            "datasetKey": dataset_key, "movingArms": episode_arms(dataset_key, episode_index)}


@router.get("/api/demo/video")
def demo_video(episode_index: int = 0, dataset_key: str = DATASET_KEY) -> FileResponse:
    return FileResponse(demo_metadata(episode_index, dataset_key)["videoPath"], media_type="video/mp4")


def grasp_times(actions: tuple[DemoAction, ...]) -> dict[str, Any]:
    """The marks the gripper shows: object held, and the change-over finished
    (None: never put down, the arm follows the object to the end)."""
    import numpy as np

    from backend.robots.so101.replay_planning import automatic_marks

    held, fixed = automatic_marks(np.asarray([row.joints[5] for row in actions]))
    return {"followObjectUntilS": None if held is None else actions[held].timestamp_s,
            "fixedPlaceFromS": None if fixed is None else actions[fixed].timestamp_s}


@router.get("/api/demo/actions")
def demo_actions(start_s: float, end_s: float, episode_index: int = 0, dataset_key: str = DATASET_KEY) -> dict[str, Any]:
    if dataset_key.startswith(action_package.PACKAGE_KEY_PREFIX):
        try:
            package = action_package.package_dir(dataset_key.removeprefix(action_package.PACKAGE_KEY_PREFIX))
            actions = action_package.load_actions(package, start_s, end_s)
            arms = moving_arms({arm: action_package.load_actions(package, start_s, end_s, arm)
                                for arm in action_package.package_arms(package)})
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"count": len(actions), "firstS": actions[0].timestamp_s, "lastS": actions[-1].timestamp_s, "movingArms": arms,
                **grasp_times(actions)}
    if not 0 <= start_s < end_s <= demo_metadata(episode_index, dataset_key)["durationS"]:
        raise HTTPException(422, "Invalid demonstration interval")
    try:
        actions = dataset_actions(dataset_key, start_s, end_s, episode_index)
        arms = moving_arms({arm: dataset_actions(key, start_s, end_s, episode_index)
                            for arm, key in arm_views(dataset_key).items()})
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"count": len(actions), "firstS": actions[0].timestamp_s,
            "lastS": actions[-1].timestamp_s, "movingArms": arms, **grasp_times(actions)}
