"""Reference frame endpoints: from a demo, an uploaded image, a video frame or an action package."""

from __future__ import annotations

import json
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from backend import state
from backend.config import PAI_CUBE_DATASET_KEY, SIM_DATASET_KEY
from backend.demos import action_package
from backend.demos.datasets import demo_metadata, demo_source, is_demo_dataset
from backend.demos.export_action import ExportError, export
from backend.search.measurement import reset_search_memory
from backend.vision.analysis import (
    drawn_box_image,
    add_comparison, analyze, analyze_box, analyze_reference, encode_jpeg, encode_mask_overlay, object_box, public,
    reference_preference, reference_visual,
)
from backend.vision.segmentation import gazebo_spray_mask

router = APIRouter()


@router.get("/api/action-packages")
def list_action_packages() -> dict[str, Any]:
    return {"directory": str(action_package.PACKAGES_DIR), "packages": action_package.list_packages()}


class PackageExport(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
    end_s: float = Field(gt=0)
    place_mode: Literal["absolute", "relative"] = "absolute"
    # Marks (demo times) between which the arm changes over from the found object to
    # the demo's path: object held, and at the fixed place (place_mode absolute).
    follow_object_until_s: float | None = Field(default=None, ge=0)
    fixed_place_from_s: float | None = Field(default=None, ge=0)
    threshold: float | None = Field(default=None, ge=0.001, le=10)
    min_iou: float | None = Field(default=None, ge=0, le=1)
    max_scale_error: float | None = Field(default=None, ge=0, le=1)
    radius_cm: float | None = Field(default=None, ge=0.5, le=30)
    max_roll_deg: float | None = Field(default=None, ge=0, le=90)
    overwrite: bool = False


@router.post("/api/action-packages/export")
def export_action_package(request: PackageExport) -> dict[str, Any]:
    """Export the current dataset reference as action package: reference frame,
    YOLOE prompt, actions up to ``end_s`` and the search limits set in the app."""
    with state.reference_lock:
        ref = state.reference
    if ref is None or not is_demo_dataset(ref.get("datasetKey")) or ref.get("demoStartS") is None:
        raise HTTPException(409, "Select a reference frame from a LeRobot dataset first")
    if ref.get("object") is None:
        raise HTTPException(409, "YOLOE found no object in the reference frame; adjust the prompt first")
    source = demo_source(ref["datasetKey"])
    out = action_package.PACKAGES_DIR / request.name
    if out.exists() and not request.overwrite:
        raise HTTPException(409, f"Action package '{request.name}' already exists")
    try:
        export(source.path, out, episode=int(ref.get("episodeIndex", 0)), reference_s=float(ref["demoStartS"]),
               end_s=request.end_s, prompt=ref["prompt"], with_frame=True, force=True,
               place_mode=request.place_mode, arm=source.arm, box=ref.get("promptBox"),
               follow_object_until_s=request.follow_object_until_s, fixed_place_from_s=request.fixed_place_from_s,
               search_limits={"maxLpips": request.threshold, "minIou": request.min_iou,
                              "maxScaleError": request.max_scale_error, "radiusCm": request.radius_cm,
                              "maxRollDeg": request.max_roll_deg})
    except ExportError as exc:
        raise HTTPException(422, str(exc)) from exc
    return next(item for item in action_package.list_packages() if item["name"] == request.name)


@router.post("/api/action-packages/{name}/load")
def load_action_package(name: str) -> dict[str, Any]:
    """Use an exported action package as reference: object, joints and actions."""
    if state.robot_task_lock.locked():
        raise HTTPException(409, "Cannot change the reference while a robot task is running")
    try:
        result = action_package.load_reference(action_package.package_dir(name))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(422, f"Action package '{name}' is incomplete: {exc}") from exc
    frame = result["_frame_array"]
    if result["_visual"] is None and frame is not None and getattr(state.segmenter, "supports_visual", False):
        # Package from before the embedding: take it from the stored object.
        try:
            found = analyze_box(frame, object_box(result["object"]), result["prompt"], drawn=False)
            result.update({key: found[key] for key in ("object", "embedding", "_visual", "_mask_array", "_normalized_array")})
        except ValueError:
            pass  # Keeps searching by text.
    mask = result["_mask_array"]
    if frame is None:
        # Packages without frame.jpg: show the mask on a dark background.
        frame = np.full((result["height"], result["width"], 3), 24, np.uint8)
    overlay = frame.copy()
    green = np.zeros_like(frame)
    green[:, :] = (80, 210, 100)
    overlay[mask > 0] = cv2.addWeighted(frame, 0.68, green, 0.32, 0)[mask > 0]
    if result["promptBox"]:
        overlay = drawn_box_image(frame, mask, result["promptBox"])
    result.update(image=encode_jpeg(overlay), maskOverlay=encode_mask_overlay(mask),
                  normalized=encode_jpeg(result["_normalized_array"]))
    with state.reference_lock:
        if state.robot_task_lock.locked():
            raise HTTPException(409, "Cannot change the reference while a robot task is running")
        state.reference = result
        state.reference_revision += 1
        state.matched_search = None
        state.matched_reference_revision = None
        state.failed_reference_revision = None
        state.failed_motion_revision = None
    if state.camera.source == "usb" and state.camera.set_resolution(int(result["width"]), int(result["height"])):
        reset_search_memory()
    return public(result)


def yoloe_miss_message(prompt: str) -> str:
    return (f'YOLOE found no "{prompt}" in this frame: change the object description '
            '(e.g. a simpler English noun) and press "Apply object", draw a box around the object, or choose another frame')


class ReferencePrompt(BaseModel):
    prompt: str = Field(min_length=1, max_length=100)
    # x0, y0, x1, y1 in pixels of the reference frame: show YOLOE the object; prompt is then its name.
    box: list[float] | None = Field(default=None, min_length=4, max_length=4)


def segment_reference(frame: np.ndarray, prompt: str, box: list[float] | None) -> dict[str, Any]:
    """Segment a reference frame by text or by drawn box."""
    if box is None:
        return analyze_reference(frame, prompt)
    try:
        return analyze_box(frame, box, prompt)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/api/reference/frame")
def reference_frame_image() -> Response:
    """The reference frame without mask, to draw a box on."""
    with state.reference_lock:
        frame = state.reference.get("_frame_array") if state.reference is not None else None
    if frame is None:
        raise HTTPException(404, "This reference has no stored image (action package without frame.jpg): "
                                 "choose the reference frame again")
    ok, png = cv2.imencode(".png", frame)
    if not ok:
        raise HTTPException(500, "Could not encode the reference frame")
    return Response(png.tobytes(), media_type="image/png", headers={"Cache-Control": "no-store"})


@router.post("/api/reference/prompt")
def change_reference_prompt(request: ReferencePrompt) -> dict[str, Any]:
    """Segment the current reference frame again with another text or a drawn box.

    Only the mask and what follows from it change; dataset, episode, time,
    package and search limits stay. If YOLOE finds nothing, the reference
    stays as it was.
    """
    if state.robot_task_lock.locked():
        raise HTTPException(409, "Cannot change the reference while a robot task is running")
    prompt = request.prompt.strip()
    if not prompt:
        raise HTTPException(422, "Object description must be 1 to 100 characters long")
    with state.reference_lock:
        old = state.reference
    if old is None:
        raise HTTPException(404, "No reference image selected")
    frame = old.get("_frame_array")
    if frame is None:
        raise HTTPException(409, "This reference has no stored image (action package without frame.jpg): "
                                 "choose the reference frame again to change the object description")
    if old.get("datasetKey") in {SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY}:
        analysis = analyze(frame, True, prompt, gazebo_spray_mask(frame), None, "Gazebo · red mask")
    else:
        analysis = segment_reference(frame, prompt, request.box)
    if analysis["object"] is None:
        raise HTTPException(422, yoloe_miss_message(prompt))
    result = {**old, **analysis, "_frame_array": frame}
    with state.reference_lock:
        if state.robot_task_lock.locked():
            raise HTTPException(409, "Cannot change the reference while a robot task is running")
        if state.reference is not old:
            raise HTTPException(409, "The reference changed meanwhile: try again")
        state.reference = result
        state.reference_revision += 1
        state.matched_search = None
        state.matched_reference_revision = None
        state.failed_reference_revision = None
        state.failed_motion_revision = None
    reset_search_memory()
    return public(result)


@router.get("/api/reference")
def current_reference() -> dict[str, Any]:
    with state.reference_lock:
        if state.reference is None:
            raise HTTPException(404, "No reference image selected")
        return public(state.reference)


@router.post("/api/reference")
async def set_reference(
    file: UploadFile = File(...), segment: bool = Form(True), prompt: str = Form("spray bottle"),
    dataset_key: str | None = Form(None, alias="datasetKey"),
    demo_start_s: float | None = Form(None, alias="demoStartS"),
    episode_index: int = Form(0, alias="episodeIndex"),
    box: str | None = Form(None, max_length=200),
) -> dict[str, Any]:
    if state.robot_task_lock.locked():
        raise HTTPException(409, "Cannot change the reference image while a robot task is running")
    data = await file.read()
    if len(data) > 25_000_000:
        raise HTTPException(413, "Image is too large")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(422, "Invalid image")
    prompt = prompt.strip()
    if not prompt or len(prompt) > 100:
        raise HTTPException(422, "Object description must be 1 to 100 characters long")
    if dataset_key in {SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY} and segment:
        result = analyze(frame, True, prompt, gazebo_spray_mask(frame), None, "Gazebo · red mask")
    elif box is not None and segment:
        try:
            corners = ReferencePrompt(prompt=prompt, box=json.loads(box)).box
        except ValueError as exc:
            raise HTTPException(422, "The box needs four numbers: x0, y0, x1, y1") from exc
        result = segment_reference(frame, prompt, corners)
    elif segment:
        result = analyze_reference(frame, prompt)
    else:
        result = analyze(frame, False, prompt)
    if dataset_key is not None:
        # One message per cause, so the user sees where the problem comes from.
        if not is_demo_dataset(dataset_key):
            raise HTTPException(422, f"Unknown dataset '{dataset_key}': choose a dataset from the list and load its video again")
        if demo_start_s is None:
            raise HTTPException(422, "The reference frame has no time in the demonstration video")
        if not segment:
            raise HTTPException(422, "Segmentation is switched off: switch it on to use a dataset frame as reference")
        if result["object"] is None:
            if dataset_key in {SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY}:
                raise HTTPException(422, "The Gazebo red mask found no object in this frame: choose another frame")
            raise HTTPException(422, yoloe_miss_message(prompt))
        if not 0 <= demo_start_s < demo_metadata(episode_index, dataset_key)["durationS"]:
            raise HTTPException(422, "Demonstration time is outside the video")
        result["datasetKey"] = dataset_key
        result["arm"] = demo_source(dataset_key).arm
        result["demoStartS"] = demo_start_s
        result["episodeIndex"] = episode_index
    result["_frame_array"] = frame
    with state.reference_lock:
        if state.robot_task_lock.locked():
            raise HTTPException(409, "Cannot change the reference image while a robot task is running")
        state.reference = result
        state.reference_revision += 1
        state.matched_search = None
        state.matched_reference_revision = None
        state.failed_reference_revision = None
        state.failed_motion_revision = None
    if dataset_key is not None and state.camera.source == "usb":
        # A training frame came from this wrist camera: capture live frames in
        # the same mode, so both images share aspect ratio and field of view.
        if state.camera.set_resolution(int(result["width"]), int(result["height"])):
            reset_search_memory()
    return public(result)


@router.post("/api/video-frame")
def video_frame(
    file: UploadFile = File(...),
    prompt: str = Form("spray bottle"),
    segment: bool = Form(True),
) -> dict[str, Any]:
    """Segment one frame of an uploaded video with YOLOE, as the search does per camera frame."""
    prompt = prompt.strip()
    if not prompt or len(prompt) > 100:
        raise HTTPException(422, "Object description must be 1 to 100 characters long")
    data = file.file.read(10_000_001)
    if len(data) > 10_000_000:
        raise HTTPException(413, "Video frame is too large")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(422, "Invalid video frame")
    with state.reference_lock:
        ref = state.reference
    result = analyze(frame, segment, prompt, prefer=reference_preference(frame, ref, prompt),
                     visual=reference_visual(ref, prompt))
    add_comparison(result, prompt)
    return public(result)
