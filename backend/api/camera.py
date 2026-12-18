"""Camera endpoints: source, live stream, live frame measured like the pose search."""

from __future__ import annotations

import time
from typing import Any

import cv2
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend import state
from backend.config import CAMERA_LINK_PREFIX
from backend.search.measurement import measure_view, reset_search_memory
from backend.vision.analysis import analyze_camera_frame, prepare_live_frame, public
from backend.vision.camera import camera_links

router = APIRouter()


class CameraSource(BaseModel):
    index: int = Field(default=0, ge=0, le=40)
    # Name of a CAMERA_LINK_PREFIX<name> link (e.g. /dev/camera_right); preferred because it survives USB renumbering.
    device: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,40}$")


@router.get("/api/camera/devices")
def list_camera_devices() -> dict[str, Any]:
    return {"devices": camera_links()}


@router.post("/api/camera/source")
def set_camera_source(source: CameraSource) -> dict[str, Any]:
    if state.robot_task_lock.locked():
        raise HTTPException(409, "Cannot change the camera while a robot task is running")
    if state.robot.connected and state.robot.mode == "gazebo":
        raise HTTPException(409, "Cannot change the Gazebo camera during the simulation")
    if source.device and source.device not in {link["name"] for link in camera_links()}:
        raise HTTPException(404, f"{CAMERA_LINK_PREFIX}{source.device} does not exist (camera unplugged?)")
    state.camera.set_index(source.index, source.device)
    reset_search_memory()
    return {"cameraIndex": state.camera.index, "cameraDevice": state.camera.device}


@router.post("/api/camera/close")
def close_camera() -> dict[str, bool]:
    if state.robot_task_lock.locked():
        raise HTTPException(409, "Cannot close the camera while a robot task is running")
    reset_search_memory()
    state.camera.pause()
    return {"ok": True}


def camera_mjpeg_frames():
    """Send a short-lived stream so development reloads can finish promptly."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        started = time.monotonic()
        try:
            frame = prepare_live_frame(state.camera.frame())
        except HTTPException:
            return
        if frame.shape[1] > 640:
            preview_height = max(1, round(frame.shape[0] * 640 / frame.shape[1]))
            frame = cv2.resize(frame, (640, preview_height), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        payload = jpeg.tobytes()
        yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
               + str(len(payload)).encode() + b"\r\n\r\n" + payload + b"\r\n")
        remaining = 1 / 30 - (time.monotonic() - started)
        if remaining > 0:
            time.sleep(remaining)


@router.get("/api/live-stream")
def live_stream() -> StreamingResponse:
    return StreamingResponse(camera_mjpeg_frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@router.get("/api/live-frame")
def live_frame(segment: bool = True, prompt: str = "spray bottle") -> dict[str, Any]:
    """The live view shows what the robot measures.

    While a pose search runs (started here or by RoboCrew) this returns the
    frame of its last measurement. Otherwise the frames are measured with the
    same code as the search: YOLOE per frame, SAM 2 only for YOLOE misses,
    median over the frames.
    """
    prompt = prompt.strip()
    if not prompt or len(prompt) > 100:
        raise HTTPException(422, "Object description must be 1 to 100 characters long")
    with state.search_progress_lock:
        if state.search_progress["active"]:
            analysis = state.search_progress["analysis"]
            return {**(analysis or {}), "searchActive": True, "searchSequence": state.search_progress["sequence"]}
    if not segment:
        result = analyze_camera_frame(state.camera.frame(), False, prompt)
        result["comparison"] = None
        return public(result)
    with state.reference_lock:
        ref = state.reference
    if ref is None or ref["prompt"] != prompt or ref.get("_mask_array") is None:
        ref = None
    view = measure_view(prompt, ref)
    if view.result is None:
        raise HTTPException(503, "No camera image")
    return public(view.result)
