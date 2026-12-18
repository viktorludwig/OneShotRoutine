"""Status and motion log endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend import state
from backend.api.robot import last_follower_port
from backend.robots.arms import connected_arms
from backend.config import ARM_PORTS, DATASET_KEY, FOLLOWER_PORT, GAZEBO_BRIDGE_URL
from backend.robots.motion_diagnostics import LOG_PATH as MOTION_LOG_PATH
from backend.search.measurement import sam2_fallback_enabled

router = APIRouter()


@router.get("/api/status")
def status() -> dict[str, Any]:
    with state.reference_lock:
        match_ready = state.matched_search is not None and state.matched_reference_revision == state.reference_revision
        reference_pose_failed = state.failed_reference_revision == state.reference_revision
        motion_recovery_required = state.failed_motion_revision == state.reference_revision
    return {"cameraIndex": state.camera.index, "cameraDevice": state.camera.device, "cameraPaused": state.camera.paused, "cameraSource": state.camera.source,
            "robotMode": getattr(state.robot, "mode", "hardware"), "referenceLoaded": state.reference is not None,
            "robotConnected": state.robot.connected or bool(connected_arms()), "robotArm": state.robot_arm if state.robot.connected else None,
            "connectedArms": connected_arms(), "robotTaskBusy": state.robot_task_lock.locked(),
            "matchReady": match_ready and state.robot.connected,
            "referencePoseFailed": reference_pose_failed,
            "motionRecoveryRequired": motion_recovery_required,
            "datasetKey": DATASET_KEY, "segmentation": state.segmenter.label, "sam2Fallback": sam2_fallback_enabled(), "defaultFollowerPort": FOLLOWER_PORT or last_follower_port(),
            "gazeboBridgeUrl": GAZEBO_BRIDGE_URL, "armPorts": {arm: port for arm, (port, _) in ARM_PORTS.items()}}


@router.get("/api/robot/diagnostics")
def motion_diagnostics() -> FileResponse:
    if not MOTION_LOG_PATH.is_file():
        raise HTTPException(404, "No motion log yet")
    return FileResponse(MOTION_LOG_PATH, media_type="application/x-ndjson",
                        filename="motion-diagnostics.jsonl")
