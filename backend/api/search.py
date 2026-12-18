"""Pose search endpoint and its progress."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.errors import MotionLimitError
from backend import state
from backend.api.robot import check_reference_arm, check_reference_camera
from backend.config import PAI_CUBE_DATASET_KEY
from backend.demos.datasets import has_joint_reference, reference_actions, reference_duration
from backend.robots.motion_diagnostics import record_motion
from backend.search.measurement import measure_current_visual, reset_search_memory, yoloe_warning

router = APIRouter()


class SearchRequest(BaseModel):
    threshold: float = Field(gt=0, le=10)
    # The real SO-101 reached at most IoU 0.85 at the right pose (mask noise ±0.05).
    min_iou: float = Field(default=0.8, ge=0, le=1)
    max_scale_error: float = Field(default=0.1, ge=0, le=1)
    # Generous search limits: only joint limits, path checks and the stop
    # button bound the arm; these keep a lost search from running forever.
    radius_cm: float = Field(default=15.0, ge=0.5, le=30.0)
    max_roll_deg: float = Field(default=45.0, ge=0, le=90.0)
    orbit_deg: float = Field(default=30.0, ge=0, le=60.0)
    max_measurements: int = Field(default=60, ge=5, le=300)
    max_time_s: float = Field(default=360.0, ge=30, le=1800)


@router.post("/api/robot/search")
def search_pose(request: SearchRequest) -> dict[str, Any]:
    if not state.robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Robot is already running a task")
    revision: int | None = None
    try:
        with state.search_progress_lock:
            state.search_progress.update(active=True, sequence=0, analysis=None)
        reset_search_memory()
        state.begin_robot_task()
        with state.reference_lock:
            ref = state.reference
            revision = state.reference_revision
            state.matched_search = None
            state.matched_reference_revision = None
        if ref is None or ref.get("object") is None or ref.get("_mask_array") is None:
            raise HTTPException(409, "Select a segmented reference image first")
        # A search may always start from the current pose, also after a failed
        # reference pose or XYZ move; the arm now holds its last verified goal.
        check_reference_arm(ref)
        if not state.robot.connected:
            raise HTTPException(409, "Connect the SO-101 first")
        check_reference_camera(ref)
        dataset_key = ref.get("datasetKey")
        if state.robot.mode == "gazebo":
            state.robot.configure_gazebo_profile("ros-pai-cube" if dataset_key == PAI_CUBE_DATASET_KEY else "default")
        state.robot.sync_command_state()
        prompt = ref["prompt"]
        from backend.workflow import align_reference_roll_opening, find_matching_pose
        if has_joint_reference(ref):
            start_s = float(ref["demoStartS"])
            actions = reference_actions(ref, start_s, min(start_s + 0.1, reference_duration(ref)))
            align_reference_roll_opening(
                state.robot, actions[0].observed_joints,
                gazebo_gripper_degrees=False,
                should_stop=state.robot_stop_event.is_set,
            )
        from backend.search.staged_search import SearchLimits
        from backend.search.visual_servo import ServoModel
        with state.reference_lock:
            # Keep what earlier searches learned for this reference image only.
            for stale in [key for key in state.servo_models if key != revision]:
                del state.servo_models[stale]
            servo_model = state.servo_models.setdefault(revision, ServoModel())
        result = find_matching_pose(state.robot, lambda: measure_current_visual(prompt, should_stop=state.robot_stop_event.is_set),
                                    request.threshold,
                                    min_iou=request.min_iou, max_scale_error=request.max_scale_error,
                                    radius_m=request.radius_cm / 100, max_roll_deg=request.max_roll_deg,
                                    should_stop=state.robot_stop_event.is_set, model=servo_model,
                                    measure_quick=lambda: measure_current_visual(
                                        prompt, should_stop=state.robot_stop_event.is_set, quick=True),
                                    limits=SearchLimits(radius_m=request.radius_cm / 100,
                                                        max_measurements=request.max_measurements,
                                                        max_time_s=request.max_time_s,
                                                        orbit_deg=request.orbit_deg,
                                                        roll_deg=request.max_roll_deg),
                                    log=record_motion)
        if result.stop_reason and any(reason in result.stop_reason for reason in
                                      ("xyz target", "xyz path", "joint target", "so-101 joints")):
            with state.reference_lock:
                if state.reference_revision == revision:
                    state.failed_motion_revision = revision
        if result.matched:
            result = replace(result, best_joints=tuple(state.robot.current_joints()))
            with state.reference_lock:
                if state.reference_revision != revision:
                    raise HTTPException(409, "Reference image changed during the search")
                state.matched_search = result
                state.matched_reference_revision = revision
        return {"matched": result.matched, "stopReason": result.stop_reason,
                # JSON has no infinity: no valid measurement gives no score.
                "bestDistance": result.best.distance if math.isfinite(result.best.distance) else None,
                "bestMetrics": result.best.metrics, "lastPhase": result.trials[-1].phase if result.trials else "start",
                "bestPositionM": result.best.position_m, "trials": len(result.trials),
                "trialDetails": [{"positionM": trial.position_m, "score": trial.distance,
                                  "phase": trial.phase, "rollDeg": trial.roll_deg,
                                  "metrics": trial.metrics} for trial in result.trials],
                "matchReady": result.matched, **yoloe_warning(),
                "motionRecoveryRequired": state.failed_motion_revision == revision}
    except HTTPException:
        raise
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        if isinstance(exc, MotionLimitError):
            with state.reference_lock:
                if state.reference_revision == revision:
                    state.failed_motion_revision = revision
        raise HTTPException(422, str(exc)) from exc
    finally:
        with state.search_progress_lock:
            state.search_progress["active"] = False
        state.robot_task_lock.release()


@router.get("/api/robot/search/progress")
def get_search_progress(since: int = 0) -> dict[str, Any]:
    with state.search_progress_lock:
        return {"active": state.search_progress["active"], "sequence": state.search_progress["sequence"],
                "analysis": state.search_progress["analysis"] if state.search_progress["active"] and state.search_progress["sequence"] > since else None,
                **yoloe_warning()}
