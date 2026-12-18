"""Action execution endpoint: replay the demo segment from the found pose."""

from __future__ import annotations

import math
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.errors import MotionStopped
from backend import state
from backend.api.robot import check_reference_arm
from backend.config import PAI_CUBE_DATASET_KEY, SIM_DATASET_KEY
from backend.demos.datasets import (
    has_joint_reference, reference_actions, reference_actions_by_arm, reference_duration,
)
from backend.demos.replay import arm_segments, moving_arms
from backend.robots.arms import ARM_PORTS, connected_arms
from backend.robots.motion_diagnostics import record_motion

router = APIRouter()


# The second arm replays from its measured pose; farther off it would miss the object.
SECOND_ARM_TOLERANCE_DEG = 6.0


class ExecuteRequest(BaseModel):
    end_s: float = Field(gt=0, le=3600)
    # UI switch "Collision check"; off only logs URDF self-collisions.
    check_collisions: bool = True


def place_mode_absolute(ref: dict[str, Any]) -> bool | None:
    """Place mode of an action package; None (datasets, old packages) uses the worker default."""
    mode = ref.get("placeMode")
    return None if mode is None else mode == "absolute"


def action_segments(ref: dict[str, Any], start_s: float, end_s: float) -> list[tuple[Any, float, tuple[Any, ...]]]:
    """(robot, start time, rows) in playing order. Usually one segment; a recording in which the
    arms take turns has one per turn. Refuses to start if an arm is missing or the
    second arm is not where the recording had it: nothing corrects its pose visually."""
    rows = reference_actions_by_arm(ref, start_s, end_s)
    moving = moving_arms(rows)
    if not [arm for arm in moving if arm != ref.get("arm")]:
        return [(state.robot, start_s, reference_actions(ref, start_s, end_s))]
    missing = [arm for arm in moving if arm not in connected_arms()]
    if missing:
        raise HTTPException(409, f"This action also moves the {missing[0]} arm: connect {ARM_PORTS[missing[0]][0]}, "
                                 "or end the action before that arm moves")
    for arm in moving:
        if arm == ref.get("arm"):
            continue
        offset = max(abs(a - b) for a, b in zip(state.robots[arm].current_joints()[:5], rows[arm][0].observed_joints[:5]))
        if offset > SECOND_ARM_TOLERANCE_DEG:
            raise HTTPException(409, f"The {arm} arm is {offset:.0f}° away from its recorded start pose: press \"Load reference pose\" first")
    return [(state.robots[arm], rows[arm][first].timestamp_s, rows[arm][first:end])
            for arm, first, end in arm_segments(rows)]


@router.post("/api/robot/execute")
def execute_action(request: ExecuteRequest) -> dict[str, Any]:
    if not state.robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Robot is already running a task")
    try:
        with state.reference_lock:
            ref = state.reference
            result = state.matched_search
            valid_match = result is not None and state.matched_reference_revision == state.reference_revision
        # The demo segment is defined by the reference frame; a pose match is
        # optional. Without one, the segment is replayed from the current pose.
        if not has_joint_reference(ref):
            raise HTTPException(409, "To execute an action, first use a frame from a LeRobot dataset or an action package as reference")
        dataset_key = ref["datasetKey"]
        if dataset_key in {SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY} and getattr(state.robot, "mode", "hardware") != "gazebo":
            raise HTTPException(409, "The Gazebo demonstration may only run in Gazebo mode")
        start_s = float(ref["demoStartS"])
        episode_index = int(ref.get("episodeIndex", 0))
        # The UI's episode length counts frames, one frame past the last row.
        if request.end_s <= start_s or request.end_s > reference_duration(ref) + 0.05:
            raise HTTPException(422, "End time must be after the reference frame and within the demonstration")
        check_reference_arm(ref)
        if not state.robot.connected:
            raise HTTPException(409, "Connect the SO-101 first")
        segments = action_segments(ref, start_s, request.end_s)
        if valid_match and (
                math.dist(state.robot.end_effector_position_m(), result.best.position_m) > 0.005
                or (result.best_joints is not None
                    and max(abs(a - b) for a, b in zip(state.robot.current_joints(), result.best_joints)) > 2)):
            # The arm left the matched pose: still execute, but from where it is now.
            valid_match = False
        if not valid_match:
            result = None
        def consume_match() -> None:
            with state.reference_lock:
                state.matched_search = None
                state.matched_reference_revision = None
        state.begin_robot_task()
        from backend.workflow import execute_demo_segment
        record_motion("execute_start", datasetKey=dataset_key, startS=start_s, endS=request.end_s,
                      checkCollisions=request.check_collisions,
                      fromMatchedPose=result is not None, placeMode=ref.get("placeMode") or "default")
        ignored: list[dict[str, Any]] = []
        earlier_s: list[float] = []

        def note_plan(plan: dict, rows) -> None:
            ignored.extend(plan.get("ignored_collisions") or [])
            if plan.get("earlier_change_over_action"):
                earlier_s.append(round(rows[plan["earlier_change_over_action"] - 1].timestamp_s, 2))

        sent = 0
        for number, (robot, segment_start_s, actions) in enumerate(segments):
            if state.robot_stop_event.is_set():
                raise MotionStopped("Demonstration motion stopped")
            sent += execute_demo_segment(robot, result if number == 0 and robot is state.robot else None,
                                         None, segment_start_s, request.end_s,
                                         episode_index=episode_index, actions=actions,
                                         settle_grip=(dataset_key == PAI_CUBE_DATASET_KEY and state.robot.mode == "gazebo"),
                                         should_stop=state.robot_stop_event.is_set,
                                         on_preflight_complete=consume_match,
                                         check_collisions=request.check_collisions,
                                         absolute_place=place_mode_absolute(ref),
                                         # Only the arm that searched is offset from the demo.
                                         **({"follow_object_until_s": ref["followObjectUntilS"],
                                             "fixed_place_from_s": ref["fixedPlaceFromS"]}
                                            if robot is state.robot and ref.get("fixedPlaceFromS") is not None else {}),
                                         on_plan=lambda plan, rows=actions: note_plan(plan, rows))
        consume_match()
        record_motion("execute_end", actionsSent=sent, checkCollisions=request.check_collisions)
        return {"actionsSent": sent, "fromMatchedPose": result is not None, "ignoredCollisions": ignored,
                "earlierChangeOverS": earlier_s[0] if earlier_s else None}
    except HTTPException:
        raise
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        state.robot_task_lock.release()
