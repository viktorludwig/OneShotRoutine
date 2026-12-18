"""Connect the visual comparison to a caller-provided SO-101 motion adapter."""

from __future__ import annotations

import math
import time
from bisect import bisect_left
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from backend.errors import MotionStopped
from backend.robots.so101.constants import JOINT_APPROACH_STEP, POSE_REACHED_DEG
from backend.demos.replay import DemoAction, load_demo_actions, replay_relative_plan
from backend.search.result import SearchResult
from backend.search.staged_search import SearchLimits, SearchRobot, staged_search
from backend.search.visual_servo import ServoModel

# Camera-direction tolerance for a depth step (the worker's maximum).
DEPTH_ORIENTATION_TOLERANCE_DEG = 8.0


def wrist_image_axes(motion_state: dict) -> tuple[np.ndarray, np.ndarray]:
    """Directions "right" and "down" of the wrist camera image in the base frame.

    Without a calibrated camera pose: the camera is mounted on the gripper so
    that its image right is the gripper frame's -X and its image down is -Y.
    In 80 logged search moves, 76 of 80 moves agreed with that.
    """
    if motion_state.get("cameraPose") is not None:
        pose = np.asarray(motion_state["cameraPose"], dtype=float)
        return pose[:3, 0], pose[:3, 1]
    pose = np.asarray(motion_state["toolPose"], dtype=float)
    return -pose[:3, 0], -pose[:3, 1]


class MotionAdapter(Protocol):
    def end_effector_position_m(self) -> tuple[float, float, float]: ...
    def move_to_position_m(self, position: tuple[float, float, float]) -> None: ...
    def current_joints(self) -> tuple[float, ...]: ...
    def send_action(self, joints: tuple[float, ...]) -> None: ...
    def plan_relative_actions(self, actions: list[tuple[float, ...]],
                              observations: list[tuple[float, ...]], check_collisions: bool = True,
                              absolute_place: bool | None = None) -> dict: ...


def reference_joint_targets(observed: tuple[float, ...], *, gazebo_gripper_degrees: bool = False) -> tuple[float, ...]:
    """Convert a demo observation into the adapter's joint units."""
    if len(observed) != 6 or not all(math.isfinite(value) for value in observed):
        raise ValueError("Invalid joint state in the demonstration")
    values = list(observed)
    if gazebo_gripper_degrees:
        # GazeboRobot exposes its -10..100 degree joint as 0..100.
        values[5] = 100 * (math.radians(values[5]) - math.radians(-10)) / math.radians(110)
    return tuple(values)


def align_reference_roll_opening(
    robot: MotionAdapter,
    observed: tuple[float, ...],
    *,
    gazebo_gripper_degrees: bool = False,
    should_stop: Callable[[], bool] | None = None,
    wait: Callable[[float], None] = time.sleep,
) -> tuple[float, ...]:
    """Set roll and opening before choosing the Cartesian search origin."""
    target = reference_joint_targets(observed, gazebo_gripper_degrees=gazebo_gripper_degrees)
    if not -157.2 <= target[4] <= 162.8 or not 0 <= target[5] <= 100:
        raise ValueError("Reference roll or gripper opening is outside the joint limits")
    current = tuple(robot.current_joints())
    if len(current) != 6:
        raise ValueError("Invalid current joint state")
    # Shoulder, elbow and wrist keep their logical goals. Re-sending their
    # measured (gravity-sagged) values would release the load and lower the arm.
    read_goal = getattr(robot, "commanded_joints", None)
    body = tuple(read_goal()) if read_goal is not None else current
    if len(body) != 6:
        raise ValueError("Invalid joint setpoint")
    steps = max(1, math.ceil(max(abs(target[4] - current[4]), abs(target[5] - current[5])) / JOINT_APPROACH_STEP))
    for index in range(1, steps + 1):
        if should_stop is not None and should_stop():
            raise MotionStopped("Setting the reference joints stopped")
        fraction = index / steps
        command = [*body[:4], current[4], current[5]]
        command[4] += (target[4] - current[4]) * fraction
        command[5] += (target[5] - current[5]) * fraction
        robot.send_action(tuple(command))
        wait(0.2)
    for _ in range(15):
        if should_stop is not None and should_stop():
            raise MotionStopped("Setting the reference joints stopped")
        actual = robot.current_joints()
        if abs(actual[4] - target[4]) <= POSE_REACHED_DEG and abs(actual[5] - target[5]) <= POSE_REACHED_DEG:
            return tuple(actual)
        wait(0.1)
    raise RuntimeError("Reference roll or gripper opening not reached")


def find_matching_pose(
    robot: MotionAdapter,
    measure_visual: Callable[[], dict],
    threshold: float,
    *,
    min_iou: float = 0.5,
    max_scale_error: float = 0.1,
    radius_m: float = 0.03,
    max_roll_deg: float = 15.0,
    should_stop: Callable[[], bool] | None = None,
    model: ServoModel | None = None,
    limits: SearchLimits | None = None,
    log: Callable[..., None] | None = None,
    measure_quick: Callable[[], dict] | None = None,
) -> SearchResult:
    """Move the wrist camera until the object looks as in the reference frame.

    Runs the staged search (focus, perspective, depth). ``model`` carries the
    learned image Jacobian and object distance to the next search for the same
    reference.
    """
    missing = [name for name in ("camera_axis", "move_to_view", "move_to_joints", "move_to_roll_deg")
               if not hasattr(robot, name)]
    if missing:
        raise TypeError(f"Robot does not support the pose search (missing: {', '.join(missing)})")

    def move_within_radius(position: tuple[float, float, float], **options) -> None:
        # Split long moves into straight segments within the worker's 6 cm cap.
        start = np.asarray(robot.end_effector_position_m(), dtype=float)
        goal = np.asarray(position, dtype=float)
        segments = max(1, math.ceil(float(np.linalg.norm(goal - start)) / 0.05))
        for index in range(1, segments):
            robot.move_to_position_m(tuple(float(v) for v in start + (goal - start) * index / segments), **options)
        robot.move_to_position_m(position, **options)

    def move_depth(position: tuple[float, float, float]) -> None:
        # Backing away near the shoulder's servo limit needs elbow and wrist,
        # which tilts the camera a few degrees; the image search corrects it.
        move_within_radius(position, orientation_tolerance_deg=DEPTH_ORIENTATION_TOLERANCE_DEG)

    lock_orientation = getattr(robot, "lock_search_orientation", None)
    clear_orientation = getattr(robot, "clear_search_orientation", None)
    search_robot = SearchRobot(
        position=robot.end_effector_position_m,
        joints=robot.current_joints,
        move_to=move_depth,
        move_to_view=lambda position, axis: robot.move_to_view(position, axis),
        move_to_joints=robot.move_to_joints,
        set_roll=robot.move_to_roll_deg,
        camera_axis=robot.camera_axis,
        lock_orientation=lock_orientation or (lambda: None),
        pan_axis=getattr(robot, "pan_axis", None),
        # Known for the real wrist camera only; in Gazebo the servo probes.
        image_axes=(lambda: wrist_image_axes(robot.motion_state()))
        if getattr(robot, "mode", None) == "hardware" and hasattr(robot, "motion_state") else None,
    )
    try:
        return staged_search(
            search_robot, measure_visual, lpips_threshold=threshold, min_iou=min_iou,
            max_scale_error=max_scale_error,
            limits=limits or SearchLimits(radius_m=radius_m, roll_deg=max_roll_deg),
            model=model, should_stop=should_stop, log=log, measure_quick=measure_quick,
        )
    finally:
        if clear_orientation is not None:
            clear_orientation()


def execute_demo_segment(
    robot: MotionAdapter,
    match: SearchResult | None,
    dataset_dir: Path | None,
    start_s: float,
    end_s: float,
    episode_index: int = 0,
    *,
    should_stop: Callable[[], bool] | None = None,
    settle_grip: bool = False,
    on_preflight_complete: Callable[[], None] | None = None,
    check_collisions: bool = True,
    on_plan: Callable[[dict], None] | None = None,
    actions: tuple[DemoAction, ...] | None = None,
    absolute_place: bool | None = None,
    follow_object_until_s: float | None = None,
    fixed_place_from_s: float | None = None,
) -> int:
    """Play the selected demonstration interval relative to the current pose.

    ``match`` is the pose-search result when one is still valid, else None.
    ``follow_object_until_s``/``fixed_place_from_s``: demo times between which the
    motion changes over from the found object to the demo's own path.
    """
    # ``actions`` from an action package replaces the dataset lookup.
    if actions is None:
        actions = load_demo_actions(dataset_dir, start_s, end_s, episode_index)
    # Only non-default options are passed, so simple adapters need not know them.
    options: dict[str, Any] = {}
    if not check_collisions:
        options["check_collisions"] = False
    if absolute_place is not None:
        options["absolute_place"] = absolute_place
    if follow_object_until_s is not None and fixed_place_from_s is not None and absolute_place is not False:
        times = [item.timestamp_s for item in actions]
        options["place_blend"] = [bisect_left(times, follow_object_until_s),
                                  bisect_left(times, fixed_place_from_s)]
    plan = robot.plan_relative_actions([item.joints for item in actions],
                                      [item.observed_joints for item in actions], **options)
    if on_plan is not None:
        on_plan(plan)
    if on_preflight_complete is not None:
        on_preflight_complete()
    # A plan in the recording's command space is sent without the learned correction.
    send = (lambda joints: robot.send_action(joints, compensate=False)) if plan.get("physical") else robot.send_action
    return replay_relative_plan(match, actions, plan, send, robot.current_joints,
                                should_stop=should_stop, settle_grip=settle_grip)
