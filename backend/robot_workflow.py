"""Connect the visual comparison to a caller-provided SO-101 motion adapter."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from backend.pose_search import DemoAction, SearchResult, load_demo_actions, replay_relative_plan, search_pose_visual
from backend.staged_search import SearchLimits, SearchRobot, staged_search
from backend.visual_servo import PRIOR_REFERENCE_DISTANCE_M, ServoModel, servo_to_reference

# Camera-direction tolerance for a depth step (the worker's maximum).
DEPTH_ORIENTATION_TOLERANCE_DEG = 8.0


class MotionAdapter(Protocol):
    def end_effector_position_m(self) -> tuple[float, float, float]: ...
    def move_to_position_m(self, position: tuple[float, float, float]) -> None: ...
    def current_joints(self) -> tuple[float, ...]: ...
    def send_action(self, joints: tuple[float, ...]) -> None: ...
    def plan_relative_actions(self, actions: list[tuple[float, ...]],
                              start_observation: tuple[float, ...], check_collisions: bool = True) -> dict: ...


def reference_joint_targets(observed: tuple[float, ...], *, gazebo_gripper_degrees: bool = False) -> tuple[float, ...]:
    """Convert a demo observation into the adapter's joint units."""
    if len(observed) != 6 or not all(math.isfinite(value) for value in observed):
        raise ValueError("Ungültiger Gelenkzustand der Demonstration")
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
        raise ValueError("Referenz-Roll oder Greiferöffnung liegt außerhalb der Gelenkgrenzen")
    current = tuple(robot.current_joints())
    if len(current) != 6:
        raise ValueError("Ungültiger aktueller Gelenkzustand")
    # Shoulder, elbow and wrist keep their logical goals. Re-sending their
    # measured (gravity-sagged) values would release the load and lower the arm.
    read_goal = getattr(robot, "commanded_joints", None)
    body = tuple(read_goal()) if read_goal is not None else current
    if len(body) != 6:
        raise ValueError("Ungültiger Gelenksollwert")
    steps = max(1, math.ceil(max(abs(target[4] - current[4]), abs(target[5] - current[5])) / 7))
    for index in range(1, steps + 1):
        if should_stop is not None and should_stop():
            raise RuntimeError("Referenzgelenke einstellen gestoppt")
        fraction = index / steps
        command = [*body[:4], current[4], current[5]]
        command[4] += (target[4] - current[4]) * fraction
        command[5] += (target[5] - current[5]) * fraction
        robot.send_action(tuple(command))
        wait(0.2)
    for _ in range(15):
        if should_stop is not None and should_stop():
            raise RuntimeError("Referenzgelenke einstellen gestoppt")
        actual = robot.current_joints()
        if abs(actual[4] - target[4]) <= 2 and abs(actual[5] - target[5]) <= 2:
            return tuple(actual)
        wait(0.1)
    raise RuntimeError("Referenz-Roll oder Greiferöffnung wurde nicht erreicht")


def find_matching_pose(
    robot: MotionAdapter,
    measure_visual: Callable[[], dict],
    threshold: float,
    *,
    min_iou: float = 0.5,
    max_scale_error: float = 0.1,
    radius_m: float = 0.03,
    max_roll_deg: float = 15.0,
    seed: int | None = None,
    should_stop: Callable[[], bool] | None = None,
    servo_radius_m: float = 0.08,
    model: ServoModel | None = None,
    limits: SearchLimits | None = None,
    log: Callable[..., None] | None = None,
) -> SearchResult:
    """Centre and scale the object by visual servoing, then refine the view.

    The servo stage may move up to ``servo_radius_m`` from the current pose;
    the fine search (perspective, roll, match confirmation) then works within
    ``radius_m`` around the servo result. ``model`` carries the learned image
    Jacobian and object distance to the next search for the same reference.
    """
    origin = robot.end_effector_position_m()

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
    if all(hasattr(robot, name) for name in ("camera_axis", "move_to_view", "move_to_joints", "move_to_roll_deg")):
        # Staged search: focus -> perspective -> depth, repeated until all match.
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
        )
        try:
            return staged_search(
                search_robot, measure_visual, lpips_threshold=threshold, min_iou=min_iou,
                max_scale_error=max_scale_error, limits=limits or SearchLimits(radius_m=radius_m,
                                                                                roll_deg=max_roll_deg),
                model=model, should_stop=should_stop, log=log,
            )
        finally:
            if clear_orientation is not None:
                clear_orientation()
    if lock_orientation is not None:
        lock_orientation()
    try:
        read_axis = getattr(robot, "camera_axis", None)
        view_axis = tuple(read_axis()) if read_axis is not None else None
        servo_model = model if model is not None else ServoModel()
        if view_axis is not None and servo_radius_m > 0:
            servo_to_reference(
                origin, move_depth, measure_visual, robot.end_effector_position_m,
                view_axis=view_axis, model=servo_model, radius_m=servo_radius_m,
                scale_tolerance=max_scale_error, should_stop=should_stop,
            )
            origin = robot.end_effector_position_m()
        return search_pose_visual(
            origin, move_within_radius,
            measure_visual, threshold, read_position=robot.end_effector_position_m,
            move_roll=getattr(robot, "move_to_roll_deg", None),
            read_roll=(lambda: robot.current_joints()[4]) if hasattr(robot, "move_to_roll_deg") else None,
            min_iou=min_iou, max_scale_error=max_scale_error,
            radius_m=radius_m, max_roll_deg=max_roll_deg,
            seed=seed, should_stop=should_stop,
            view_axis=view_axis, move_depth=move_depth if view_axis is not None else None,
            prior_distance_m=servo_model.reference_distance_m or PRIOR_REFERENCE_DISTANCE_M,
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
) -> int:
    """Play the selected demonstration interval relative to the current pose.

    ``match`` is the pose-search result when one is still valid, else None.
    """
    # ``actions`` from an action package replaces the dataset lookup.
    if actions is None:
        actions = load_demo_actions(dataset_dir, start_s, end_s, episode_index)
    if check_collisions:
        plan = robot.plan_relative_actions([item.joints for item in actions], actions[0].observed_joints)
    else:
        plan = robot.plan_relative_actions([item.joints for item in actions], actions[0].observed_joints,
                                           check_collisions=False)
    if on_plan is not None:
        on_plan(plan)
    if on_preflight_complete is not None:
        on_preflight_complete()
    return replay_relative_plan(match, actions, plan, robot.send_action, robot.current_joints,
                                should_stop=should_stop, settle_grip=settle_grip)
