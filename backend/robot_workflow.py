"""Connect the visual comparison to a caller-provided SO-101 motion adapter."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable, Protocol

from backend.pose_search import SearchResult, load_demo_actions, replay_relative_plan, search_pose_visual


class MotionAdapter(Protocol):
    def end_effector_position_m(self) -> tuple[float, float, float]: ...
    def move_to_position_m(self, position: tuple[float, float, float]) -> None: ...
    def current_joints(self) -> tuple[float, ...]: ...
    def send_action(self, joints: tuple[float, ...]) -> None: ...
    def plan_relative_actions(self, actions: list[tuple[float, ...]],
                              start_observation: tuple[float, ...]) -> dict: ...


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
    steps = max(1, math.ceil(max(abs(target[4] - current[4]), abs(target[5] - current[5])) / 7))
    for index in range(1, steps + 1):
        if should_stop is not None and should_stop():
            raise RuntimeError("Referenzgelenke einstellen gestoppt")
        fraction = index / steps
        command = list(current)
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
) -> SearchResult:
    """Run a ten-pose visual search around the current end effector position."""
    origin = robot.end_effector_position_m()

    def move_within_radius(position: tuple[float, float, float]) -> None:
        # A search point can be opposite the previous one. Route through the
        # origin so each Cartesian command stays within the worker's 6 cm cap.
        if math.dist(robot.end_effector_position_m(), position) > 0.06:
            robot.move_to_position_m(origin)
        robot.move_to_position_m(position)

    return search_pose_visual(
        origin, move_within_radius,
        measure_visual, threshold, read_position=robot.end_effector_position_m,
        move_roll=getattr(robot, "move_to_roll_deg", None),
        read_roll=(lambda: robot.current_joints()[4]) if hasattr(robot, "move_to_roll_deg") else None,
        min_iou=min_iou, max_scale_error=max_scale_error,
        radius_m=radius_m, max_roll_deg=max_roll_deg,
        seed=seed, should_stop=should_stop,
    )


def execute_demo_segment(
    robot: MotionAdapter,
    match: SearchResult,
    dataset_dir: Path,
    start_s: float,
    end_s: float,
    episode_index: int = 0,
    *,
    should_stop: Callable[[], bool] | None = None,
    settle_grip: bool = False,
    on_preflight_complete: Callable[[], None] | None = None,
) -> int:
    """Play the selected demonstration interval after a successful pose match."""
    actions = load_demo_actions(dataset_dir, start_s, end_s, episode_index)
    plan = robot.plan_relative_actions([item.joints for item in actions], actions[0].observed_joints)
    if on_preflight_complete is not None:
        on_preflight_complete()
    return replay_relative_plan(match, actions, plan, robot.send_action, robot.current_joints,
                                should_stop=should_stop, settle_grip=settle_grip)
