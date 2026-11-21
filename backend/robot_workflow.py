"""Connect the visual comparison to a caller-provided SO-101 motion adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

from backend.pose_search import SearchResult, load_demo_actions, replay_relative_plan, search_pose_turbo


class MotionAdapter(Protocol):
    def end_effector_position_m(self) -> tuple[float, float, float]: ...
    def move_to_position_m(self, position: tuple[float, float, float]) -> None: ...
    def current_joints(self) -> tuple[float, ...]: ...
    def send_action(self, joints: tuple[float, ...]) -> None: ...
    def plan_relative_actions(self, actions: list[tuple[float, ...]],
                              start_observation: tuple[float, ...]) -> dict: ...


def find_matching_pose(
    robot: MotionAdapter,
    measure_lpips: Callable[[], float],
    threshold: float,
    *,
    seed: int | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> SearchResult:
    """Run the ten-pose TuRBO search around the robot's current EE position."""
    return search_pose_turbo(
        robot.end_effector_position_m(), robot.move_to_position_m,
        measure_lpips, threshold, seed=seed, should_stop=should_stop,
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
) -> int:
    """Play the selected demonstration interval after a successful pose match."""
    actions = load_demo_actions(dataset_dir, start_s, end_s, episode_index)
    plan = robot.plan_relative_actions([item.joints for item in actions], actions[0].observed_joints)
    return replay_relative_plan(match, actions, plan, robot.send_action, robot.current_joints,
                                should_stop=should_stop)
