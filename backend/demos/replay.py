"""Recorded demo actions: load a time window from a LeRobot dataset and replay it after a pose match."""

from __future__ import annotations

import json

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from backend.errors import MotionStopped
from backend.robots.so101.constants import POSE_REACHED_DEG
from backend.search.result import SearchResult


@dataclass(frozen=True)
class DemoAction:
    timestamp_s: float
    joints: tuple[float, ...]
    observed_joints: tuple[float, ...]


def pick(values, indices: list[int] | None) -> tuple[float, ...]:
    """The joint values at ``indices`` (all of them for None)."""
    values = list(values)
    return tuple(float(values[index]) for index in indices) if indices is not None else tuple(float(v) for v in values)


def load_demo_actions(
    dataset_dir: Path, start_s: float, end_s: float, episode_index: int = 0, arm: str | None = None
) -> tuple[DemoAction, ...]:
    """Load a selected time interval from one LeRobot episode's action parquet.

    ``arm`` ("left"/"right") keeps only that arm's joints of a two-arm recording.
    """
    import polars as pl

    if not (0 <= start_s < end_s) or episode_index < 0:
        raise ValueError("Invalid time interval")
    files = sorted((dataset_dir / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError("No LeRobot actions found in the dataset")
    frames = pl.concat([pl.read_parquet(p).select("episode_index", "timestamp", "action", "observation.state") for p in files])
    frames = frames.filter(
        (pl.col("episode_index") == episode_index) & (pl.col("timestamp") >= start_s)
        & (pl.col("timestamp") <= end_s)
    ).sort("timestamp")
    action_index = state_index = None
    if arm is not None:
        from backend.demos.datasets import arm_indices

        info = json.loads((dataset_dir / "meta/info.json").read_text())
        action_index, state_index = arm_indices(info, arm, "action"), arm_indices(info, arm, "observation.state")
    actions = tuple(DemoAction(float(row["timestamp"]), pick(row["action"], action_index),
                               pick(row["observation.state"], state_index))
                    for row in frames.iter_rows(named=True))
    if not actions:
        raise ValueError("No actions in the selected time interval")
    return actions


# Largest joint change (degrees, gripper: percent) of an arm that only holds its pose.
IDLE_RANGE = 2.0
# Joint change from one frame to the next that counts as motion.
MOVE_STEP = 0.05


def moving_arms(actions: dict[str, tuple[DemoAction, ...]]) -> list[str]:
    """Arms whose commanded joints change in these rows, the first one to move first."""
    starts = {}
    for arm, rows in actions.items():
        joints = np.asarray([row.joints for row in rows])
        if np.ptp(joints, axis=0).max() > IDLE_RANGE:
            starts[arm] = int(np.flatnonzero(np.abs(np.diff(joints, axis=0)).max(axis=1) > MOVE_STEP)[:1].sum())
    return sorted(starts, key=starts.get)


def arm_segments(actions: dict[str, tuple[DemoAction, ...]]) -> list[tuple[str, int, int]]:
    """Split a two-arm action into (arm, first row, end row), one arm after the other.

    record_switch.py moves one arm at a time. Rows in which both move at once
    cannot be replayed one after the other and raise ValueError.
    """
    arms = moving_arms(actions)
    if not arms:
        return []
    moves = {}
    for arm in arms:
        joints = np.asarray([row.joints for row in actions[arm]])
        moves[arm] = np.r_[False, np.abs(np.diff(joints, axis=0)).max(axis=1) > MOVE_STEP]
    if len(arms) == 2 and np.any(moves[arms[0]] & moves[arms[1]]):
        raise ValueError("Both arms move at the same time in this action; only actions with one arm at a time can be executed")
    count = len(actions[arms[0]])
    segments: list[tuple[str, int, int]] = []
    current, first = arms[0], 0
    for index in range(count):
        for arm in arms:
            if arm != current and moves[arm][index]:
                segments.append((current, first, index))
                current, first = arm, index
    segments.append((current, first, count))
    return segments


def replay_relative_plan(
    search: SearchResult | None,
    actions: tuple[DemoAction, ...],
    plan: dict,
    send_action: Callable[[tuple[float, ...]], None],
    current_joints: Callable[[], tuple[float, ...]],
    *,
    wait: Callable[[float], None] = time.sleep,
    should_stop: Callable[[], bool] | None = None,
    settle_grip: bool = False,
) -> int:
    """Send a preflighted relative IK plan at demonstration timestamps.

    ``search`` may be None to replay from the current pose without a visual
    match; the plan is relative to the measured start joints either way.
    """
    if search is not None and not search.matched:
        raise ValueError("No matching pose found")
    if not actions:
        raise ValueError("No demonstration actions selected")
    targets = plan.get("actions")
    if not isinstance(targets, list) or len(targets) != len(actions):
        raise ValueError("Relative demo plan is incomplete")
    waypoints = plan.get("pre_action_waypoints", {})
    if not isinstance(waypoints, dict):
        raise ValueError("Relative demo intermediate steps are invalid")
    actual = np.asarray(current_joints(), dtype=float)
    planned_start = np.asarray(plan.get("start_joints"), dtype=float)
    if actual.shape != (6,) or planned_start.shape != (6,) or not np.isfinite(actual).all():
        raise ValueError("Invalid joint state")
    if not np.isfinite(planned_start).all() or np.max(np.abs(actual - planned_start)) > POSE_REACHED_DEG:
        raise ValueError("Robot left the planned start pose")
    grip_start = None
    grip_target = None
    grip_release = None
    if settle_grip:
        openings = [float(target[5]) for target in targets]
        first_opening = float(planned_start[5])
        minimum = min(openings)
        if first_opening - minimum >= 12:
            grip_start = next(i for i, opening in enumerate(openings) if opening < first_opening - 2)
            grip_target = minimum
            for i in range(grip_start + 1, len(openings)):
                if openings[i] > minimum + 5 and openings[i] > openings[i - 1] + 1:
                    grip_release = i
                    break

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise MotionStopped("Demonstration motion stopped")

    def await_body(target: tuple[float, ...]) -> None:
        deadline = time.monotonic() + 3
        error = float("inf")
        while time.monotonic() < deadline:
            check_stop()
            error = max(abs(a - b) for a, b in zip(current_joints()[:5], target[:5]))
            if error <= POSE_REACHED_DEG:
                return
            wait(0.08)
        raise RuntimeError(f"Arm did not reach the grasp pose before closing (deviation {error:.1f}°; "
                           f"target {tuple(round(v, 1) for v in target[:5])}; "
                           f"actual {tuple(round(v, 1) for v in current_joints()[:5])})")

    def close_at_pose(body: tuple[float, ...]) -> None:
        assert grip_target is not None
        await_body(body)
        opening = float(current_joints()[5])
        while opening - grip_target > 0.5:
            check_stop()
            opening = max(grip_target, opening - 7)
            send_action((*body[:5], opening))
            wait(0.08)
        deadline = time.monotonic() + 4
        last_opening = float("inf")
        contact_reads = 0
        while time.monotonic() < deadline:
            check_stop()
            measured = current_joints()[5]
            if measured <= grip_target + 12:
                return
            # A grasped object can stop the fingers before the commanded
            # closed angle. The source demo itself settles around 17 degrees.
            contact_reads = contact_reads + 1 if measured <= 25 and abs(measured - last_opening) < 0.3 else 0
            if contact_reads >= 5:
                return
            last_opening = measured
            wait(0.08)
        raise RuntimeError("Gripper did not close before the arm moved")

    start = time.monotonic()
    first_time = actions[0].timestamp_s
    grip_done = False
    for index, (item, target) in enumerate(zip(actions, targets)):
        check_stop()
        delay = item.timestamp_s - first_time - (time.monotonic() - start)
        if delay > 0:
            wait(delay)
        check_stop()
        for waypoint in waypoints.get(str(index), []):
            if len(waypoint) != 6:
                raise ValueError("Relative demo intermediate step is invalid")
            send_action(tuple(waypoint))
            wait(0.15)
            check_stop()
            start = time.monotonic() - (item.timestamp_s - first_time)
        if grip_start is not None and index == grip_start:
            held = (*tuple(target)[:5], float(current_joints()[5]))
            send_action(held)
            close_at_pose(held)
            grip_done = True
            # Keep the recorded motion timing after the gripper has closed.
            start = time.monotonic() - (item.timestamp_s - first_time)
        if grip_release is not None and index >= grip_release:
            grip_done = False
        if grip_done:
            target = (*tuple(target)[:5], grip_target)
        send_action(tuple(target))
    return len(actions)
