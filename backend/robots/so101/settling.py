"""Wait until measured joints or the end effector stop moving."""

from __future__ import annotations

import math
import time
from typing import Callable

from backend.errors import JointTargetNotReached


def wait_for_position(
    read_position: Callable[[], list[float]],
    target: list[float],
    *,
    timeout_s: float = 4.0,
    target_tolerance_m: float = 0.005,
    quiet_tolerance_m: float = 0.001,
    require_target: bool = True,
    clock: Callable[[], float] = time.monotonic,
    wait: Callable[[float], None] = time.sleep,
) -> list[float]:
    """Accept a settled measured pose; the visual search uses that pose, not the command."""
    deadline = clock() + timeout_s
    stable_reads = 0
    previous: list[float] | None = None
    best_error = math.inf
    last_error = math.inf
    last_motion = math.inf
    while clock() < deadline:
        actual = [float(value) for value in read_position()]
        if len(actual) != 3 or not all(math.isfinite(value) for value in actual):
            raise RuntimeError("SO-101 returned no valid end-effector position")
        last_error = math.dist(actual, target)
        best_error = min(best_error, last_error)
        last_motion = math.dist(actual, previous) if previous is not None else math.inf
        if last_motion <= quiet_tolerance_m:
            stable_reads += 1
        else:
            stable_reads = 0
        if stable_reads >= 3 and (not require_target or last_error <= target_tolerance_m):
            return actual
        previous = actual
        wait(0.1)
    reason = ("SO-101 did not settle within 5 mm of the target" if require_target
              else "SO-101 end effector did not settle")
    raise RuntimeError(
        reason + " "
        f"(best distance {best_error * 1000:.1f} mm, last {last_error * 1000:.1f} mm, "
        f"last motion {last_motion * 1000:.1f} mm)"
    )


def wait_for_joint_settle(
    read_joints: Callable[[], list[float]],
    *,
    target: list[float] | None = None,
    target_tolerance_deg: float = 0.5,
    timeout_s: float = 1.5,
    clock: Callable[[], float] = time.monotonic,
    wait: Callable[[float], None] = time.sleep,
) -> list[float]:
    """Wait for quiet encoders, and for the joint goal when one was sent."""
    deadline = clock() + timeout_s
    previous: list[float] | None = None
    quiet_reads = 0
    best_error = math.inf
    while clock() < deadline:
        actual = [float(value) for value in read_joints()]
        if len(actual) != 6 or not all(math.isfinite(value) for value in actual):
            raise RuntimeError("SO-101 returned no valid joint state")
        if previous is not None and max(abs(a - b) for a, b in zip(actual, previous)) <= 0.25:
            quiet_reads += 1
        else:
            quiet_reads = 0
        error = max(abs(a - b) for a, b in zip(actual, target)) if target is not None else 0.0
        best_error = min(best_error, error)
        if quiet_reads >= 3 and error <= target_tolerance_deg:
            return actual
        previous = actual
        wait(0.08)
    if target is not None and best_error > target_tolerance_deg:
        raise RuntimeError(
            f"SO-101 did not reach the joint target (best error {best_error:.2f}°, "
            f"limit {target_tolerance_deg:.2f}°)"
        )
    raise JointTargetNotReached("SO-101 joints did not settle after the intermediate step")
