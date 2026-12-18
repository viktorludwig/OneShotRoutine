"""The two XLeRobot arms: which are connected and which one a task drives.

``state.robot`` is the arm the pose search and reference pose use. With two arms,
``state.robots`` holds every connected one; a reference switches ``state.robot`` to
the arm it was recorded with. Switching never disconnects an arm: without torque
it would drop.
"""

from __future__ import annotations

import os
from typing import Any

from backend import state

ARMS = ("left", "right")
from backend.config import ARM_PORTS  # device link -> calibration id, as in scripts/record_switch.py


def arm_of_port(port: str) -> str | None:
    """"left"/"right" for a port that is one of the two arms, also as /dev/ttyACM*."""
    for arm, (link, _) in ARM_PORTS.items():
        if port == link or (os.path.exists(link) and os.path.realpath(port) == os.path.realpath(link)):
            return arm
    return None


def connected_arms() -> list[str]:
    return [arm for arm in ARMS if arm in state.robots and state.robots[arm].connected]


def connect_arm(arm: str, port: str | None = None, robot_id: str | None = None,
                urdf_path: str | None = None) -> dict[str, Any]:
    """Connect one arm next to those already connected and make it the active one."""
    if arm in connected_arms():
        activate_arm(arm)
        return {}
    link, calibration = ARM_PORTS[arm]
    # The idle default robot is reused; a connected one belongs to the other arm.
    robot = state.robot if not state.robot.connected else type(state.robot)()
    result = robot.connect(port or link, robot_id or calibration, urdf_path, gazebo_url=None)
    state.robots[arm] = robot
    activate_arm(arm)
    return result or {}


def activate_arm(arm: str | None) -> bool:
    """Make ``arm`` the one ``state.robot`` refers to; False if it is not connected."""
    if arm is None or arm not in connected_arms():
        return False
    state.robot, state.robot_arm = state.robots[arm], arm
    return True


def close_robots(keep_torque: bool = False) -> None:
    """Disconnect every arm, also when one of them fails to close."""
    robots = [state.robot, *(robot for robot in state.robots.values() if robot is not state.robot)]
    state.robots.clear()
    state.robot_arm = None
    errors = []
    for robot in robots:
        try:
            robot.close(keep_torque=keep_torque)
        except (RuntimeError, OSError) as exc:
            errors.append(exc)
    if errors:
        raise errors[0]
