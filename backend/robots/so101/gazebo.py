"""LeRobot-shaped robot that talks to the Gazebo ROS 2 gateway instead of servos."""

from __future__ import annotations

import json
import math
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from backend.robots.so101.constants import GRIPPER_MAX_RAD, GRIPPER_MIN_RAD, JOINT_NAMES


class GazeboRobot:
    """LeRobot-shaped interface backed by the local ROS 2 Gazebo gateway."""

    def __init__(self, bridge_url: str) -> None:
        self.bridge_url = bridge_url.rstrip("/")
        self.is_connected = True
        self.gripper_degrees = False

    def _request(self, path: str, payload: dict | None = None) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(self.bridge_url + path, data=data,
                          headers={"Content-Type": "application/json"} if data else {})
        try:
            with urlopen(request, timeout=4) as response:
                return json.load(response)
        except HTTPError as exc:
            try:
                detail = json.load(exc).get("error", str(exc))
            except (ValueError, OSError):
                detail = str(exc)
            raise RuntimeError(f"Gazebo-Bridge: {detail}") from exc

    def get_observation(self) -> dict[str, float]:
        state = self._request("/state")
        joints = state["joints_rad"]
        result = {f"{name}.pos": math.degrees(joints[name]) for name in JOINT_NAMES}
        result["gripper.pos"] = (math.degrees(joints["gripper"]) if self.gripper_degrees else
                                 100 * (joints["gripper"] - GRIPPER_MIN_RAD) / (GRIPPER_MAX_RAD - GRIPPER_MIN_RAD))
        return result

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        joints = {name: math.radians(action[f"{name}.pos"]) for name in JOINT_NAMES}
        joints["gripper"] = (math.radians(action["gripper.pos"]) if self.gripper_degrees else
                             GRIPPER_MIN_RAD + float(action["gripper.pos"]) / 100 * (GRIPPER_MAX_RAD - GRIPPER_MIN_RAD))
        self._request("/command", {"joints_rad": joints})
        return action

    def disconnect(self) -> None:
        self.is_connected = False
