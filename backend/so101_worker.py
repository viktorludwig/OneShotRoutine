"""SO-101 hardware process, run with the Python environment containing LeRobot.

JSON lines on stdin/stdout isolate LeRobot's Python 3.12 dependencies from the
FastAPI/image-model environment. Diagnostics go to stderr.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ALL_NAMES = (*JOINT_NAMES, "gripper")
BODY_LIMITS_DEG = ((-110, 110), (-100, 100), (-96.8, 96.8),
                   (-95, 95), (-157.2, 162.8))
GRIPPER_MIN_RAD = -0.174533
GRIPPER_MAX_RAD = 1.74533


class GazeboRobot:
    """LeRobot-shaped interface backed by the local ROS 2 Gazebo gateway."""

    def __init__(self, bridge_url: str) -> None:
        self.bridge_url = bridge_url.rstrip("/")
        self.is_connected = True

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
        result["gripper.pos"] = 100 * (joints["gripper"] - GRIPPER_MIN_RAD) / (GRIPPER_MAX_RAD - GRIPPER_MIN_RAD)
        return result

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        joints = {name: math.radians(action[f"{name}.pos"]) for name in JOINT_NAMES}
        joints["gripper"] = GRIPPER_MIN_RAD + float(action["gripper.pos"]) / 100 * (GRIPPER_MAX_RAD - GRIPPER_MIN_RAD)
        self._request("/command", {"joints_rad": joints})
        return action

    def disconnect(self) -> None:
        self.is_connected = False


class SO101Hardware:
    def __init__(self) -> None:
        self.robot = None
        self.kinematics = None
        self.last_command = None

    def _urdf(self, supplied: str | None) -> str:
        if supplied:
            # Keep the Hugging Face snapshot path: resolving its URDF symlink
            # moves it into blobs/ and breaks relative mesh references.
            path = Path(supplied).expanduser().absolute()
            if not path.is_file():
                raise FileNotFoundError(f"URDF nicht gefunden: {path}")
            return str(path)
        from huggingface_hub import snapshot_download

        try:
            root = snapshot_download(
                "lerobot/robot-urdfs", repo_type="dataset", allow_patterns="so101/*",
                local_files_only=True,
            )
        except Exception:
            root = snapshot_download(
                "lerobot/robot-urdfs", repo_type="dataset", allow_patterns="so101/*"
            )
        return str(Path(root) / "so101/so101_new_calib.urdf")

    def connect(self, port: str, robot_id: str, urdf_path: str | None = None) -> dict:
        if self.robot is not None:
            raise RuntimeError("Roboter ist bereits verbunden")
        from lerobot.model.kinematics import RobotKinematics
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

        kinematics = RobotKinematics(
            self._urdf(urdf_path), target_frame_name="gripper_frame_link",
            joint_names=list(JOINT_NAMES),
        )
        robot = SOFollower(SOFollowerRobotConfig(port=port, id=robot_id, use_degrees=True))
        try:
            robot.connect(calibrate=False)
            if not robot.is_calibrated:
                raise RuntimeError("SO-101 ist nicht kalibriert; zuerst mit LeRobot kalibrieren")
            self.robot = robot
            self.kinematics = kinematics
            self.last_command = self.current_joints()
            return {"joints": self.last_command, "position_m": self.end_effector_position_m()}
        except Exception:
            if robot.is_connected:
                robot.disconnect()
            raise

    def disconnect(self) -> None:
        if self.robot is not None:
            self.robot.disconnect()
        self.robot = self.kinematics = self.last_command = None

    def connect_gazebo(self, bridge_url: str, urdf_path: str | None = None) -> dict:
        if self.robot is not None:
            raise RuntimeError("Roboter ist bereits verbunden")
        from lerobot.model.kinematics import RobotKinematics
        kinematics = RobotKinematics(
            self._urdf(urdf_path), target_frame_name="gripper_frame_link",
            joint_names=list(JOINT_NAMES),
        )
        robot = GazeboRobot(bridge_url)
        robot.get_observation()
        self.robot = robot
        self.kinematics = kinematics
        self.last_command = self.current_joints()
        return {"joints": self.last_command, "position_m": self.end_effector_position_m()}

    def current_joints(self) -> list[float]:
        if self.robot is None:
            raise RuntimeError("SO-101 ist nicht verbunden")
        observation = self.robot.get_observation()
        return [float(observation[f"{name}.pos"]) for name in ALL_NAMES]

    def end_effector_position_m(self) -> list[float]:
        joints = self.current_joints()
        pose = self.kinematics.forward_kinematics(np.asarray(joints))
        return [float(v) for v in pose[:3, 3]]

    def _send(self, target: list[float], max_delta: float = 8.0) -> None:
        if len(target) != 6 or not all(math.isfinite(v) for v in target):
            raise ValueError("Ungültige Gelenkaktion")
        previous = self.last_command or self.current_joints()
        if max(abs(a - b) for a, b in zip(target, previous)) > max_delta:
            raise ValueError("Gelenksprung über 8 Einheiten; Bewegung abgebrochen")
        actual = self.robot.send_action({f"{name}.pos": float(v) for name, v in zip(ALL_NAMES, target)})
        commanded = [float(actual[f"{name}.pos"]) for name in ALL_NAMES]
        if max(abs(a - b) for a, b in zip(commanded, target)) > 0.5:
            raise RuntimeError("LeRobot hat den Zielbefehl begrenzt")
        self.last_command = commanded

    def send_action(self, joints: list[float]) -> None:
        self._send(joints)

    def plan_relative_actions(self, actions: list[list[float]], start_observation: list[float]) -> dict:
        """Preflight a demo in the coordinate frame of the currently found pose."""
        if not actions or len(actions) > 1800 or any(len(row) != 6 for row in actions):
            raise ValueError("Ungültiger Demonstrationsabschnitt")
        if len(start_observation) != 6:
            raise ValueError("Ungültiger Demonstrationsstart")
        values = np.asarray(actions, dtype=float)
        recorded_start = np.asarray(start_observation, dtype=float)
        if not np.isfinite(values).all() or not np.isfinite(recorded_start).all():
            raise ValueError("Demonstration enthält ungültige Gelenkwerte")
        current = np.asarray(self.current_joints(), dtype=float)
        if current.shape != (6,) or not np.isfinite(current).all():
            raise ValueError("Ungültiger aktueller Gelenkzustand")
        demo_start_pose = self.kinematics.forward_kinematics(recorded_start)
        found_pose = self.kinematics.forward_kinematics(current)
        alignment = found_pose @ np.linalg.inv(demo_start_pose)
        planned: list[list[float]] = []
        previous = current.copy()
        for row in values:
            desired = alignment @ self.kinematics.forward_kinematics(row)
            solved = np.asarray(self.kinematics.inverse_kinematics(
                previous, desired, position_weight=1.0, orientation_weight=0.2,
                max_iters=20,
            ), dtype=float)
            if solved.shape != (6,) or not np.isfinite(solved).all():
                raise RuntimeError("Relative IK lieferte ungültige Gelenkwerte")
            solved[5] = current[5] + (row[5] - recorded_start[5])
            projected = self.kinematics.forward_kinematics(solved)
            position_error = float(np.linalg.norm(projected[:3, 3] - desired[:3, 3]))
            rotation = projected[:3, :3].T @ desired[:3, :3]
            orientation_error = math.degrees(math.acos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
            if position_error > 0.005 or orientation_error > 20:
                raise RuntimeError("Relative Demo-Pose ist nicht erreichbar")
            if np.max(np.abs(solved - previous)) > 8.0:
                raise ValueError("Relative Demo hätte einen Gelenksprung über 8 Einheiten")
            if any(not lower <= value <= upper for value, (lower, upper) in zip(solved[:5], BODY_LIMITS_DEG)) or not 0 <= solved[5] <= 100:
                raise ValueError("Relative Demo überschreitet Gelenkgrenzen")
            planned.append([float(v) for v in solved])
            previous = solved
        return {"start_joints": [float(v) for v in current], "actions": planned}

    def move_to_position_m(self, position_m: list[float]) -> dict:
        if len(position_m) != 3 or not all(math.isfinite(v) for v in position_m):
            raise ValueError("Ungültige XYZ-Zielposition")
        current = np.asarray(self.current_joints(), dtype=float)
        pose = self.kinematics.forward_kinematics(current)
        origin = pose[:3, 3].copy()
        target = np.asarray(position_m, dtype=float)
        distance = float(np.linalg.norm(target - origin))
        if distance > 0.061:
            raise ValueError("Einzelschritt größer als 6 cm")
        if distance < 0.001:
            return {"position_m": [float(v) for v in origin]}
        steps = max(1, math.ceil(distance / 0.004))
        for index in range(1, steps + 1):
            intermediate = pose.copy()
            intermediate[:3, 3] = origin + (target - origin) * index / steps
            solved = self.kinematics.inverse_kinematics(
                current, intermediate, position_weight=1.0, orientation_weight=0.2,
                max_iters=20,
            )
            if not np.isfinite(solved).all():
                raise RuntimeError("IK lieferte ungültige Gelenkwerte")
            projected = self.kinematics.forward_kinematics(solved)
            if np.linalg.norm(projected[:3, 3] - intermediate[:3, 3]) > 0.004:
                raise RuntimeError("XYZ-Ziel ist mit der SO-101-Kinematik nicht erreichbar")
            rotation = projected[:3, :3].T @ intermediate[:3, :3]
            orientation_error = math.degrees(math.acos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
            if orientation_error > 15:
                raise RuntimeError("Kameraausrichtung lässt sich bei dieser Bewegung nicht halten")
            self._send([float(v) for v in solved])
            current = np.asarray(solved)
            time.sleep(0.12)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            actual = self.end_effector_position_m()
            if math.dist(actual, position_m) <= 0.005:
                return {"position_m": actual}
            time.sleep(0.1)
        raise RuntimeError("SO-101 erreichte die Zielposition nicht innerhalb von 5 mm")


def main() -> None:
    hardware = SO101Hardware()
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                method = request["method"]
                if method not in {"connect", "connect_gazebo", "disconnect", "current_joints", "end_effector_position_m",
                                  "move_to_position_m", "send_action", "plan_relative_actions"}:
                    raise ValueError("Unbekannter Roboterbefehl")
                result = getattr(hardware, method)(**request.get("params", {}))
                print(json.dumps({"ok": True, "result": result}), flush=True)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
    finally:
        hardware.disconnect()


if __name__ == "__main__":
    main()
