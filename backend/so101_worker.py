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
from dataclasses import dataclass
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


def rotation_distance_deg(a: np.ndarray, b: np.ndarray) -> float:
    relative = a.T @ b
    return math.degrees(math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1))))


@dataclass
class TrajectoryNode:
    joints: np.ndarray
    cost: float
    parent: int
    waypoints: list[list[float]]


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


class SO101Hardware:
    def __init__(self) -> None:
        self.robot = None
        self.kinematics = None
        self.last_command = None
        self.gazebo_profile = None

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
        self.robot = self.kinematics = self.last_command = self.gazebo_profile = None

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
        self.gazebo_profile = "default"
        return {"joints": self.last_command, "position_m": self.end_effector_position_m()}

    def configure_gazebo_profile(self, profile: str) -> dict:
        if not isinstance(self.robot, GazeboRobot):
            raise RuntimeError("Gazebo-Profil erfordert eine Gazebo-Verbindung")
        if profile not in {"default", "ros-pai-cube"}:
            raise ValueError("Unbekanntes Gazebo-Profil")
        if self.gazebo_profile == profile:
            return {"profile": profile}
        from lerobot.model.kinematics import RobotKinematics
        if profile == "ros-pai-cube":
            urdf = Path(__file__).resolve().parents[1] / "sim/generated/so_arm101_pai_cube.urdf"
            if not urdf.is_file():
                raise FileNotFoundError(f"ROS-PAI-URDF fehlt: {urdf}")
            names = [f"{name}_joint" for name in JOINT_NAMES]
        else:
            urdf = Path(self._urdf(None))
            names = list(JOINT_NAMES)
        kinematics = RobotKinematics(str(urdf), target_frame_name="gripper_frame_link", joint_names=names)
        self.robot.gripper_degrees = profile == "ros-pai-cube"
        self.kinematics = kinematics
        self.gazebo_profile = profile
        self.last_command = self.current_joints()
        return {"profile": profile}

    def current_joints(self) -> list[float]:
        if self.robot is None:
            raise RuntimeError("SO-101 ist nicht verbunden")
        observation = self.robot.get_observation()
        return [float(observation[f"{name}.pos"]) for name in ALL_NAMES]

    def sync_command_state(self) -> list[float]:
        """Start a new motion sequence from the measured, settled joint state."""
        joints = self.current_joints()
        self.last_command = joints
        return joints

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

    def move_to_roll_deg(self, roll_deg: float) -> None:
        """Change only wrist roll, in safe increments, then wait for settling."""
        if not math.isfinite(roll_deg) or not BODY_LIMITS_DEG[4][0] <= roll_deg <= BODY_LIMITS_DEG[4][1]:
            raise ValueError("Roll-Ziel überschreitet Gelenkgrenzen")
        current = self.current_joints()
        delta = roll_deg - current[4]
        if abs(delta) > 60:
            raise ValueError("Roll-Ziel ist mehr als 60° entfernt")
        steps = max(1, math.ceil(abs(delta) / 7))
        for index in range(1, steps + 1):
            command = list(current)
            command[4] = current[4] + delta * index / steps
            self._send(command)
            time.sleep(0.12)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if abs(self.current_joints()[4] - roll_deg) <= 1:
                return
            time.sleep(0.08)
        raise RuntimeError("Roll-Ziel wurde nicht erreicht")

    def plan_relative_actions(self, actions: list[list[float]], start_observation: list[float]) -> dict:
        """Plan the complete relative task-space demo before sending any command.

        A small beam retains alternative IK branches across frames. Every
        transition is sampled in joint space and checked against its Cartesian
        chord; large transitions receive extra commands and extra replay time.
        """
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

        def valid_limits(joints: np.ndarray) -> bool:
            return (all(lower <= value <= upper for value, (lower, upper)
                        in zip(joints[:5], BODY_LIMITS_DEG)) and 0 <= joints[5] <= 100)

        def collision_free() -> bool:
            model = getattr(self.kinematics, "robot", None)
            if model is None or not hasattr(model, "self_collisions"):
                return True
            # Adjacent links of the SO-101 URDF touch even in its neutral pose.
            return all(abs(contact.parentA - contact.parentB) <= 1
                       for contact in model.self_collisions(False))

        def transition(previous: np.ndarray, candidate: np.ndarray,
                       start_pose: np.ndarray, end_pose: np.ndarray) -> list[list[float]] | None:
            delta = candidate - previous
            command_segments = max(1, math.ceil(float(np.max(np.abs(delta))) / 8.0))
            if command_segments > 40:
                return None
            # Check even a single controller command at its midpoint.
            checks = 2 * command_segments
            total_angle = rotation_distance_deg(start_pose[:3, :3], end_pose[:3, :3])
            for part in range(1, checks):
                fraction = part / checks
                intermediate = previous + delta * fraction
                if not valid_limits(intermediate):
                    return None
                pose = self.kinematics.forward_kinematics(intermediate)
                expected_position = (start_pose[:3, 3] * (1 - fraction)
                                     + end_pose[:3, 3] * fraction)
                if np.linalg.norm(pose[:3, 3] - expected_position) > 0.01:
                    return None
                from_start = rotation_distance_deg(start_pose[:3, :3], pose[:3, :3])
                to_end = rotation_distance_deg(pose[:3, :3], end_pose[:3, :3])
                if abs(from_start - fraction * total_angle) > 12 or from_start + to_end > total_angle + 12:
                    return None
                if not collision_free():
                    return None
            return [[float(v) for v in previous + delta * part / command_segments]
                    for part in range(1, command_segments)]

        demo_start_pose = self.kinematics.forward_kinematics(recorded_start)
        found_pose = self.kinematics.forward_kinematics(current)
        alignment = found_pose @ np.linalg.inv(demo_start_pose)
        layers: list[list[TrajectoryNode]] = []
        previous_layer = [TrajectoryNode(current, 0.0, -1, [])]
        for action_index, row in enumerate(values, start=1):
            desired = alignment @ self.kinematics.forward_kinematics(row)
            expected_seed = current + row - recorded_start
            candidates: list[TrajectoryNode] = []
            failure = "keine gültige IK-Lösung"
            best_pose_error: tuple[float, float, float] | None = None
            for parent_index, parent in enumerate(previous_layer):
                start_pose = self.kinematics.forward_kinematics(parent.joints)
                for seed in (parent.joints, expected_seed):
                    # Prefer orientation fidelity, but give Cartesian accuracy
                    # priority when the default soft IK misses by a few mm.
                    for orientation_weight in (0.2, 0.1, 0.05, 0.02):
                        try:
                            candidate = np.asarray(self.kinematics.inverse_kinematics(
                                seed, desired, position_weight=1.0,
                                orientation_weight=orientation_weight, max_iters=20,
                            ), dtype=float)
                        except (RuntimeError, ValueError):
                            continue
                        if candidate.shape != (6,) or not np.isfinite(candidate).all():
                            continue
                        desired_grip = current[5] + row[5] - recorded_start[5]
                        candidate[5] = float(np.clip(desired_grip, parent.joints[5] - 8,
                                                     parent.joints[5] + 8))
                        if isinstance(self.robot, GazeboRobot) and self.robot.gripper_degrees:
                            candidate[5] = max(0.0, candidate[5])
                        if not valid_limits(candidate):
                            failure = "Gelenkgrenzen überschritten"
                            continue
                        end_pose = self.kinematics.forward_kinematics(candidate)
                        position_error = float(np.linalg.norm(end_pose[:3, 3] - desired[:3, 3]))
                        angle_error = rotation_distance_deg(end_pose[:3, :3], desired[:3, :3])
                        error = (position_error / 0.005 + angle_error / 20,
                                 position_error, angle_error)
                        if best_pose_error is None or error[0] < best_pose_error[0]:
                            best_pose_error = error
                        if position_error > 0.005 or angle_error > 20:
                            failure = "Zielpose nicht erreichbar"
                            continue
                        if not collision_free():
                            failure = "Selbstkollision"
                            continue
                        waypoints = transition(parent.joints, candidate, start_pose, end_pose)
                        if waypoints is None:
                            failure = "kein gültiger Zwischenpfad"
                            continue
                        delta = candidate - parent.joints
                        deviation = candidate[:5] - expected_seed[:5]
                        cost = (parent.cost + float(np.dot(delta[:5], delta[:5]))
                                + 0.05 * float(delta[5] ** 2)
                                + 0.02 * float(np.dot(deviation, deviation)))
                        candidates.append(TrajectoryNode(candidate, cost, parent_index, waypoints))
                        break
            if not candidates:
                if failure == "Zielpose nicht erreichbar" and best_pose_error is not None:
                    failure += (f" (Positionsfehler {best_pose_error[1] * 1000:.1f} mm / 5 mm, "
                                f"Winkelfehler {best_pose_error[2]:.1f}° / 20°)")
                raise RuntimeError(f"Relative Demo: Aktion {action_index}, {failure}; "
                                   "kein durchgehend gültiger Pfad")
            candidates.sort(key=lambda node: node.cost)
            layer: list[TrajectoryNode] = []
            for node in candidates:
                if all(np.max(np.abs(node.joints - other.joints)) > 0.25 for other in layer):
                    layer.append(node)
                if len(layer) == 4:
                    break
            layers.append(layer)
            previous_layer = layer

        index = min(range(len(previous_layer)), key=lambda i: previous_layer[i].cost)
        planned: list[list[float]] = [None] * len(layers)
        pre_action_waypoints: dict[str, list[list[float]]] = {}
        for action_index in range(len(layers) - 1, -1, -1):
            node = layers[action_index][index]
            planned[action_index] = [float(v) for v in node.joints]
            if node.waypoints:
                pre_action_waypoints[str(action_index)] = node.waypoints
            index = node.parent
        return {"start_joints": [float(v) for v in current], "actions": planned,
                "pre_action_waypoints": pre_action_waypoints}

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
        planned: list[list[float]] = []
        previous = np.asarray(self.last_command or current, dtype=float)
        locked_roll = float(current[4])
        locked_opening = float(current[5])
        for index in range(1, steps + 1):
            intermediate = pose.copy()
            intermediate[:3, 3] = origin + (target - origin) * index / steps
            solved = self.kinematics.inverse_kinematics(
                current, intermediate, position_weight=1.0, orientation_weight=0.03,
                max_iters=20,
            )
            solved[4] = locked_roll
            solved[5] = locked_opening
            if not np.isfinite(solved).all():
                raise RuntimeError("IK lieferte ungültige Gelenkwerte")
            projected = self.kinematics.forward_kinematics(solved)
            if np.linalg.norm(projected[:3, 3] - intermediate[:3, 3]) > 0.002:
                raise RuntimeError("XYZ-Ziel ist mit der SO-101-Kinematik nicht erreichbar")
            rotation = projected[:3, :3].T @ intermediate[:3, :3]
            orientation_error = math.degrees(math.acos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
            if orientation_error > 15:
                raise RuntimeError("Kameraausrichtung lässt sich bei dieser Bewegung nicht halten")
            if np.max(np.abs(solved - previous)) > 8.0:
                raise ValueError("Gelenksprung über 8 Einheiten; Bewegung abgebrochen")
            if any(not lower <= value <= upper for value, (lower, upper) in zip(solved[:5], BODY_LIMITS_DEG)) or not 0 <= solved[5] <= 100:
                raise ValueError("Kartesisches Ziel überschreitet Gelenkgrenzen")
            planned.append([float(v) for v in solved])
            previous = np.asarray(solved)
            current = np.asarray(solved)
        # A later IK failure must not leave the arm at an intermediate pose.
        for command in planned:
            self._send(command)
            time.sleep(0.12)
        deadline = time.monotonic() + 3.0
        stable_reads = 0
        previous_actual: list[float] | None = None
        while time.monotonic() < deadline:
            actual = self.end_effector_position_m()
            if (math.dist(actual, position_m) <= 0.0025 and previous_actual is not None
                    and math.dist(actual, previous_actual) <= 0.0002):
                stable_reads += 1
            else:
                stable_reads = 0
            if stable_reads >= 3:
                return {"position_m": actual}
            previous_actual = actual
            time.sleep(0.1)
        raise RuntimeError("SO-101 erreichte keine ruhige Zielposition innerhalb von 2,5 mm")


def main() -> None:
    hardware = SO101Hardware()
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                method = request["method"]
                if method not in {"connect", "connect_gazebo", "configure_gazebo_profile", "disconnect", "current_joints", "sync_command_state", "end_effector_position_m",
                                  "move_to_position_m", "move_to_roll_deg", "send_action", "plan_relative_actions"}:
                    raise ValueError("Unbekannter Roboterbefehl")
                result = getattr(hardware, method)(**request.get("params", {}))
                print(json.dumps({"ok": True, "result": result}), flush=True)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
    finally:
        hardware.disconnect()


if __name__ == "__main__":
    main()
