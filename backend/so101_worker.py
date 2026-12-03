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
from typing import Callable
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from backend.motion_diagnostics import record_motion

JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
ALL_NAMES = (*JOINT_NAMES, "gripper")
BODY_LIMITS_DEG = ((-110, 110), (-100, 100), (-96.8, 96.8),
                   (-95, 95), (-157.2, 162.8))
GRIPPER_MIN_RAD = -0.174533
GRIPPER_MAX_RAD = 1.74533
# Joints whose steady-state error is compensated in software. The gripper is
# excluded: it legitimately stops short when it closes on an object.
OFFSET_JOINTS = (0, 1, 2, 3, 4)
MAX_JOINT_OFFSET_DEG = 6.0
SETTLE_GAIN = 0.8
SETTLE_ITERATIONS = 8
# Keep commands this far inside the calibrated servo range: the servo's own
# position limit stops the joint there, which no software correction overcomes.
CALIBRATION_MARGIN_DEG = 2.5
# The steady-state correction may push a goal closer to the servo stop than
# planning does. With equal margins a sagging shoulder at the planning limit
# stayed 0.52° short forever and every settle attempt failed (42× in one run).
COMMAND_MARGIN_DEG = 0.5
# A measured tool position may leave the planned straight line by this much
# before a move is stopped. Settled joints within 0.5° and the kinematic model
# already account for ~3 mm; the old 3 mm limit stopped 40 search moves in one
# run, although the visual search scores the measured pose anyway.
PATH_DEVIATION_LIMIT_M = 0.006
# Parent-joint index of a placo collision body -> link name (SO-101 URDF).
# Collision cache grids (degrees; gripper in its 0-100 unit): a coarse cell is
# reused while collision-free, a fine cell is checked once a collision is plausible.
COLLISION_COARSE_DEG = 1.0
COLLISION_FINE_DEG = 0.25
# Transitions with all joint steps below this skip the extra midpoint collision check.
MIDPOINT_COLLISION_STEP_DEG = 2.0
# Self-collision overlaps the demo shows this many actions before/after a row are allowed there (30 fps: 0.5 s).
DEMO_COLLISION_WINDOW_ACTIONS = 15
JOINT_NAMES_DE = ("Schulterdrehung", "Schulter", "Ellbogen", "Handgelenk", "Handgelenk-Roll")
LINK_NAMES = {0: "Basis", 1: "Schulter", 2: "Oberarm", 3: "Unterarm", 4: "Handgelenk",
              5: "Greifer", 6: "Greiferbacke"}
# Default camera-direction tolerance for search moves, and the larger one a
# depth step may use near a joint limit (see move_to_position_m).
SEARCH_ORIENTATION_TOLERANCE_DEG = 5.0
MAX_ORIENTATION_TOLERANCE_DEG = 8.0


def calibrated_body_limits(
    calibration: dict, base_limits=BODY_LIMITS_DEG, *, resolution: int = 4096,
    margin_deg: float = CALIBRATION_MARGIN_DEG,
) -> list[tuple[float, float]]:
    """Joint limits in LeRobot degrees from a follower's recorded servo range.

    LeRobot maps a raw position to ``(raw - mid) * 360 / (resolution - 1)``
    with ``mid`` halfway between ``range_min`` and ``range_max``. The servo's
    Min/Max_Position_Limit registers hold exactly that range, so a goal
    outside it is clamped by the motor (the SO-101 shoulder reached only
    -89.4° while the URDF allows -100°).
    """
    limits = [tuple(map(float, pair)) for pair in base_limits]
    for joint, name in enumerate(JOINT_NAMES):
        entry = calibration.get(name)
        if entry is None:
            continue
        low_raw = getattr(entry, "range_min", None)
        high_raw = getattr(entry, "range_max", None)
        if low_raw is None and isinstance(entry, dict):
            low_raw, high_raw = entry.get("range_min"), entry.get("range_max")
        if low_raw is None or high_raw is None or high_raw <= low_raw:
            continue
        half = (float(high_raw) - float(low_raw)) / 2 * 360 / (resolution - 1)
        if half >= 179:  # A full-turn joint (wrist roll) has no useful stop.
            continue
        lower = max(limits[joint][0], -half + margin_deg)
        upper = min(limits[joint][1], half - margin_deg)
        if lower < upper:
            limits[joint] = (lower, upper)
    return limits


def base_azimuth(point, center=(0.0, 0.0)) -> float:
    """Angle of a point about the shoulder-pan axis (vertical through ``center``).

    On the SO-101 URDF the pan axis lies ~3.9 cm in front of the world origin;
    angles about the origin made "sideways" moves drift inwards, which the
    shoulder stop then refused (29.11.).
    """
    return math.atan2(float(point[1]) - center[1], float(point[0]) - center[0])


def azimuth_rotation(angle: float) -> np.ndarray:
    """Rotation about the base's vertical (z) axis."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_distance_deg(a: np.ndarray, b: np.ndarray) -> float:
    relative = a.T @ b
    return math.degrees(math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1))))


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
            raise RuntimeError("SO-101 lieferte keine gültige Endeffektorposition")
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
    reason = ("SO-101 erreichte keine ruhige Zielposition innerhalb von 5 mm" if require_target
              else "SO-101 erreichte keine ruhige Endeffektorposition")
    raise RuntimeError(
        reason + " "
        f"(bester Abstand {best_error * 1000:.1f} mm, zuletzt {last_error * 1000:.1f} mm, "
        f"letzte Bewegung {last_motion * 1000:.1f} mm)"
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
            raise RuntimeError("SO-101 lieferte keinen gültigen Gelenkzustand")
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
            f"SO-101 erreichte das Gelenkziel nicht (bester Fehler {best_error:.2f}°, "
            f"Grenze {target_tolerance_deg:.2f}°)"
        )
    raise RuntimeError("SO-101-Gelenke wurden nach dem Zwischenschritt nicht ruhig")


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
        # Last goal actually sent to the bus; it is distinct from an IK seed
        # read from the encoders while a loaded joint is still catching up.
        self.last_command = None
        self.command_baseline = None
        # Last logical goal whose measured pose was verified. Holding this goal
        # (instead of the measured, sagged pose) prevents a gravity ratchet.
        self.last_good_command: list[float] | None = None
        # Learned steady-state correction added to logical goals before they
        # reach the bus. LeRobot's low servo P gain leaves a loaded joint a few
        # degrees short of its goal; this outer integral loop removes that.
        self.joint_offset = [0.0] * 6
        # Active joint limits: the URDF range, narrowed on hardware to the
        # servo range recorded by the follower's LeRobot calibration.
        self.body_limits: list[tuple[float, float]] = [tuple(map(float, pair)) for pair in BODY_LIMITS_DEG]
        # Limits for physical goals (logical goal + offset); wider than planning.
        self.command_limits: list[tuple[float, float]] = list(self.body_limits)
        self.gazebo_profile = None
        self.search_orientation: np.ndarray | None = None
        self.search_roll: float | None = None
        self.search_azimuth: float | None = None
        # Optional measured transform from gripper_frame_link to the wrist
        # camera's optical frame (+Z forward). Do not guess a real mount pose.
        self.tool_to_camera: np.ndarray | None = None
        raw_transform = os.getenv("SO101_TOOL_TO_CAMERA")
        if raw_transform:
            transform = np.asarray(json.loads(raw_transform), dtype=float)
            if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                    or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-5)
                    or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-3)
                    or np.linalg.det(transform[:3, :3]) < 0.999):
                raise ValueError("SO101_TOOL_TO_CAMERA muss eine starre 4×4-Transformation sein")
            self.tool_to_camera = transform

    def camera_orientation_error(self, actual: np.ndarray, target: np.ndarray) -> float:
        if self.tool_to_camera is None:
            return rotation_distance_deg(actual, target)
        optical_axis = self.tool_to_camera[:3, 2]
        actual_axis = actual @ optical_axis
        target_axis = target @ optical_axis
        return math.degrees(math.acos(float(np.clip(np.dot(actual_axis, target_axis), -1, 1))))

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
                if not robot.calibration_fpath.is_file():
                    raise RuntimeError(f"SO-101-Kalibrierdatei fehlt: {robot.calibration_fpath}")
                raise RuntimeError(
                    f"SO-101-Kalibrierung unter {robot.calibration_fpath} stimmt nicht mit den Motorwerten überein"
                )
            self.robot = robot
            self.kinematics = kinematics
            calibration = getattr(robot, "calibration", {}) or {}
            self._apply_body_limits(calibrated_body_limits(calibration),
                                    calibrated_body_limits(calibration, margin_deg=COMMAND_MARGIN_DEG))
            self._reset_command_state()
            return {"joints": self.last_command, "position_m": self.end_effector_position_m(),
                    "jointLimits": self.joint_limits()}
        except Exception:
            if robot.is_connected:
                robot.disconnect()
            raise

    def disconnect(self) -> None:
        if self.robot is not None:
            self.robot.disconnect()
        self.robot = self.kinematics = self.last_command = self.command_baseline = self.gazebo_profile = self.search_orientation = self.search_roll = None
        self.last_good_command = None
        self.joint_offset = [0.0] * 6
        self.body_limits = [tuple(map(float, pair)) for pair in BODY_LIMITS_DEG]
        self.command_limits = list(self.body_limits)

    def _apply_body_limits(self, limits: list[tuple[float, float]],
                           command_limits: list[tuple[float, float]] | None = None) -> None:
        """Planning limits for checks and the IK solver; wider command limits for the servo goal."""
        self.body_limits = [tuple(map(float, pair)) for pair in limits]
        self.command_limits = [tuple(map(float, pair)) for pair in (command_limits or limits)]
        model = getattr(self.kinematics, "robot", None)
        names = getattr(self.kinematics, "joint_names", None)
        if model is not None and names is not None and hasattr(model, "set_joint_limits"):
            for name, (lower, upper) in zip(names, self.body_limits):
                model.set_joint_limits(name, math.radians(lower), math.radians(upper))
        record_motion("joint_limits", limitsDeg=self.body_limits)

    def joint_limits(self) -> list[list[float]]:
        return [list(pair) for pair in self.body_limits]

    def camera_axis(self) -> list[float]:
        """Unit viewing direction of the wrist camera in the robot base frame.

        Without a measured SO101_TOOL_TO_CAMERA, the gripper frame's +Z
        (approach) axis is used; the wrist camera looks roughly along it.
        Moving along this axis changes the apparent object size most.
        """
        rotation = (self.search_orientation if self.search_orientation is not None else
                    self.kinematics.forward_kinematics(np.asarray(self.current_joints(), dtype=float))[:3, :3])
        local = self.tool_to_camera[:3, 2] if self.tool_to_camera is not None else np.array([0.0, 0.0, 1.0])
        axis = np.asarray(rotation, dtype=float) @ local
        return [float(v) for v in axis / np.linalg.norm(axis)]

    def _reset_command_state(self) -> None:
        """Start from the measured pose with no learned correction."""
        self.last_command = self.current_joints()
        self.command_baseline = self.last_command.copy()
        self.last_good_command = self.last_command.copy()
        self.joint_offset = [0.0] * 6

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
        self._reset_command_state()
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
        self._reset_command_state()
        return {"profile": profile}

    def current_joints(self) -> list[float]:
        if self.robot is None:
            raise RuntimeError("SO-101 ist nicht verbunden")
        observation = self.robot.get_observation()
        return [float(observation[f"{name}.pos"]) for name in ALL_NAMES]

    def sync_command_state(self) -> list[float]:
        """Seed a new motion sequence from encoders without rewriting the bus goal."""
        joints = self.current_joints()
        self.command_baseline = joints
        return joints

    def lock_search_orientation(self) -> None:
        """Keep one measured camera orientation across all Cartesian search probes."""
        joints = np.asarray(wait_for_joint_settle(self.current_joints, timeout_s=2.5), dtype=float)
        # Roll/opening alignment may have finished after the last command was
        # issued. Seed the IK path from the settled encoders, not that command.
        self.command_baseline = [float(value) for value in joints]
        pose = self.kinematics.forward_kinematics(joints)
        self.search_orientation = pose[:3, :3].copy()
        self.search_azimuth = base_azimuth(pose[:3, 3], self.pan_axis())
        self.search_roll = float(joints[4])

    def clear_search_orientation(self) -> None:
        self.search_orientation = None
        self.search_azimuth = None
        self.search_roll = None

    def pan_axis(self) -> tuple[float, float]:
        """XY position of the vertical shoulder-pan axis, from the kinematics."""
        cached = getattr(self, "_pan_axis_cache", None)
        if cached is not None and cached[0] is self.kinematics:
            return cached[1]
        if self.kinematics is None:
            raise RuntimeError("SO-101 ist nicht verbunden")
        points = []
        for pan in (-30.0, 0.0, 30.0):
            joints = np.zeros(6)
            joints[0] = pan
            points.append(np.asarray(self.kinematics.forward_kinematics(joints))[:2, 3])
        a, b, c = points
        matrix = 2 * np.array([b - a, c - a])
        rhs = np.array([b @ b - a @ a, c @ c - a @ a])
        try:
            center = tuple(float(v) for v in np.linalg.solve(matrix, rhs))
        except np.linalg.LinAlgError:
            center = (0.0, 0.0)
        self._pan_axis_cache = (self.kinematics, center)
        return center

    def end_effector_position_m(self) -> list[float]:
        joints = self.current_joints()
        pose = self.kinematics.forward_kinematics(np.asarray(joints))
        return [float(v) for v in pose[:3, 3]]

    def motion_state(self) -> dict:
        """Measured joints/tool pose and camera pose when mount is calibrated."""
        joints = self.current_joints()
        pose = self.kinematics.forward_kinematics(np.asarray(joints, dtype=float))
        camera_pose = pose @ self.tool_to_camera if self.tool_to_camera is not None else None
        return {"joints": joints, "toolPose": pose.tolist(),
                "cameraPose": camera_pose.tolist() if camera_pose is not None else None}

    def _physical_goal(self, target: list[float]) -> list[float]:
        """Add the learned steady-state correction to a logical joint goal."""
        physical = [float(v) for v in target]
        for joint in OFFSET_JOINTS:
            lower, upper = self.command_limits[joint]
            physical[joint] = min(upper, max(lower, physical[joint] + self.joint_offset[joint]))
        return physical

    def _pinned_at_stop(self, target: list[float], joint: int, residual: float) -> bool:
        """True when the correction for this joint is cut off by its command limit."""
        lower, upper = self.command_limits[joint]
        wanted = target[joint] + self.joint_offset[joint]
        return (residual > 0 and wanted >= upper - 1e-6) or (residual < 0 and wanted <= lower + 1e-6)

    def _send(self, target: list[float], max_delta: float = 8.0) -> None:
        if len(target) != 6 or not all(math.isfinite(v) for v in target):
            raise ValueError("Ungültige Gelenkaktion")
        target = [float(v) for v in target]
        # Jump limits apply to logical goals; the small learned offset is not motion.
        previous = self.command_baseline or self.last_command or self.current_joints()
        if max(abs(a - b) for a, b in zip(target, previous)) > max_delta:
            raise ValueError("Gelenksprung über 8 Einheiten; Bewegung abgebrochen")
        physical = self._physical_goal(target)
        actual = self.robot.send_action({f"{name}.pos": v for name, v in zip(ALL_NAMES, physical)})
        commanded = [float(actual[f"{name}.pos"]) for name in ALL_NAMES]
        if max(abs(a - b) for a, b in zip(commanded, physical)) > 0.5:
            raise RuntimeError("LeRobot hat den Zielbefehl begrenzt")
        self.last_command = target
        self.command_baseline = target
        try:
            measured = self.current_joints()
        except RuntimeError:
            measured = None
        measured_pose = (self.kinematics.forward_kinematics(np.asarray(measured, dtype=float))
                         if measured is not None and self.kinematics is not None else None)
        camera_pose = (measured_pose @ self.tool_to_camera
                       if measured_pose is not None and self.tool_to_camera is not None else None)
        record_motion("joint_command", targetJoints=target, physicalJoints=physical,
                      jointOffset=list(self.joint_offset),
                      measuredJoints=measured,
                      toolPose=measured_pose.tolist() if measured_pose is not None else None,
                      cameraPose=camera_pose.tolist() if camera_pose is not None else None)

    def send_action(self, joints: list[float]) -> None:
        self._send(joints)

    def commanded_joints(self) -> list[float]:
        """Logical goal currently held by the servos (without the learned offset)."""
        return list(self.last_command) if self.last_command is not None else self.current_joints()

    def settle_joints(self, target: list[float], tolerance_deg: float = 0.5,
                      settle_timeout_s: float = 4.0) -> list[float]:
        """Send a joint goal and correct the steady-state error until it is reached.

        The servos stop short of a loaded goal. Each settled residual is added
        to ``joint_offset``, so this goal and all later ones are physically
        reached. The logical goal never takes the sagged measured value.
        """
        if len(target) != 6 or not all(math.isfinite(v) for v in target):
            raise ValueError("Ungültiges Gelenkziel")
        if not 0 < tolerance_deg <= 10 or not 0 < settle_timeout_s <= 30:
            raise ValueError("Ungültige Toleranz oder Wartezeit")
        target = [float(v) for v in target]
        self._send(target)
        deadline = time.monotonic() + settle_timeout_s
        worst, error = OFFSET_JOINTS[0], math.inf
        for iteration in range(SETTLE_ITERATIONS):
            measured = wait_for_joint_settle(self.current_joints, timeout_s=min(2.0, settle_timeout_s))
            residual = {joint: target[joint] - measured[joint] for joint in OFFSET_JOINTS}
            # A joint whose correction is already cut off at its servo stop
            # cannot get closer; count it as reached (small residual only).
            pinned = [joint for joint, value in residual.items()
                      if abs(value) <= 1.5 and self._pinned_at_stop(target, joint, value)]
            open_residual = {joint: value for joint, value in residual.items() if joint not in pinned}
            worst = max(residual, key=lambda joint: abs(residual[joint]))
            error = residual[worst]
            if not open_residual or max(abs(value) for value in open_residual.values()) <= tolerance_deg:
                self.last_good_command = target.copy()
                record_motion("joint_settled", targetJoints=target, measuredJoints=measured,
                              jointOffset=list(self.joint_offset), iterations=iteration,
                              pinnedJoints=[ALL_NAMES[joint] for joint in pinned])
                return measured
            if iteration == SETTLE_ITERATIONS - 1 or time.monotonic() >= deadline:
                break
            for joint, value in residual.items():
                self.joint_offset[joint] = float(np.clip(
                    self.joint_offset[joint] + SETTLE_GAIN * value, -MAX_JOINT_OFFSET_DEG, MAX_JOINT_OFFSET_DEG))
            self._send(target)
        record_motion("joint_settle_failed", targetJoints=target, jointOffset=list(self.joint_offset),
                      worstJoint=ALL_NAMES[worst], errorDeg=error)
        raise RuntimeError(
            f"SO-101 erreichte das Gelenkziel nicht: {ALL_NAMES[worst]} bleibt {abs(error):.1f}° entfernt "
            f"(Ausgleich {self.joint_offset[worst]:+.1f}°)"
        )

    def hold_position(self, failed_target: list[float] | None = None) -> list[float]:
        """Stop a failed motion without releasing the joints' gravity load.

        Sending the measured (sagged) pose as the new goal removes the force
        that held the arm, so it sags further each time. Hold the last verified
        goal instead; it lies on the path just before the failed command.
        """
        measured = self.current_joints()
        base = self.command_baseline or measured
        good = self.last_good_command
        if (good is not None and max(abs(a - b) for a, b in zip(good, base)) <= 8
                and max(abs(a - b) for a, b in zip(good, measured)) <= 8):
            hold = list(good)
        else:
            # No verified goal nearby: keep the measured pose, but with the
            # learned offset applied so the load is still carried.
            self.command_baseline = measured
            hold = list(measured)
        self._send(hold)
        record_motion("motion_hold", failedTargetJoints=failed_target,
                      measuredJoints=measured, holdJoints=hold, jointOffset=list(self.joint_offset))
        return hold

    def _optical_axis_local(self) -> np.ndarray:
        return self.tool_to_camera[:3, 2] if self.tool_to_camera is not None else np.array([0.0, 0.0, 1.0])

    def move_to_joints(self, joints: list[float], tolerance_deg: float = 1.0) -> list[float]:
        """Return exactly to a recorded joint pose (e.g. the best search view).

        Steps of at most 7° from the current goal; only the final goal is
        settled with the steady-state correction.
        """
        if len(joints) != 6 or not all(math.isfinite(v) for v in joints):
            raise ValueError("Ungültiges Gelenkziel")
        target = [float(v) for v in joints]
        for value, (lower, upper) in zip(target[:5], self.command_limits):
            if not lower - 0.5 <= value <= upper + 0.5:
                raise ValueError("Kartesisches Ziel überschreitet Gelenkgrenzen")
        start = np.asarray(self.commanded_joints(), dtype=float)
        goal = np.asarray(target)
        steps = max(1, math.ceil(float(np.max(np.abs(goal - start))) / 7.0))
        for index in range(1, steps):
            self._send([float(v) for v in start + (goal - start) * index / steps])
            wait_for_joint_settle(self.current_joints, timeout_s=1.5)
        return self.settle_joints(target, tolerance_deg=tolerance_deg, settle_timeout_s=4.0)

    def move_to_view(self, position_m: list[float], view_axis: list[float],
                     tolerance_deg: float = 4.0) -> dict:
        """Move the camera to a point and turn it to look along ``view_axis``.

        Used to orbit around the object: position and viewing direction change
        together. Only the viewing direction is constrained; wrist roll keeps
        its value (the search sets it separately).
        """
        target = np.asarray(position_m, dtype=float)
        axis_goal = np.asarray(view_axis, dtype=float)
        if target.shape != (3,) or axis_goal.shape != (3,) or not np.isfinite(target).all() \
                or not np.isfinite(axis_goal).all() or np.linalg.norm(axis_goal) < 1e-6:
            raise ValueError("Ungültige Zielansicht")
        if not 1 <= tolerance_deg <= MAX_ORIENTATION_TOLERANCE_DEG:
            raise ValueError("Ungültige Toleranz für die Kameraausrichtung")
        axis_goal /= np.linalg.norm(axis_goal)
        local = self._optical_axis_local()
        current = np.asarray(self.current_joints(), dtype=float)
        pose = self.kinematics.forward_kinematics(current)
        origin = pose[:3, 3].copy()
        distance = float(np.linalg.norm(target - origin))
        if distance > 0.061:
            raise ValueError("Einzelschritt größer als 6 cm")
        axis_start = pose[:3, :3] @ local
        # Minimal rotation that turns the current viewing axis onto the goal.
        cross = np.cross(axis_start, axis_goal)
        sin_angle = float(np.linalg.norm(cross))
        angle = math.atan2(sin_angle, float(np.dot(axis_start, axis_goal)))
        rotation_axis = cross / sin_angle if sin_angle > 1e-9 else np.array([0.0, 0.0, 1.0])

        def rotate(fraction: float) -> np.ndarray:
            k = rotation_axis
            skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            theta = angle * fraction
            return np.eye(3) + math.sin(theta) * skew + (1 - math.cos(theta)) * skew @ skew

        def axis_error(rotation: np.ndarray, wanted: np.ndarray) -> float:
            actual = rotation @ local
            return math.degrees(math.acos(float(np.clip(np.dot(actual, wanted), -1, 1))))

        steps = max(1, math.ceil(max(distance / 0.004, abs(math.degrees(angle)) / 2.0)))
        planned: list[list[float]] = []
        previous = current.copy()
        seed = current.copy()
        for index in range(1, steps + 1):
            fraction = index / steps
            waypoint = np.eye(4)
            waypoint[:3, :3] = rotate(fraction) @ pose[:3, :3]
            waypoint[:3, 3] = origin + (target - origin) * fraction
            wanted_axis = waypoint[:3, :3] @ local
            options = []
            for weight in (0.3, 0.1, 0.03, 0.01, 0.003):
                candidate = np.asarray(self.kinematics.inverse_kinematics(
                    seed, waypoint, position_weight=1.0, orientation_weight=weight, max_iters=20), dtype=float)
                if candidate.shape != (6,) or not np.isfinite(candidate).all():
                    continue
                candidate[4] = current[4]
                candidate[5] = current[5]
                if any(not lower <= value <= upper for value, (lower, upper) in zip(candidate[:5], self.body_limits)):
                    continue
                reached = self.kinematics.forward_kinematics(candidate)
                if (np.linalg.norm(reached[:3, 3] - waypoint[:3, 3]) <= 0.002
                        and axis_error(reached[:3, :3], wanted_axis) <= tolerance_deg
                        and float(np.max(np.abs(candidate - previous))) <= 7.5):
                    options.append((float(np.max(np.abs(candidate - previous))), candidate))
            if not options:
                if not planned:
                    raise RuntimeError("XYZ-Ziel mit Blickrichtung nicht erreichbar (Gelenkgrenzen oder Kinematik)")
                break  # Execute the reachable prefix; the search scores the measured view.
            _, solved = min(options, key=lambda option: option[0])
            planned.append([float(v) for v in solved])
            previous = solved
            seed = solved
        direction = (target - origin) / distance if distance > 1e-9 else np.zeros(3)
        for index, command in enumerate(planned):
            if index == len(planned) - 1:
                try:
                    measured = self.settle_joints(command, tolerance_deg=0.5, settle_timeout_s=3.0)
                except RuntimeError as exc:
                    if "erreichte das Gelenkziel nicht" not in str(exc):
                        raise
                    measured = self.current_joints()
            else:
                self._send(command)
                measured = wait_for_joint_settle(self.current_joints, timeout_s=1.5)
            position = self.kinematics.forward_kinematics(np.asarray(measured))[:3, 3]
            displacement = position - origin
            along = float(np.dot(displacement, direction))
            cross_track = float(np.linalg.norm(displacement - along * direction))
            if distance > 1e-9 and cross_track > PATH_DEVIATION_LIMIT_M:
                record_motion("view_path_blocked", targetPositionM=list(target), measuredPositionM=position.tolist(),
                              crossTrackErrorM=cross_track)
                try:
                    self.hold_position(command)
                except (RuntimeError, ValueError) as exc:
                    record_motion("view_hold_failed", error=str(exc))
                raise RuntimeError(f"SO-101 wich vom geplanten XYZ-Pfad ab (Querabweichung {cross_track * 1000:.1f} mm)")
        final = self.kinematics.forward_kinematics(np.asarray(self.current_joints(), dtype=float))
        record_motion("view_move", targetPositionM=list(target), targetAxis=axis_goal.tolist(),
                      positionM=final[:3, 3].tolist(),
                      axisErrorDeg=axis_error(final[:3, :3], axis_goal), partial=len(planned) < steps)
        return {"position_m": [float(v) for v in final[:3, 3]], "partial": len(planned) < steps}

    def move_to_roll_deg(self, roll_deg: float) -> None:
        """Change only wrist roll, in safe increments, then wait for settling."""
        if not math.isfinite(roll_deg) or not self.body_limits[4][0] <= roll_deg <= self.body_limits[4][1]:
            raise ValueError("Roll-Ziel überschreitet Gelenkgrenzen")
        measured = self.current_joints()
        # Keep the other joints at their logical goals. Copying their measured
        # values would release the gravity load and lower the arm.
        base = self.commanded_joints()
        start_roll = measured[4]
        delta = roll_deg - start_roll
        if abs(delta) > 60:
            raise ValueError("Roll-Ziel ist mehr als 60° entfernt")
        steps = max(1, math.ceil(abs(delta) / 7))
        for index in range(1, steps):
            command = list(base)
            command[4] = start_roll + delta * index / steps
            self._send(command)
            time.sleep(0.12)
        final = list(base)
        final[4] = roll_deg
        try:
            self.settle_joints(final, tolerance_deg=1.0, settle_timeout_s=3.0)
        except RuntimeError as exc:
            raise RuntimeError(f"Roll-Ziel wurde nicht erreicht: {exc}") from exc

    def plan_relative_actions(self, actions: list[list[float]], start_observation: list[float],
                              check_collisions: bool = True) -> dict:
        """Plan the relative demo with the IK solver opened to the command range.

        ``check_collisions=False`` (UI switch) only logs self-collisions of the
        coarse URDF bodies instead of rejecting the plan.
        """
        model = getattr(self.kinematics, "robot", None)
        names = getattr(self.kinematics, "joint_names", None)
        widen = model is not None and names is not None and hasattr(model, "set_joint_limits")

        def set_solver_limits(limits) -> None:
            for name, (lower, upper) in zip(names, limits):
                model.set_joint_limits(name, math.radians(lower), math.radians(upper))

        if widen:
            set_solver_limits(self.command_limits)
        try:
            return self._plan_relative_actions(actions, start_observation, check_collisions)
        finally:
            if widen:
                set_solver_limits(self.body_limits)

    def _plan_relative_actions(self, actions: list[list[float]], start_observation: list[float],
                               check_collisions: bool = True) -> dict:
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

        # The demo was recorded up to the servo stops, so the replay may use
        # the command range (0.5° from the stop) instead of the 2.5° planning
        # margin of the search. On 29.11. a spray placed closer to the base
        # needed the shoulder 0.1° beyond the planning limit while grasping.
        replay_limits = [tuple(pair) for pair in self.command_limits]
        limit_hits: dict[int, float] = {}

        def valid_limits(joints: np.ndarray) -> bool:
            return (all(lower <= value <= upper for value, (lower, upper)
                        in zip(joints[:5], replay_limits)) and 0 <= joints[5] <= 100)

        def note_limit_hit(joints: np.ndarray) -> None:
            for index, (value, (lower, upper)) in enumerate(zip(joints[:5], replay_limits)):
                excess = max(lower - value, value - upper, 0.0)
                if excess > 0 and excess > abs(limit_hits.get(index, 0.0)):
                    limit_hits[index] = value

        model = getattr(self.kinematics, "robot", None)
        coarse_cache: dict[tuple[int, ...], frozenset] = {}
        fine_cache: dict[tuple[int, ...], frozenset] = {}

        def exact_pairs(joints: np.ndarray) -> frozenset:
            """Non-adjacent link pairs whose collision meshes overlap (~5 ms each)."""
            self.kinematics.forward_kinematics(joints)
            # Adjacent links of the SO-101 URDF touch even in its neutral pose.
            return frozenset((min(contact.parentA, contact.parentB), max(contact.parentA, contact.parentB))
                             for contact in model.self_collisions(False)
                             if abs(contact.parentA - contact.parentB) > 1)

        def collision_pairs(joints) -> frozenset:
            """Self-collision check with two-level caching (96 % of the planning
            time was spent here: 7311 mesh checks for a 1462-action demo).

            Coarse level: one exact check per 1° cell. If that check found any
            overlap, a collision is plausible nearby, so the configuration is
            checked again on a 0.25° grid. A configuration that only differs
            from a collision-free one by < 1° per joint reuses that result.
            """
            if model is None or not hasattr(model, "self_collisions"):
                return frozenset()
            joints = np.asarray(joints, dtype=float)
            coarse_key = tuple(np.floor(joints / COLLISION_COARSE_DEG).astype(int))
            coarse = coarse_cache.get(coarse_key)
            if coarse is None:
                coarse = coarse_cache[coarse_key] = exact_pairs(joints)
            if not coarse:
                return coarse
            fine_key = tuple(np.round(joints / COLLISION_FINE_DEG).astype(int))
            fine = fine_cache.get(fine_key)
            if fine is None:
                fine = fine_cache[fine_key] = exact_pairs(joints)
            return fine

        def demo_pairs(joints: np.ndarray) -> set[tuple[int, int]]:
            return set(collision_pairs(joints))

        # The URDF collision bodies are coarse: with the elbow folded (~95°) the
        # upper-arm and wrist bodies overlap although the real arm moved there
        # during the recording. An overlap that the demonstration itself shows
        # is therefore allowed; only overlaps that the demo never had count.
        start_allowed = demo_pairs(recorded_start)
        allowed_pairs = start_allowed

        ignored_collisions: dict[tuple[int, int], int] = {}  # Pair -> first action, when the check is off.
        current_action = [0]

        def collision_free(joints) -> bool:
            new_pairs = collision_pairs(joints) - allowed_pairs
            if not new_pairs:
                return True
            if check_collisions:
                return False
            for pair in new_pairs:
                ignored_collisions.setdefault(pair, current_action[0])
            return True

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
                # Both ends are checked as candidates; for steps below 2° the
                # midpoint adds nothing (it was 38 % of the planning time).
                if float(np.max(np.abs(delta[:5]))) > MIDPOINT_COLLISION_STEP_DEG and not collision_free(intermediate):
                    return None
            return [[float(v) for v in previous + delta * part / command_segments]
                    for part in range(1, command_segments)]

        demo_start_pose = self.kinematics.forward_kinematics(recorded_start)
        found_pose = self.kinematics.forward_kinematics(current)
        alignment = found_pose @ np.linalg.inv(demo_start_pose)
        layers: list[list[TrajectoryNode]] = []
        previous_layer = [TrajectoryNode(current, 0.0, -1, [])]
        # The relative trajectory may lead or lag the demo slightly (a few
        # degrees more elbow fold). On 30.11. it reached the upper-arm/wrist
        # overlap one action before the demo did (elbow > 92° in the URDF; the
        # real arm went to 94°). Allow overlaps the demo shows within ±0.5 s.
        row_pairs_all = [demo_pairs(row) for row in values]
        window = DEMO_COLLISION_WINDOW_ACTIONS
        for action_index, row in enumerate(values, start=1):
            current_action[0] = action_index
            nearby = row_pairs_all[max(0, action_index - 1 - window):action_index + window]
            allowed_pairs = start_allowed.union(*nearby)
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
                    for orientation_weight in (0.2, 0.1, 0.05, 0.02, 0.005, 0.001):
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
                            note_limit_hit(candidate)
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
                        if not collision_free(candidate):
                            new_pairs = sorted(collision_pairs(candidate) - allowed_pairs)
                            failure = ("Selbstkollision zwischen " + ", ".join(
                                f"{LINK_NAMES.get(a, a)}–{LINK_NAMES.get(b, b)}" for a, b in new_pairs)
                                + " (in der Demo an dieser Stelle nicht vorhanden)")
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
                if failure == "Gelenkgrenzen überschritten" and limit_hits:
                    index, value = max(limit_hits.items(), key=lambda item: max(
                        replay_limits[item[0]][0] - item[1], item[1] - replay_limits[item[0]][1]))
                    lower, upper = replay_limits[index]
                    bound = lower if value < lower else upper
                    failure += (f" ({JOINT_NAMES_DE[index]} bräuchte "
                                f"{value:.1f}°, Grenze {bound:.1f}°; Objekt liegt für diese Demo vermutlich "
                                "zu nah an oder zu weit von der Basis)")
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
        ignored = [{"pair": f"{LINK_NAMES.get(a, a)}–{LINK_NAMES.get(b, b)}", "firstAction": first}
                   for (a, b), first in sorted(ignored_collisions.items(), key=lambda item: item[1])]
        if ignored:
            record_motion("collision_check_disabled", ignoredCollisions=ignored)
        return {"start_joints": [float(v) for v in current], "actions": planned,
                "pre_action_waypoints": pre_action_waypoints, "ignored_collisions": ignored}

    def move_to_position_m(self, position_m: list[float],
                           orientation_tolerance_deg: float = SEARCH_ORIENTATION_TOLERANCE_DEG) -> dict:
        """Move the tool to an XYZ point while holding the search camera direction.

        ``orientation_tolerance_deg`` bounds the camera-direction change. A
        depth step may pass up to 8° so the arm can back away with elbow and
        wrist when the shoulder is at its servo limit. A move that starts
        already tilted may keep (but not increase) that tilt.
        """
        if len(position_m) != 3 or not all(math.isfinite(v) for v in position_m):
            raise ValueError("Ungültige XYZ-Zielposition")
        if not 1 <= orientation_tolerance_deg <= MAX_ORIENTATION_TOLERANCE_DEG:
            raise ValueError("Ungültige Toleranz für die Kameraausrichtung")
        target = np.asarray(position_m, dtype=float)
        initial = np.asarray(self.end_effector_position_m())
        # A 4 mm probe cannot be accepted as complete with the old fixed 5 mm
        # tolerance, even if the motor did not move at all.
        initial_distance = float(np.linalg.norm(target - initial))
        target_tolerance_m = min(0.005, max(0.001, initial_distance * 0.5))
        # A 5-joint arm moves sideways only by turning about the base, which
        # turns the camera too. The held orientation therefore rotates with the
        # azimuth of each point; a fixed world orientation blocked lateral moves
        # after 2-3 cm (5-8° of tolerance used up by the pan rotation).
        pan_center = self.pan_axis()
        if self.search_orientation is not None:
            base_orientation = self.search_orientation.copy()
            reference_azimuth = self.search_azimuth if self.search_azimuth is not None else base_azimuth(initial, pan_center)
        else:
            base_orientation = self.kinematics.forward_kinematics(np.asarray(self.current_joints()))[:3, :3].copy()
            reference_azimuth = base_azimuth(initial, pan_center)

        def orientation_for(point) -> np.ndarray:
            return azimuth_rotation(base_azimuth(point, pan_center) - reference_azimuth) @ base_orientation

        def arc_point(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
            """Interpolate radius, angle about the pan axis and height linearly.

            A straight chord between two points at the same radius dips
            inwards; at the shoulder stop even 0.4 mm inwards was refused.
            """
            center = np.array([pan_center[0], pan_center[1]])
            r0, r1 = (float(np.linalg.norm(p[:2] - center)) for p in (start, end))
            if min(r0, r1) < 0.02:
                return start + (end - start) * fraction
            a0, a1 = base_azimuth(start, pan_center), base_azimuth(end, pan_center)
            turn = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
            radius = r0 + (r1 - r0) * fraction
            angle = a0 + turn * fraction
            return np.array([center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle),
                             start[2] + (end[2] - start[2]) * fraction])

        orientation_target = orientation_for(target)
        start_tilt = self.camera_orientation_error(
            self.kinematics.forward_kinematics(np.asarray(self.current_joints(), dtype=float))[:3, :3],
            orientation_for(initial))
        tol = max(float(orientation_tolerance_deg), min(start_tilt + 0.5, MAX_ORIENTATION_TOLERANCE_DEG))
        if np.linalg.norm(target - initial) > 0.061:
            raise ValueError("Einzelschritt größer als 6 cm")
        deadline = time.monotonic() + 45
        best_error = math.inf
        for attempt in range(3):
            current = np.asarray(self.current_joints(), dtype=float)
            pose = self.kinematics.forward_kinematics(current)
            origin = pose[:3, 3].copy()
            distance = float(np.linalg.norm(target - origin))
            if distance > 0.061:
                raise RuntimeError("Gemessene Pose liegt mehr als 6 cm vom XYZ-Ziel entfernt")
            if distance < 0.001 and self.camera_orientation_error(pose[:3, :3], orientation_for(origin)) <= tol:
                return {"position_m": [float(v) for v in origin]}
            planned: list[list[float]] = []
            partial_path = False
            locked_roll = self.search_roll if self.search_roll is not None else float(current[4])
            locked_opening = float(current[5])
            # Try smaller Cartesian waypoints only if the very first one is
            # blocked. Once a safe prefix exists, let the visual search score
            # that measured view instead of discarding the entire move.
            for waypoint_m in (0.004, 0.002, 0.001):
                steps = max(1, math.ceil(distance / waypoint_m))
                planned = []
                # Interpolate from the measured pose, not a goal the motors
                # have not yet reached. The requested XYZ target stays fixed.
                previous = current.copy()
                seed = current.copy()
                blocked = False
                for index in range(1, steps + 1):
                    intermediate = pose.copy()
                    intermediate[:3, 3] = arc_point(origin, target, index / steps)
                    intermediate[:3, :3] = orientation_for(intermediate[:3, 3])
                    options = []
                    # Very small orientation weights let a joint at its servo
                    # limit be bypassed: at the SO-101 shoulder stop, 1 cm back
                    # needs only ~2-3° camera tilt, but weights >= 0.01 left the
                    # IK 2-6 mm short of the point.
                    for weight in (0.2, 0.1, 0.05, 0.03, 0.01, 0.003, 0.001):
                        candidate = np.asarray(self.kinematics.inverse_kinematics(
                            seed, intermediate, position_weight=1.0,
                            orientation_weight=weight, max_iters=20,
                        ), dtype=float)
                        if candidate.shape != (6,) or not np.isfinite(candidate).all():
                            continue
                        candidate[4] = locked_roll
                        candidate[5] = locked_opening
                        if any(not lower <= value <= upper for value, (lower, upper) in zip(candidate[:5], self.body_limits)) or not 0 <= candidate[5] <= 100:
                            continue
                        projected = self.kinematics.forward_kinematics(candidate)
                        if (np.linalg.norm(projected[:3, 3] - intermediate[:3, 3]) <= 0.002
                                and self.camera_orientation_error(projected[:3, :3], intermediate[:3, :3]) <= tol):
                            # Verify the whole joint interpolation, including
                            # the midpoint of each controller command.
                            segments = max(1, math.ceil(float(np.max(np.abs(candidate - previous))) / 7.5))
                            if segments > 40:
                                continue
                            start_pose = self.kinematics.forward_kinematics(previous)
                            safe = True
                            for part in range(1, 2 * segments):
                                fraction = part / (2 * segments)
                                joints = previous + (candidate - previous) * fraction
                                through = self.kinematics.forward_kinematics(joints)
                                expected = start_pose[:3, 3] * (1 - fraction) + projected[:3, 3] * fraction
                                if (np.linalg.norm(through[:3, 3] - expected) > 0.002
                                        or self.camera_orientation_error(through[:3, :3], orientation_for(expected)) > tol):
                                    safe = False
                                    break
                            if safe:
                                options.append((segments, float(np.max(np.abs(candidate - previous))), candidate))
                    if not options:
                        blocked = True
                        break
                    segments, _, solved = min(options, key=lambda option: (option[0], option[1]))
                    for part in range(1, segments + 1):
                        joints = previous + (solved - previous) * part / segments
                        planned.append([float(v) for v in joints])
                    previous = solved
                    seed = solved
                if planned or not blocked:
                    partial_path = blocked
                    break
            if not planned:
                raise RuntimeError(f"XYZ-Ziel mit höchstens {tol:.0f}° Kameraabweichung und sicherem Gelenkpfad nicht erreichbar")
            # Preflight each complete correction before sending any part of it.
            needs_replan = False
            orientation_missed = False
            for command_index, command in enumerate(planned):
                final_waypoint = command_index == len(planned) - 1
                if time.monotonic() >= deadline:
                    raise RuntimeError("XYZ-Bewegung überschritt 45 Sekunden")
                measured_joints = self.current_joints()
                if max(abs(a - b) for a, b in zip(command, measured_joints)) > 8:
                    needs_replan = True
                    break
                try:
                    if final_waypoint:
                        # Correct the steady-state error fully at the target.
                        settled_joints = self.settle_joints(command, tolerance_deg=0.5, settle_timeout_s=3.0)
                    else:
                        # Intermediate points only need quiet encoders; the
                        # learned offset already carries the load. Settling
                        # every 4 mm made one 2.5 cm search step take ~9 s.
                        self._send(command)
                        settled_joints = wait_for_joint_settle(self.current_joints, timeout_s=1.5)
                except RuntimeError as exc:
                    if "erreichte das Gelenkziel nicht" not in str(exc):
                        # Encoders never became quiet: stop at the last verified goal.
                        try:
                            self.hold_position(command)
                        except (RuntimeError, ValueError) as hold_exc:
                            record_motion("xyz_hold_failed", error=str(hold_exc))
                        raise
                    # The joint stayed short despite compensation. Judge the
                    # quiet measured pose with the Cartesian path checks below.
                    settled_joints = self.current_joints()
                measured_step = self.kinematics.forward_kinematics(np.asarray(settled_joints))
                commanded_step = self.kinematics.forward_kinematics(np.asarray(command))
                measured_position = measured_step[:3, 3]
                direction = (target - origin) / distance if distance > 1e-9 else np.zeros(3)
                displacement = measured_position - origin
                along_path = float(np.dot(displacement, direction))
                cross_track = float(np.linalg.norm(displacement - along_path * direction))
                record_motion("xyz_waypoint", targetPositionM=position_m,
                              commandedJoints=command, measuredJoints=settled_joints,
                              commandedToolPose=commanded_step.tolist(),
                              toolPose=measured_step.tolist(),
                              jointErrorMaxDeg=max(abs(a - b) for a, b in zip(command, settled_joints)),
                              crossTrackErrorM=cross_track,
                              cameraDirectionErrorDeg=self.camera_orientation_error(
                                  measured_step[:3, :3], orientation_for(measured_step[:3, 3])))
                # Encoder quietness alone does not mean that the commanded
                # Cartesian path was followed. A stalled joint can push the
                # camera sideways/downward while the IK still targets the line.
                if cross_track > PATH_DEVIATION_LIMIT_M or along_path < -PATH_DEVIATION_LIMIT_M:
                    # Keep the same target active briefly; do not issue another
                    # IK waypoint while the motors may still be catching up.
                    recovery_deadline = min(deadline, time.monotonic() + 0.8)
                    while time.monotonic() < recovery_deadline:
                        time.sleep(0.1)
                        settled_joints = self.current_joints()
                        measured_step = self.kinematics.forward_kinematics(np.asarray(settled_joints))
                        measured_position = measured_step[:3, 3]
                        displacement = measured_position - origin
                        along_path = float(np.dot(displacement, direction))
                        cross_track = float(np.linalg.norm(displacement - along_path * direction))
                        if cross_track <= PATH_DEVIATION_LIMIT_M and along_path >= -PATH_DEVIATION_LIMIT_M:
                            record_motion("xyz_path_recovered", targetPositionM=position_m,
                                          measuredJoints=settled_joints,
                                          measuredPositionM=measured_position.tolist())
                            break
                if cross_track > PATH_DEVIATION_LIMIT_M or along_path < -PATH_DEVIATION_LIMIT_M:
                    record_motion("xyz_path_blocked", targetPositionM=position_m,
                                  commandedJoints=command,
                                  measuredJoints=settled_joints,
                                  measuredPositionM=measured_position.tolist(),
                                  crossTrackErrorM=cross_track)
                    # A rejected path needs a safe stop at the measured pose.
                    # The rejected goal remains visible in diagnostics.
                    try:
                        self.hold_position(command)
                    except (RuntimeError, ValueError) as exc:
                        record_motion("xyz_hold_failed", error=str(exc))
                    raise RuntimeError(
                        "SO-101 wich vom geplanten XYZ-Pfad ab "
                        f"(Querabweichung {cross_track * 1000:.1f} mm); Bewegung gestoppt"
                    )
                if self.camera_orientation_error(measured_step[:3, :3], orientation_for(measured_step[:3, 3])) > tol:
                    needs_replan = True
                    orientation_missed = True
                    break
            if needs_replan:
                if attempt < 2:
                    self.sync_command_state()
                    continue
                if orientation_missed:
                    measured_error = self.camera_orientation_error(measured_step[:3, :3], orientation_for(measured_step[:3, 3]))
                    raise RuntimeError(
                        f"Kameraausrichtung blieb trotz Nachkorrekturen über {tol:.0f}° vom Suchstart entfernt "
                        f"({measured_error:.1f}°)"
                    )
                actual = self.end_effector_position_m()
                if math.dist(actual, initial) >= 0.001:
                    try:
                        self.hold_position()
                    except (RuntimeError, ValueError) as exc:
                        record_motion("xyz_hold_failed", error=str(exc))
                    raise RuntimeError("SO-101 erreichte das XYZ-Ziel nach zwei Nachkorrekturen nicht")
                raise RuntimeError("SO-101 bewegte sich trotz zwei Nachkorrekturen nicht zum XYZ-Ziel")
            actual = wait_for_position(self.end_effector_position_m, position_m, require_target=False)
            measured = self.kinematics.forward_kinematics(np.asarray(self.current_joints(), dtype=float))
            measured_error = self.camera_orientation_error(measured[:3, :3], orientation_for(measured[:3, 3]))
            if measured_error > tol:
                raise RuntimeError(f"Kameraausrichtung weicht um {measured_error:.1f}° vom Suchstart ab")
            error = math.dist(actual, position_m)
            best_error = min(best_error, error)
            if partial_path and math.dist(actual, initial) >= 0.001:
                self.sync_command_state()
                return {"position_m": actual}
            if error <= target_tolerance_m:
                self.sync_command_state()
                return {"position_m": actual}
            if attempt < 2:
                # Replan from encoders, not from the last commanded joint pose.
                self.sync_command_state()
        # A large miss is not a completed XYZ probe. Returning the measured
        # position here made the next search start lower without reporting that
        # the fixed absolute target was never reached.
        if math.dist(actual, initial) >= 0.001:
            try:
                self.hold_position()
            except (RuntimeError, ValueError) as exc:
                record_motion("xyz_hold_failed", error=str(exc))
            raise RuntimeError(
                "SO-101 erreichte das XYZ-Ziel nach zwei Nachkorrekturen nicht "
                f"(bester Abstand {best_error * 1000:.1f} mm, zuletzt {error * 1000:.1f} mm)"
            )
        raise RuntimeError(
            "SO-101 bewegte sich trotz zwei Nachkorrekturen nicht zum XYZ-Ziel "
            f"(bester Abstand {best_error * 1000:.1f} mm, zuletzt {error * 1000:.1f} mm)"
        )


def main() -> None:
    hardware = SO101Hardware()
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                method = request["method"]
                if method not in {"connect", "connect_gazebo", "configure_gazebo_profile", "disconnect", "current_joints", "sync_command_state", "lock_search_orientation", "clear_search_orientation", "pan_axis", "end_effector_position_m", "motion_state",
                                  "move_to_position_m", "move_to_roll_deg", "send_action", "plan_relative_actions",
                                  "commanded_joints", "settle_joints", "hold_position", "joint_limits", "camera_axis",
                                  "move_to_joints", "move_to_view"}:
                    raise ValueError("Unbekannter Roboterbefehl")
                result = getattr(hardware, method)(**request.get("params", {}))
                print(json.dumps({"ok": True, "result": result}), flush=True)
            except Exception as exc:
                print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
    finally:
        hardware.disconnect()


if __name__ == "__main__":
    main()
