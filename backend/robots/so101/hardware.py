"""SO-101 follower (real servos or Gazebo) with kinematics, limits and settling.

Runs inside the LeRobot Python environment; see ``worker.py``.
"""

from __future__ import annotations

from typing import Any

import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

from backend.errors import JointTargetNotReached, MotionLimitError, MotionStopped, ServoOverloadError
from backend.robots.motion_diagnostics import record_motion
from backend.robots.so101.cartesian_motion import CartesianMotion
from backend.robots.so101.constants import (
    ALL_NAMES,
    BODY_LIMITS_DEG,
    COMMAND_CLIP_TOLERANCE,
    COMMAND_MARGIN_DEG,
    JOINT_APPROACH_STEP,
    JOINT_NAMES,
    LOAD_STOP_COMMANDS,
    LOAD_STOP_FRACTION,
    MAX_COMMAND_STEP,
    MAX_JOINT_OFFSET_DEG,
    OFFSET_JOINTS,
    SETTLE_GAIN,
    SETTLE_ITERATIONS,
    TEMPERATURE_CHECK_INTERVAL_S,
    TEMPERATURE_CONFIRM_READS,
    TEMPERATURE_MARGIN_C,
)
from backend.robots.so101.gazebo import GazeboRobot
from backend.robots.so101.geometry import base_azimuth, drop_adjacent_collision_pairs, rotation_distance_deg
from backend.robots.so101.replay_planning import ReplayPlanning
from backend.robots.so101.servo_setup import calibrated_body_limits, configure_without_torque_drop
from backend.robots.so101.settling import wait_for_joint_settle


def load_percent(value: Any) -> float:
    """Present_Load as % of maximum torque, without its direction.

    The STS3215 sends 0-1000 (0-100 %) with the direction in bit 10. The bus reader
    may already have turned that bit into a sign: masking a negative value then read
    a light load (-20) as 100.4 % and stopped every motion that pushed the other way.
    """
    raw = int(value)
    return (-raw if raw < 0 else raw & 0x3FF) / 10


class SO101Hardware(CartesianMotion, ReplayPlanning):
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
        # Planning limits from the calibration, before widening to a recorded pose.
        self.calibrated_limits: list[tuple[float, float]] = list(self.body_limits)
        self.gazebo_profile = None
        self.search_orientation: np.ndarray | None = None
        self.search_roll: float | None = None
        self.search_azimuth: float | None = None
        # Optional measured transform from gripper_frame_link to the wrist
        # camera's optical frame (+Z forward). Do not guess a real mount pose.
        self.tool_to_camera: np.ndarray | None = None
        # Set by Stop (from the worker's reader thread, also while a motion runs);
        # every joint command checks it. Cleared when the next robot task starts.
        self.stop_requested = threading.Event()
        # Load and temperature limits per servo, read from the servos at connect.
        self.load_watch: dict | None = None
        self._overload_count: dict[str, int] = {}
        self._temperature_checked_at = 0.0
        raw_transform = os.getenv("SO101_TOOL_TO_CAMERA")
        if raw_transform:
            transform = np.asarray(json.loads(raw_transform), dtype=float)
            if (transform.shape != (4, 4) or not np.isfinite(transform).all()
                    or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-5)
                    or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-3)
                    or np.linalg.det(transform[:3, :3]) < 0.999):
                raise ValueError("SO101_TOOL_TO_CAMERA must be a rigid 4×4 transform")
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
                raise FileNotFoundError(f"URDF not found: {path}")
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
            raise RuntimeError("Robot is already connected")
        from lerobot.model.kinematics import RobotKinematics
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

        kinematics = RobotKinematics(
            self._urdf(urdf_path), target_frame_name="gripper_frame_link",
            joint_names=list(JOINT_NAMES),
        )
        drop_adjacent_collision_pairs(kinematics)
        robot = SOFollower(SOFollowerRobotConfig(port=port, id=robot_id, use_degrees=True))
        # connect() calls configure(), which drops the torque; do it only when needed.
        original_configure = robot.configure
        robot.configure = lambda: None
        try:
            robot.connect(calibrate=False)
            robot.configure = original_configure
            reconfigured = configure_without_torque_drop(robot)
            record_motion("follower_configure", reconfigured=reconfigured)
            if not robot.is_calibrated:
                if not robot.calibration_fpath.is_file():
                    raise RuntimeError(f"SO-101 calibration file missing: {robot.calibration_fpath}")
                raise RuntimeError(
                    f"SO-101 calibration at {robot.calibration_fpath} does not match the motors"
                )
            self.robot = robot
            self.kinematics = kinematics
            calibration = getattr(robot, "calibration", {}) or {}
            self._apply_body_limits(calibrated_body_limits(calibration),
                                    calibrated_body_limits(calibration, margin_deg=COMMAND_MARGIN_DEG))
            self._reset_command_state()
            self._init_load_watch()
            return {"joints": self.last_command, "position_m": self.end_effector_position_m(),
                    "jointLimits": self.joint_limits()}
        except Exception:
            if robot.is_connected:
                robot.disconnect()
            raise

    def request_stop(self) -> None:
        """Stop: the next joint command raises MotionStopped; the arm holds its last goal."""
        self.stop_requested.set()
        record_motion("stop_requested")

    def clear_stop(self) -> None:
        """Allow motion again; called when the next robot task starts."""
        self.stop_requested.clear()

    def _init_load_watch(self) -> None:
        """Read each servo's own protection settings as the limits of the load watch."""
        self.load_watch, self._overload_count = None, {}
        bus = getattr(self.robot, "bus", None)
        if bus is None:  # Gazebo
            return
        motors = [name for name in bus.motors if name != "gripper"]
        try:
            overload = bus.sync_read("Overload_Torque", motors, normalize=False)
            temperature = bus.sync_read("Max_Temperature_Limit", motors, normalize=False)
        except Exception as exc:  # noqa: BLE001 - a missing register must not block the arm
            record_motion("load_watch_unavailable", error=str(exc))
            return
        load_limits = {name: LOAD_STOP_FRACTION * float(overload[name]) for name in motors if 0 < float(overload[name]) <= 100}
        temperature_limits = {name: float(temperature[name]) - TEMPERATURE_MARGIN_C for name in motors if float(temperature[name]) > TEMPERATURE_MARGIN_C}
        self.load_watch = {"motors": motors, "loadLimitPct": load_limits, "overloadPct": {name: float(overload[name]) for name in motors},
                           "temperatureLimitC": temperature_limits}
        record_motion("load_watch", loadLimitPct=load_limits, temperatureLimitC=temperature_limits)

    def _check_servo_load(self) -> dict[str, float] | None:
        """Load in % of maximum torque per watched servo; raises near the servo's own cut-off."""
        watch = self.load_watch
        if not watch:
            return None
        bus = self.robot.bus
        try:
            raw = bus.sync_read("Present_Load", watch["motors"], normalize=False)
        except Exception as exc:  # noqa: BLE001
            record_motion("load_read_failed", error=str(exc))
            return None
        loads = {name: load_percent(value) for name, value in raw.items()}
        for name in watch["motors"]:
            over = name in watch["loadLimitPct"] and loads.get(name, 0.0) >= watch["loadLimitPct"][name]
            self._overload_count[name] = self._overload_count.get(name, 0) + 1 if over else 0
        tripped = [name for name, count in self._overload_count.items() if count >= LOAD_STOP_COMMANDS]
        if tripped:
            name = max(tripped, key=lambda item: loads[item])
            record_motion("servo_overload", loadPct=loads, joint=name)
            self._overload_count = {}
            raise ServoOverloadError(
                f"{name} at {loads[name]:.0f} % load for {LOAD_STOP_COMMANDS} commands (the servo switches off at "
                f"{watch['overloadPct'][name]:.0f} %): motion stopped, the arm holds its pose")
        now = time.monotonic()
        if watch["temperatureLimitC"] and now - self._temperature_checked_at >= TEMPERATURE_CHECK_INTERVAL_S:
            self._temperature_checked_at = now
            try:
                temperatures = bus.sync_read("Present_Temperature", list(watch["temperatureLimitC"]), normalize=False)
            except Exception as exc:  # noqa: BLE001
                record_motion("temperature_read_failed", error=str(exc))
            else:
                hot = self._confirmed_hot(bus, temperatures, watch["temperatureLimitC"])
                if hot:
                    name = max(hot, key=hot.get)
                    record_motion("servo_overheat", temperatureC=hot)
                    raise ServoOverloadError(f"{name} at {hot[name]:.0f} °C, close to its limit: motion stopped, let the servo cool down")
        return loads

    @staticmethod
    def _confirmed_hot(bus, temperatures: dict, limits: dict[str, float]) -> dict[str, float]:
        """Servos above their limit in every one of TEMPERATURE_CONFIRM_READS reads.

        Single reads came back as 87 °C and 150 °C from a servo that cuts off at 70 °C
        and kept running: a corrupt read, and it stopped the action. Heating takes
        minutes, so a hot value is read again at once and only counts if it stays.
        """
        hot = {name: float(value) for name, value in temperatures.items() if float(value) >= limits[name]}
        for _ in range(TEMPERATURE_CONFIRM_READS - 1):
            if not hot:
                break
            try:
                again = bus.sync_read("Present_Temperature", list(hot), normalize=False)
            except Exception as exc:  # noqa: BLE001
                record_motion("temperature_read_failed", error=str(exc))
                return {}
            unconfirmed = {name: value for name, value in hot.items() if float(again.get(name, 0)) < limits[name]}
            if unconfirmed:
                record_motion("temperature_read_discarded", temperatureC=unconfirmed,
                              reread={name: float(again.get(name, 0)) for name in unconfirmed})
            hot = {name: min(value, float(again[name])) for name, value in hot.items() if name not in unconfirmed}
        return hot

    def disconnect(self, keep_torque: bool = False) -> None:
        """Close the bus. ``keep_torque`` leaves the servos holding their last goal,
        e.g. when RoboCrew takes the arm over; otherwise the arm went limp and
        sagged until the next controller enabled torque again."""
        if self.robot is not None:
            config = getattr(self.robot, "config", None)
            if config is not None and hasattr(config, "disable_torque_on_disconnect"):
                config.disable_torque_on_disconnect = not keep_torque
            self.robot.disconnect()
        self.robot = self.kinematics = self.last_command = self.command_baseline = self.gazebo_profile = self.search_orientation = self.search_roll = None
        self.last_good_command = None
        self.load_watch = None
        self.joint_offset = [0.0] * 6
        self.body_limits = [tuple(map(float, pair)) for pair in BODY_LIMITS_DEG]
        self.command_limits = list(self.body_limits)
        self.calibrated_limits = list(self.body_limits)

    def _apply_body_limits(self, limits: list[tuple[float, float]],
                           command_limits: list[tuple[float, float]] | None = None,
                           calibrated: bool = True) -> None:
        """Planning limits for checks and the IK solver; wider command limits for the servo goal."""
        self.body_limits = [tuple(map(float, pair)) for pair in limits]
        if calibrated:
            self.calibrated_limits = list(self.body_limits)
        self.command_limits = [tuple(map(float, pair)) for pair in (command_limits or limits)]
        model = getattr(self.kinematics, "robot", None)
        names = getattr(self.kinematics, "joint_names", None)
        if model is not None and names is not None and hasattr(model, "set_joint_limits"):
            for name, (lower, upper) in zip(names, self.body_limits):
                model.set_joint_limits(name, math.radians(lower), math.radians(upper))
        record_motion("joint_limits", limitsDeg=self.body_limits)

    def joint_limits(self) -> list[list[float]]:
        return [list(pair) for pair in self.body_limits]

    def allow_recorded_pose(self, joints: list[float]) -> list[list[float]]:
        """Widen the planning limits to a pose the follower held in the recording.

        Planning keeps CALIBRATION_MARGIN_DEG from the servo stop, but the follower
        demonstrably stood closer in the demo: in one run the shoulder at -97.6°,
        the planning limit at -95.7°. Clamped, the camera started 5 mm off and
        1.9° flatter than the demo view, and the search could not make it up
        (the shoulder would have had to go further). Never beyond the command
        limits; the widening lasts until the next recorded pose or reconnect.
        """
        widened = [(max(command[0], min(base[0], float(value))), min(command[1], max(base[1], float(value))))
                   for value, base, command in zip(joints[:5], self.calibrated_limits, self.command_limits)]
        widened += list(self.calibrated_limits[5:])
        if widened != list(self.body_limits):
            self._apply_body_limits(widened, self.command_limits, calibrated=False)
            record_motion("limits_widened_to_recording", recordedJoints=[float(v) for v in joints[:5]],
                          limitsDeg=widened)
        return self.joint_limits()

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
            raise RuntimeError("Robot is already connected")
        from lerobot.model.kinematics import RobotKinematics
        kinematics = RobotKinematics(
            self._urdf(urdf_path), target_frame_name="gripper_frame_link",
            joint_names=list(JOINT_NAMES),
        )
        drop_adjacent_collision_pairs(kinematics)
        robot = GazeboRobot(bridge_url)
        robot.get_observation()
        self.robot = robot
        self.kinematics = kinematics
        self._reset_command_state()
        self.gazebo_profile = "default"
        return {"joints": self.last_command, "position_m": self.end_effector_position_m()}

    def configure_gazebo_profile(self, profile: str) -> dict:
        if not isinstance(self.robot, GazeboRobot):
            raise RuntimeError("Gazebo profile requires a Gazebo connection")
        if profile not in {"default", "ros-pai-cube"}:
            raise ValueError("Unknown Gazebo profile")
        if self.gazebo_profile == profile:
            return {"profile": profile}
        from lerobot.model.kinematics import RobotKinematics
        if profile == "ros-pai-cube":
            urdf = Path(__file__).resolve().parents[3] / "sim/generated/so_arm101_pai_cube.urdf"
            if not urdf.is_file():
                raise FileNotFoundError(f"ROS PAI URDF missing: {urdf}")
            names = [f"{name}_joint" for name in JOINT_NAMES]
        else:
            urdf = Path(self._urdf(None))
            names = list(JOINT_NAMES)
        kinematics = RobotKinematics(str(urdf), target_frame_name="gripper_frame_link", joint_names=names)
        drop_adjacent_collision_pairs(kinematics)
        self.robot.gripper_degrees = profile == "ros-pai-cube"
        self.kinematics = kinematics
        self.gazebo_profile = profile
        self._reset_command_state()
        return {"profile": profile}

    def current_joints(self) -> list[float]:
        if self.robot is None:
            raise RuntimeError("SO-101 is not connected")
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
            raise RuntimeError("SO-101 is not connected")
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

    def _send(self, target: list[float], max_delta: float = MAX_COMMAND_STEP, *, holding: bool = False,
              compensate: bool = True) -> None:
        """Send one joint goal. ``holding`` marks the goal that keeps the arm in place
        after a failure; it is the only command allowed after Stop.

        ``compensate=False`` sends ``target`` as the physical goal, without the
        learned correction: the demo replay is planned in the recording's command
        space, where the follower's sag is part of the motion.
        """
        if self.stop_requested.is_set() and not holding:
            raise MotionStopped("Motion stopped")
        if len(target) != 6 or not all(math.isfinite(v) for v in target):
            raise ValueError("Invalid joint action")
        target = [float(v) for v in target]
        # Jump limits apply to logical goals; the small learned offset is not motion.
        previous = self.command_baseline or self.last_command or self.current_joints()
        if compensate:
            physical = self._physical_goal(target)
            compared = previous
        else:
            physical = [min(upper, max(lower, value)) for value, (lower, upper)
                        in zip(target[:5], self.command_limits)] + [target[5]]
            compared = self._physical_goal(previous)
            # The logical goal that the held physical goal stands for.
            target = [value - (self.joint_offset[joint] if joint in OFFSET_JOINTS else 0.0)
                      for joint, value in enumerate(physical)]
        if max(abs(a - b) for a, b in zip(physical if not compensate else target, compared)) > max_delta:
            raise MotionLimitError(f"Joint jump over {max_delta:g} units; motion aborted")
        actual = self.robot.send_action({f"{name}.pos": v for name, v in zip(ALL_NAMES, physical)})
        commanded = [float(actual[f"{name}.pos"]) for name in ALL_NAMES]
        if max(abs(a - b) for a, b in zip(commanded, physical)) > COMMAND_CLIP_TOLERANCE:
            raise RuntimeError("LeRobot clipped the target command")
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
        loads = self._check_servo_load()
        record_motion("joint_command", targetJoints=target, physicalJoints=physical,
                      jointOffset=list(self.joint_offset), loadPct=loads,
                      measuredJoints=measured,
                      toolPose=measured_pose.tolist() if measured_pose is not None else None,
                      cameraPose=camera_pose.tolist() if camera_pose is not None else None)

    def send_action(self, joints: list[float], compensate: bool = True) -> None:
        self._send(joints, compensate=compensate)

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
            raise ValueError("Invalid joint target")
        if not 0 < tolerance_deg <= 10 or not 0 < settle_timeout_s <= 30:
            raise ValueError("Invalid tolerance or timeout")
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
        raise JointTargetNotReached(
            f"SO-101 did not reach the joint target: {ALL_NAMES[worst]} stays {abs(error):.1f}° away "
            f"(offset {self.joint_offset[worst]:+.1f}°)"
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
        if (good is not None and max(abs(a - b) for a, b in zip(good, base)) <= MAX_COMMAND_STEP
                and max(abs(a - b) for a, b in zip(good, measured)) <= MAX_COMMAND_STEP):
            hold = list(good)
        else:
            # No verified goal nearby: keep the measured pose, but with the
            # learned offset applied so the load is still carried.
            self.command_baseline = measured
            hold = list(measured)
        self._send(hold, holding=True)
        record_motion("motion_hold", failedTargetJoints=failed_target,
                      measuredJoints=measured, holdJoints=hold, jointOffset=list(self.joint_offset))
        return hold

    def _optical_axis_local(self) -> np.ndarray:
        return self.tool_to_camera[:3, 2] if self.tool_to_camera is not None else np.array([0.0, 0.0, 1.0])

    def move_to_joints(self, joints: list[float], tolerance_deg: float = 1.0) -> list[float]:
        """Return exactly to a recorded joint pose (e.g. the best search view).

        Steps of at most JOINT_APPROACH_STEP from the current goal; only the final goal is
        settled with the steady-state correction.
        """
        if len(joints) != 6 or not all(math.isfinite(v) for v in joints):
            raise ValueError("Invalid joint target")
        target = [float(v) for v in joints]
        for value, (lower, upper) in zip(target[:5], self.command_limits):
            if not lower - 0.5 <= value <= upper + 0.5:
                raise MotionLimitError("Joint target exceeds joint limits")
        start = np.asarray(self.commanded_joints(), dtype=float)
        goal = np.asarray(target)
        steps = max(1, math.ceil(float(np.max(np.abs(goal - start))) / JOINT_APPROACH_STEP))
        for index in range(1, steps):
            self._send([float(v) for v in start + (goal - start) * index / steps])
            wait_for_joint_settle(self.current_joints, timeout_s=1.5)
        return self.settle_joints(target, tolerance_deg=tolerance_deg, settle_timeout_s=4.0)
