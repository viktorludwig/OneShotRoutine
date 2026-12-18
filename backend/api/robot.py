"""Robot endpoints: connect, disconnect, stop, reference pose and the Gazebo cube."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.robots.so101.constants import JOINT_APPROACH_STEP, POSE_REACHED_DEG
from backend import state
from backend.config import APP_SETTINGS_PATH, FOLLOWER_PORT, GAZEBO_BRIDGE_URL, PAI_CUBE_DATASET_KEY, SIM_DATASET_KEY
from backend.demos.datasets import (
    has_joint_reference, reference_actions, reference_actions_by_arm, reference_duration,
)
from backend.demos.replay import moving_arms
from backend.robots.arms import ARM_PORTS, activate_arm, arm_of_port, close_robots, connect_arm, connected_arms
from backend.robots.motion_diagnostics import record_motion

router = APIRouter()


# Reference joints at most this far beyond a joint limit are moved onto the limit.
REFERENCE_CLAMP_DEG = 4.0
# Each reference waypoint must be reached within this much before the next one is sent.
# Loaded joints stop a few degrees short (P-only servo control); settle_joints corrects
# that at the end. On the XLeRobot arm the elbow lagged 3.1-3.2° (Pi run), so 3° failed.
REFERENCE_WAYPOINT_TOLERANCE_DEG = 4.5


class RobotConnection(BaseModel):
    port: str = Field(default="", max_length=200)
    # Calibration file; without one it follows from the port (see ARM_PORTS).
    robot_id: str | None = Field(default=None, min_length=1, max_length=100)
    urdf_path: str | None = None
    mode: str = Field(default="hardware", pattern="^(hardware|gazebo)$")
    gazebo_url: str = GAZEBO_BRIDGE_URL


def check_reference_arm(ref: dict[str, Any]) -> None:
    """Switch to the arm the reference was recorded with. Its joint angles must not
    drive the other arm: calibrations and ranges differ, so they are another pose."""
    recorded = ref.get("arm")
    if not recorded or activate_arm(recorded):
        return
    if state.robot_arm and recorded != state.robot_arm:
        raise HTTPException(409, f"The reference was recorded with the {recorded} arm, but only the {state.robot_arm} arm is connected: "
                                 f"connect {ARM_PORTS[recorded][0]}")


def check_reference_camera(ref: dict[str, Any]) -> None:
    """The search looks through the wrist camera of the arm it moves."""
    camera = getattr(state.camera, "device", None) if state.camera.source == "usb" else None
    if ref.get("arm") and camera and camera != ref["arm"]:
        raise HTTPException(409, f"The search moves the {ref['arm']} arm but the {camera} camera is open: choose camera {ref['arm']}")


def reset_gazebo_cube() -> None:
    request = Request(state.camera.gazebo_url + "/reset-cube", data=b"{}", method="POST")
    try:
        with urlopen(request, timeout=30) as response:
            if not json.load(response).get("ok"):
                raise RuntimeError("Gazebo did not reset the cube")
    except HTTPError as exc:
        try:
            detail = json.load(exc).get("error", str(exc))
        except (ValueError, OSError):
            detail = str(exc)
        raise RuntimeError(f"Cube reset in Gazebo failed: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Cube reset in Gazebo failed: {exc}") from exc


def randomize_gazebo_cube() -> dict[str, float]:
    request = Request(state.camera.gazebo_url + "/randomize-cube", data=b"{}", method="POST")
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as exc:
        try:
            detail = json.load(exc).get("error", str(exc))
        except (ValueError, OSError):
            detail = str(exc)
        raise RuntimeError(f"Cube offset in Gazebo failed: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Cube offset in Gazebo failed: {exc}") from exc


def last_follower_port() -> str:
    try:
        value = json.loads(APP_SETTINGS_PATH.read_text()).get("followerPort", "")
        return value if isinstance(value, str) and len(value) <= 200 else ""
    except (OSError, ValueError, AttributeError):
        return ""


def remember_follower_port(port: str) -> None:
    APP_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = APP_SETTINGS_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps({"followerPort": port}))
    temporary.replace(APP_SETTINGS_PATH)


@router.post("/api/robot/connect")
def connect_robot(connection: RobotConnection) -> dict[str, Any]:
    if not state.robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Robot is already running a task")
    try:
        gazebo_url = None
        if connection.mode == "gazebo":
            parsed = urlsplit(connection.gazebo_url)
            if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
                    or parsed.username or parsed.password or parsed.path not in {"", "/"}):
                raise HTTPException(422, "Gazebo bridge must be a local HTTP address")
            gazebo_url = connection.gazebo_url.rstrip("/")
        port = connection.port.strip() or FOLLOWER_PORT or last_follower_port()
        if connection.mode != "gazebo" and not port:
            raise HTTPException(422, "Follower port is missing")
        arm = arm_of_port(port) if connection.mode == "hardware" else None
        if arm is not None:
            if arm in connected_arms():
                raise HTTPException(409, f"The {arm} arm is already connected")
            if state.robot.connected and not connected_arms():
                raise HTTPException(409, "Another robot is connected: disconnect it first")
            result = connect_arm(arm, port, connection.robot_id, connection.urdf_path)
        else:
            result = state.robot.connect(port, connection.robot_id or "follower", connection.urdf_path,
                                         gazebo_url=gazebo_url)
            state.robot_arm = None
        if connection.mode == "hardware":
            try:
                remember_follower_port(port)
            except OSError:
                pass  # A successful hardware connection must not fail on settings I/O.
        if gazebo_url:
            state.camera.set_gazebo(gazebo_url)
            try:
                state.camera.frame()
            except Exception:
                state.robot.close()
                state.camera.set_index(state.camera.index, state.camera.device)
                raise
        with state.reference_lock:
            state.matched_search = None
            state.matched_reference_revision = None
        return result
    except HTTPException:
        raise
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        state.robot_task_lock.release()


class ArmsConnection(BaseModel):
    # The arm that searches the object first.
    arms: list[Literal["left", "right"]] = Field(min_length=1, max_length=2)


@router.post("/api/robot/connect-arms")
def connect_arms(request: ArmsConnection) -> dict[str, Any]:
    """Connect the arms an action needs. Arms that are already connected stay so,
    also ones it does not need: releasing their torque would drop them."""
    if not state.robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Robot is already running a task")
    try:
        if state.robot.connected and not connected_arms():
            raise HTTPException(409, "Another robot is connected: disconnect it first")
        before = connected_arms()
        for arm in dict.fromkeys(request.arms):
            try:
                connect_arm(arm)
            except (RuntimeError, OSError, ValueError) as exc:
                raise HTTPException(503, f"Could not connect the {arm} arm ({ARM_PORTS[arm][0]}): {exc}") from exc
        activate_arm(request.arms[0])
        new = [arm for arm in connected_arms() if arm not in before]
        if new:
            with state.reference_lock:
                state.matched_search = None
                state.matched_reference_revision = None
        return {"connectedArms": connected_arms(), "newlyConnected": new}
    finally:
        state.robot_task_lock.release()


@router.post("/api/robot/disconnect")
def disconnect_robot(stop_running: bool = False, wait_s: float = 120, keep_torque: bool = False) -> dict[str, bool]:
    """Release the arm.

    By default a running task makes this fail (409), as in the UI. With
    ``stop_running=true`` a client that is going away (RoboCrew on Ctrl+C) stops
    the running search/replay and waits up to ``wait_s`` for it to end, so the
    serial port is always given back. Before this, a refused disconnect left the
    arm with the backend until someone disconnected it again.
    ``keep_torque=true`` hands the arm over holding its pose instead of limp.
    """
    if stop_running:
        state.request_robot_stop()
        acquired = state.robot_task_lock.acquire(timeout=max(0.0, min(wait_s, 600.0)))
    else:
        acquired = state.robot_task_lock.acquire(blocking=False)
    if not acquired:
        raise HTTPException(409, "Robot is already running a task")
    try:
        close_robots(keep_torque)
        if state.camera.source == "gazebo":
            state.camera.set_index(state.camera.index, state.camera.device)
        with state.reference_lock:
            state.matched_search = None
            state.matched_reference_revision = None
        return {"ok": True}
    finally:
        state.robot_task_lock.release()


@router.post("/api/robot/stop")
def stop_robot_task() -> dict[str, bool]:
    state.request_robot_stop()
    return {"ok": True}


def reference_target(robot: Any, observed: tuple[float, ...]) -> list[float]:
    """The recorded joints as a goal for ``robot``, checked against its limits."""
    from backend.robots.so101.constants import ALL_NAMES, BODY_LIMITS_DEG
    from backend.workflow import reference_joint_targets

    target = reference_joint_targets(observed)
    # On hardware these are the calibrated servo ranges, not the URDF's, widened
    # as far as the follower itself stood in the recording.
    allow = getattr(robot, "allow_recorded_pose", None)
    read_limits = getattr(robot, "joint_limits", None)
    limits = (allow(list(target[:5])) if allow is not None else
              read_limits() if read_limits is not None else BODY_LIMITS_DEG)
    target = list(target)
    for index, (name, value, (lower, upper)) in enumerate(zip(ALL_NAMES[:5], target[:5], limits)):
        if not lower <= value <= upper:
            # Recordings often rest at a servo stop (bottle1: shoulder
            # -89.1° vs. planning limit -86.9°). A few degrees are clamped;
            # the visual search corrects the slightly different view.
            if min(abs(value - lower), abs(value - upper)) > REFERENCE_CLAMP_DEG:
                raise HTTPException(422, f"Reference pose: {name} is outside the joint limits "
                                         f"({value:.1f}° with limits {lower:.1f}°…{upper:.1f}°)")
            target[index] = min(max(value, lower), upper)
            record_motion("reference_clamped", joint=name, recordedDeg=value, targetDeg=target[index])
    if not 0 <= target[5] <= 100:
        raise HTTPException(422, "Reference pose: gripper opening is outside the joint limits")
    return target


def move_to_target(robot: Any, target: list[float]) -> None:
    """Drive one arm to joint angles in small steps; raises 422 if it gets stuck."""
    from backend.robots.so101.constants import ALL_NAMES

    def hold_position() -> None:
        # Hold the last verified goal. Re-sending the measured, sagged pose
        # would release the gravity load and lower the arm further.
        try:
            held = robot.hold_position()
            record_motion("reference_hold", holdJoints=list(held))
        except (RuntimeError, ValueError) as exc:
            record_motion("reference_hold_failed", error=str(exc))

    origin = robot.sync_command_state()
    steps = max(1, math.ceil(max(abs(a - b) for a, b in zip(origin, target)) / JOINT_APPROACH_STEP))
    deadline = time.monotonic() + max(12, min(45, steps * 2.5))
    for index in range(1, steps + 1):
        if state.robot_stop_event.is_set():
            raise HTTPException(409, "Start pose stopped")
        waypoint = tuple(a + (b - a) * index / steps for a, b in zip(origin, target))
        robot.send_action(waypoint)
        # Do not queue the next joint step while the follower is still
        # catching up with this one.
        step_deadline = min(deadline, time.monotonic() + 2.5)
        while time.monotonic() < step_deadline:
            if state.robot_stop_event.is_set():
                raise HTTPException(409, "Start pose stopped")
            measured = robot.current_joints()
            record_motion("reference_waypoint", step=index, steps=steps,
                          targetJoints=waypoint, measuredJoints=measured)
            if max(abs(a - b) for a, b in zip(measured, waypoint)) <= REFERENCE_WAYPOINT_TOLERANCE_DEG:
                break
            time.sleep(0.1)
        else:
            actual = robot.current_joints()
            record_motion("reference_waypoint_blocked", step=index, steps=steps,
                          targetJoints=waypoint, measuredJoints=actual)
            hold_position()
            lag = max(range(6), key=lambda joint: abs(actual[joint] - waypoint[joint]))
            raise HTTPException(422, f"Reference pose: {ALL_NAMES[lag]} stayed at "
                                f"{actual[lag]:.1f} instead of {waypoint[lag]:.1f} "
                                f"(intermediate step {index}/{steps})")
    try:
        # The servos stop a few degrees short of a loaded goal; correct
        # that steady-state error so the camera really sees the demo view.
        robot.settle_joints(target, tolerance_deg=1.0, settle_timeout_s=8.0)
    except RuntimeError as exc:
        record_motion("reference_settle_failed", targetJoints=target, error=str(exc))
    deadline = time.monotonic() + 6
    stable_reads = 0
    while time.monotonic() < deadline:
        if max(abs(a - b) for a, b in zip(robot.current_joints(), target)) <= POSE_REACHED_DEG:
            stable_reads += 1
        else:
            stable_reads = 0
        if stable_reads >= 3:
            return
        time.sleep(0.1)
    actual = robot.current_joints()
    record_motion("reference_pose_blocked", targetJoints=target, measuredJoints=actual)
    hold_position()
    lag = max(range(6), key=lambda joint: abs(actual[joint] - target[joint]))
    raise HTTPException(422, f"SO-101 did not reach the reference pose: {ALL_NAMES[lag]} "
                        f"{actual[lag]:.1f} instead of {target[lag]:.1f}")


@router.post("/api/robot/reference-pose")
def load_reference_pose() -> dict[str, Any]:
    if not state.robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Robot is already running a task")
    try:
        with state.reference_lock:
            ref = state.reference
            revision = state.reference_revision
            state.matched_search = None
            state.matched_reference_revision = None
        if not any([state.robot.connected, *connected_arms()]):
            raise HTTPException(409, "Connect the SO-101 first")
        if ref is None:
            raise HTTPException(409, "Select a reference image first")
        if not has_joint_reference(ref):
            raise HTTPException(409, "This reference image has no joint pose; choose a frame from a LeRobot dataset or an action package")
        check_reference_arm(ref)
        if not state.robot.connected:
            raise HTTPException(409, "Connect the SO-101 first")
        start_s = float(ref["demoStartS"])
        dataset_key = ref["datasetKey"]
        if state.robot.mode != "gazebo" and dataset_key in {SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY}:
            raise HTTPException(409, "This demonstration may only be loaded in Gazebo")
        if state.robot.mode == "gazebo":
            state.robot.configure_gazebo_profile("ros-pai-cube" if dataset_key == PAI_CUBE_DATASET_KEY else "default")
        actions = reference_actions(ref, start_s, min(start_s + 0.1, reference_duration(ref)))
        if not actions:
            raise HTTPException(422, "No joint position found at the reference time")
        moves = [(state.robot, reference_target(state.robot, actions[0].observed_joints))]
        # The second arm goes to where it was in the recording, before the search
        # arm: it must not stand in the way or in the picture.
        rows = reference_actions_by_arm(ref, start_s, reference_duration(ref))
        for arm in moving_arms(rows):
            if arm != ref.get("arm") and arm in connected_arms():
                moves.insert(0, (state.robots[arm], reference_target(state.robots[arm], rows[arm][0].observed_joints)))
        with state.reference_lock:
            state.failed_reference_revision = revision
        state.begin_robot_task()
        for robot, target in moves:
            move_to_target(robot, target)
        cube_reset = state.robot.mode == "gazebo" and dataset_key == PAI_CUBE_DATASET_KEY
        if cube_reset:
            reset_gazebo_cube()
        with state.reference_lock:
            if state.reference_revision == revision:
                state.failed_reference_revision = None
                state.failed_motion_revision = None
        return {"joints": list(moves[-1][1]), "cubeReset": cube_reset}
    except HTTPException:
        raise
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        state.robot_task_lock.release()


@router.post("/api/robot/sim/randomize-cube")
def randomize_sim_cube() -> dict[str, float]:
    if not state.robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Robot is already running a task")
    try:
        if not state.robot.connected or state.robot.mode != "gazebo":
            raise HTTPException(409, "Connect Gazebo first")
        with state.reference_lock:
            if state.reference is None or state.reference.get("datasetKey") != PAI_CUBE_DATASET_KEY:
                raise HTTPException(409, "Select a ROS PAI cube frame first")
        result = randomize_gazebo_cube()
        with state.reference_lock:
            state.matched_search = None
            state.matched_reference_revision = None
        return result
    except HTTPException:
        raise
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        state.robot_task_lock.release()
