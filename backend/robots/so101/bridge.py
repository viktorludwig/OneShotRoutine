"""Synchronous JSON bridge to the LeRobot SO-101 worker process."""

from __future__ import annotations

import importlib.util
import json
import os
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

from backend.errors import ERROR_TYPES, WorkerError

ROOT = Path(__file__).resolve().parents[3]
SEPARATE_LEROBOT_PYTHON = ROOT / "tele-test/.venv/bin/python"


def default_lerobot_python() -> Path:
    """Prefer the separate LeRobot venv; otherwise use the app's own Python if LeRobot is installed there.

    On macOS with Python 3.14 the app and LeRobot 0.7 need different numpy versions, so LeRobot
    lives in its own venv. On the Raspberry Pi (Python 3.13) both fit into `.app-venv`.
    """
    if SEPARATE_LEROBOT_PYTHON.is_file():
        return SEPARATE_LEROBOT_PYTHON
    if importlib.util.find_spec("lerobot") is not None:
        return Path(sys.executable)
    return SEPARATE_LEROBOT_PYTHON


LEROBOT_PYTHON = Path(os.getenv("LEROBOT_PYTHON") or default_lerobot_python())


def worker_environment() -> dict[str, str]:
    """Keep LeRobot's calibration location when model weights use a project cache."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    if "HF_LEROBOT_CALIBRATION" not in env:
        lerobot_home = env.get("HF_LEROBOT_HOME")
        if lerobot_home:
            calibration = Path(lerobot_home).expanduser() / "calibration"
        else:
            hf_home = env.get("HF_HOME")
            if not hf_home:
                hf_home = str(Path(env.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface")
            calibration = Path(hf_home).expanduser() / "lerobot/calibration"
        env["HF_LEROBOT_CALIBRATION"] = str(calibration)
    env.setdefault("HF_HOME", str(ROOT / ".model-cache/huggingface"))
    return env


class SO101Bridge:
    """Calls into the worker process, one at a time.

    Every request carries an ID and only the reply with that ID is accepted. If a
    reply does not arrive in time, the worker is stopped instead of left running:
    its late answer would otherwise be read as the answer to the next request
    (e.g. a motion result in place of current_joints). The servos keep their last
    goal when the worker exits, so the arm holds its pose.
    """

    def __init__(self) -> None:
        self.process: subprocess.Popen[str] | None = None
        self.lock = threading.RLock()
        # Stop must get through while a long call holds ``lock``.
        self._write_lock = threading.Lock()
        self._next_id = 0
        # Bytes read from the worker that do not yet form a whole line.
        self._read_buffer = b""
        self._buffer_process: subprocess.Popen[str] | None = None
        self.connected = False
        self.mode = "hardware"

    def _write(self, process: subprocess.Popen[str], message: dict) -> None:
        with self._write_lock:
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()

    def _abandon(self, process: subprocess.Popen[str], message: str) -> None:
        """Stop a worker that no longer answers in step, and report it."""
        if process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        if self.process is process:
            self.process = None
            self.connected = False
        raise WorkerError(f"{message}. The robot process was stopped; the arm holds its last goal. Connect again.")

    def _read_line(self, process: subprocess.Popen[str], deadline: float) -> str | None:
        """Next line from the worker, or None at the deadline.

        Reads the pipe directly: a buffered readline may take two lines at once,
        and select() then waits for data that is already in Python's buffer.
        """
        if self._buffer_process is not process:
            self._buffer_process, self._read_buffer = process, b""
        while b"\n" not in self._read_buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
                return None
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                return ""
            self._read_buffer += chunk
        line, self._read_buffer = self._read_buffer.split(b"\n", 1)
        return line.decode("utf-8", errors="replace") + "\n"

    def _call(self, method: str, *, timeout_s: float = 60.0, **params):
        with self.lock:
            process = self.process
            if process is None or process.poll() is not None or process.stdin is None or process.stdout is None:
                raise WorkerError("LeRobot process is not running")
            self._next_id += 1
            request_id = self._next_id
            try:
                self._write(process, {"id": request_id, "method": method, "params": params})
            except OSError:
                self._abandon(process, f"LeRobot connection was interrupted during {method}")
            deadline = time.monotonic() + timeout_s
            ignored = 0
            while True:
                try:
                    line = self._read_line(process, deadline)
                except OSError:
                    self._abandon(process, f"Could not read the LeRobot answer to {method}")
                if line is None:
                    self._abandon(process, f"LeRobot process did not answer {method} within {timeout_s:g} s")
                if not line:
                    self._abandon(process, f"LeRobot process closed the connection during {method}")
                try:
                    result = json.loads(line)
                except json.JSONDecodeError:
                    result = None
                if isinstance(result, dict) and "ok" in result and result.get("id") == request_id:
                    break
                # Library output on stdout, or a reply to another request: never use it as this answer.
                print(f"SO-101 worker output ignored while waiting for {method}: {line.rstrip()[:200]}", file=sys.stderr)
                ignored += 1
                if ignored > 100:
                    self._abandon(process, f"LeRobot process sent no valid answer to {method}")
            if not result["ok"]:
                raise ERROR_TYPES.get(result.get("kind") or "", RuntimeError)(result["error"])
            return result["result"]

    def request_stop(self) -> None:
        """Interrupt the running motion after its current step; works during a call."""
        process = self.process
        if process is None or process.poll() is not None or process.stdin is None:
            return
        try:
            self._write(process, {"method": "stop"})
        except OSError as exc:
            print(f"SO-101 worker did not take the stop request: {exc}", file=sys.stderr)

    def clear_stop(self) -> None:
        """Allow motion again at the start of a new robot task."""
        if self.connected:
            self._call("clear_stop", timeout_s=5)

    def connect(self, port: str, robot_id: str = "follower", urdf_path: str | None = None,
                gazebo_url: str | None = None):
        with self.lock:
            if self.connected:
                raise RuntimeError("SO-101 is already connected")
            if not LEROBOT_PYTHON.is_file():
                raise FileNotFoundError(f"LeRobot Python missing: {LEROBOT_PYTHON}")
            env = worker_environment()
            self.process = subprocess.Popen(
                [str(LEROBOT_PYTHON), "-m", "backend.robots.so101.worker"],
                cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=None, text=True, bufsize=1,
            )
            try:
                if gazebo_url:
                    result = self._call("connect_gazebo", bridge_url=gazebo_url, urdf_path=urdf_path)
                else:
                    result = self._call("connect", port=port, robot_id=robot_id, urdf_path=urdf_path)
            except Exception:
                self.close()
                raise
            self.connected = True
            self.mode = "gazebo" if gazebo_url else "hardware"
            return result

    def close(self, keep_torque: bool = False) -> None:
        with self.lock:
            process = self.process
            try:
                if process is not None and process.poll() is None:
                    if self.connected:
                        try:
                            self._call("disconnect", timeout_s=5, keep_torque=keep_torque)
                        except (RuntimeError, OSError) as exc:
                            print(f"SO-101 worker on disconnect: {exc}", file=sys.stderr)
                    try:
                        if process.stdin is not None:
                            process.stdin.close()
                    except OSError as exc:
                        print(f"SO-101 worker input on disconnect: {exc}", file=sys.stderr)
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=3)
            finally:
                self.process = None
                self.connected = False
                self.mode = "hardware"

    def _require(self) -> None:
        if not self.connected or self.process is None or self.process.poll() is not None:
            self.connected = False
            raise RuntimeError("SO-101 is not connected")

    def end_effector_position_m(self) -> tuple[float, float, float]:
        self._require()
        return tuple(self._call("end_effector_position_m"))

    def move_to_position_m(self, position: tuple[float, float, float],
                           orientation_tolerance_deg: float = 5.0) -> None:
        self._require()
        self._call("move_to_position_m", position_m=position, timeout_s=60,
                   orientation_tolerance_deg=orientation_tolerance_deg)

    def move_to_view(self, position: tuple[float, float, float], view_axis: tuple[float, float, float],
                     tolerance_deg: float = 4.0) -> dict:
        self._require()
        return self._call("move_to_view", timeout_s=60, position_m=list(position),
                          view_axis=list(view_axis), tolerance_deg=tolerance_deg)

    def move_to_joints(self, joints: tuple[float, ...]) -> tuple[float, ...]:
        self._require()
        return tuple(self._call("move_to_joints", timeout_s=60, joints=list(joints)))

    def camera_axis(self) -> tuple[float, float, float]:
        self._require()
        return tuple(self._call("camera_axis"))

    def pan_axis(self) -> tuple[float, float]:
        self._require()
        return tuple(self._call("pan_axis"))

    def joint_limits(self) -> list[tuple[float, float]]:
        self._require()
        return [tuple(pair) for pair in self._call("joint_limits")]

    def allow_recorded_pose(self, joints: list[float]) -> list[tuple[float, float]]:
        self._require()
        return [tuple(pair) for pair in self._call("allow_recorded_pose", joints=[float(v) for v in joints])]

    def move_to_roll_deg(self, roll_deg: float) -> None:
        self._require()
        self._call("move_to_roll_deg", roll_deg=roll_deg)

    def current_joints(self) -> tuple[float, ...]:
        self._require()
        return tuple(self._call("current_joints"))

    def motion_state(self) -> dict:
        self._require()
        return self._call("motion_state")

    def sync_command_state(self) -> tuple[float, ...]:
        self._require()
        return tuple(self._call("sync_command_state"))

    def lock_search_orientation(self) -> None:
        self._require()
        self._call("lock_search_orientation")

    def clear_search_orientation(self) -> None:
        self._require()
        self._call("clear_search_orientation")

    def configure_gazebo_profile(self, profile: str) -> None:
        self._require()
        self._call("configure_gazebo_profile", profile=profile)

    def send_action(self, joints: tuple[float, ...], compensate: bool = True) -> None:
        self._require()
        if compensate:
            self._call("send_action", joints=joints)
        else:
            self._call("send_action", joints=joints, compensate=False)

    def commanded_joints(self) -> tuple[float, ...]:
        self._require()
        return tuple(self._call("commanded_joints"))

    def settle_joints(self, joints: tuple[float, ...], tolerance_deg: float = 0.5,
                      settle_timeout_s: float = 4.0) -> tuple[float, ...]:
        self._require()
        # ``timeout_s`` is the bridge's own reply timeout; the worker's settle
        # limit travels as ``settle_timeout_s``.
        return tuple(self._call("settle_joints", timeout_s=settle_timeout_s + 30, target=list(joints),
                                tolerance_deg=tolerance_deg, settle_timeout_s=settle_timeout_s))

    def hold_position(self) -> tuple[float, ...]:
        self._require()
        return tuple(self._call("hold_position"))

    def plan_relative_actions(self, actions: list[tuple[float, ...]],
                              observations: list[tuple[float, ...]], check_collisions: bool = True,
                              absolute_place: bool | None = None,
                              place_blend: list[float] | None = None) -> dict:
        self._require()
        return self._call("plan_relative_actions", actions=actions,
                          observations=observations, check_collisions=check_collisions,
                          absolute_place=absolute_place, place_blend=place_blend)
