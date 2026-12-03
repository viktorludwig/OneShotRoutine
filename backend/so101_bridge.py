"""Synchronous JSON bridge to the LeRobot SO-101 worker process."""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import threading
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LEROBOT_PYTHON = Path(os.getenv("LEROBOT_PYTHON", ROOT / "tele-test/.venv/bin/python"))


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
    def __init__(self) -> None:
        self.process: subprocess.Popen[str] | None = None
        self.lock = threading.RLock()
        self.connected = False
        self.mode = "hardware"

    def _call(self, method: str, *, timeout_s: float = 60.0, **params):
        with self.lock:
            process = self.process
            if process is None or process.poll() is not None or process.stdin is None or process.stdout is None:
                raise RuntimeError("LeRobot-Prozess läuft nicht")
            try:
                process.stdin.write(json.dumps({"method": method, "params": params}) + "\n")
                process.stdin.flush()
            except OSError as exc:
                raise RuntimeError("LeRobot-Verbindung wurde unterbrochen") from exc
            deadline = time.monotonic() + timeout_s
            for _ in range(100):
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
                    raise RuntimeError(f"LeRobot-Prozess antwortet nicht auf {method} ({timeout_s:g} s)")
                try:
                    line = process.stdout.readline()
                except OSError as exc:
                    raise RuntimeError("LeRobot-Antwort konnte nicht gelesen werden") from exc
                if not line:
                    raise RuntimeError("LeRobot-Prozess hat die Verbindung beendet")
                try:
                    result = json.loads(line)
                except json.JSONDecodeError:
                    print(line.rstrip(), file=sys.stderr)
                    continue
                if isinstance(result, dict) and "ok" in result:
                    break
            else:
                raise RuntimeError("LeRobot-Prozess lieferte keine gültige Antwort")
            if not result["ok"]:
                raise RuntimeError(result["error"])
            return result["result"]

    def connect(self, port: str, robot_id: str = "follower", urdf_path: str | None = None,
                gazebo_url: str | None = None):
        with self.lock:
            if self.connected:
                raise RuntimeError("SO-101 ist bereits verbunden")
            if not LEROBOT_PYTHON.is_file():
                raise FileNotFoundError(f"LeRobot-Python fehlt: {LEROBOT_PYTHON}")
            env = worker_environment()
            self.process = subprocess.Popen(
                [str(LEROBOT_PYTHON), "-m", "backend.so101_worker"],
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

    def close(self) -> None:
        with self.lock:
            process = self.process
            try:
                if process is not None and process.poll() is None:
                    if self.connected:
                        try:
                            self._call("disconnect", timeout_s=5)
                        except (RuntimeError, OSError) as exc:
                            print(f"SO-101-Worker beim Trennen: {exc}", file=sys.stderr)
                    try:
                        if process.stdin is not None:
                            process.stdin.close()
                    except OSError as exc:
                        print(f"SO-101-Worker-Eingabe beim Trennen: {exc}", file=sys.stderr)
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
            raise RuntimeError("SO-101 ist nicht verbunden")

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

    def send_action(self, joints: tuple[float, ...]) -> None:
        self._require()
        self._call("send_action", joints=joints)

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
                              start_observation: tuple[float, ...], check_collisions: bool = True) -> dict:
        self._require()
        return self._call("plan_relative_actions", actions=actions,
                          start_observation=start_observation, check_collisions=check_collisions)
