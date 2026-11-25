"""Synchronous JSON bridge to the LeRobot SO-101 worker process."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LEROBOT_PYTHON = Path(os.getenv("LEROBOT_PYTHON", ROOT / "tele-test/.venv/bin/python"))


class SO101Bridge:
    def __init__(self) -> None:
        self.process: subprocess.Popen[str] | None = None
        self.lock = threading.RLock()
        self.connected = False
        self.mode = "hardware"

    def _call(self, method: str, **params):
        with self.lock:
            process = self.process
            if process is None or process.poll() is not None or process.stdin is None or process.stdout is None:
                raise RuntimeError("LeRobot-Prozess läuft nicht")
            process.stdin.write(json.dumps({"method": method, "params": params}) + "\n")
            process.stdin.flush()
            for _ in range(100):
                line = process.stdout.readline()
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
            env = os.environ.copy()
            env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            env.setdefault("HF_HOME", str(ROOT / ".model-cache/huggingface"))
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
            if self.process is not None:
                if self.process.poll() is None:
                    try:
                        if self.connected:
                            self._call("disconnect")
                    finally:
                        self.process.stdin.close()
                        try:
                            self.process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            self.process.terminate()
                            self.process.wait(timeout=3)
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

    def move_to_position_m(self, position: tuple[float, float, float]) -> None:
        self._require()
        self._call("move_to_position_m", position_m=position)

    def move_to_roll_deg(self, roll_deg: float) -> None:
        self._require()
        self._call("move_to_roll_deg", roll_deg=roll_deg)

    def current_joints(self) -> tuple[float, ...]:
        self._require()
        return tuple(self._call("current_joints"))

    def sync_command_state(self) -> tuple[float, ...]:
        self._require()
        return tuple(self._call("sync_command_state"))

    def configure_gazebo_profile(self, profile: str) -> None:
        self._require()
        self._call("configure_gazebo_profile", profile=profile)

    def send_action(self, joints: tuple[float, ...]) -> None:
        self._require()
        self._call("send_action", joints=joints)

    def plan_relative_actions(self, actions: list[tuple[float, ...]],
                              start_observation: tuple[float, ...]) -> dict:
        self._require()
        return self._call("plan_relative_actions", actions=actions,
                          start_observation=start_observation)
