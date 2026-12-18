"""Paths, environment settings and dataset keys shared by the backend.

Every port, URL and device path comes from the environment. Values in ``.env`` at
the repository root are loaded first; variables already set in the shell win.
``.env.example`` lists all of them with their defaults.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


def load_env_file(path: Path = ROOT / ".env") -> None:
    """Read KEY=VALUE lines into os.environ without overriding set variables; empty values are skipped.

    Kept free of dependencies so that the robot worker, the Gazebo gateway and the
    scripts can use it from their own Python environments.
    """
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if value:  # empty means "use the default", also for LeRobot in the worker
            os.environ.setdefault(key, value)


load_env_file()


def env_path(name: str, default: Path | str | None = None) -> Path | None:
    """A path setting; relative paths count from the repository root."""
    value = os.getenv(name) or default
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path

# Model weights (YOLOE, SAM 2, LPIPS) and downloaded videos.
CACHE_DIR = ROOT / ".model-cache"
VIDEO_CACHE_DIR = CACHE_DIR / "url-videos"
CACHE_DIR.mkdir(exist_ok=True)
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "ultralytics"))

# Last used follower port and other settings that survive a restart.
APP_SETTINGS_PATH = ROOT / ".runtime/connection.json"

# Demonstration datasets. Further LeRobot recordings next to DATASET_DIR are found automatically.
# Optional default dataset; without it the app lists LeRobot's recording folder.
DATASET_DIR = env_path("LEROBOT_DATASET_DIR")
DATASET_KEY = os.getenv("LEROBOT_DATASET_KEY") or (DATASET_DIR.parent.name if DATASET_DIR else "default")
# Further folders with LeRobot datasets, separated by os.pathsep.
DATASET_ROOTS = [env_path("", item) for item in os.getenv("LEROBOT_DATASET_ROOTS", "").split(os.pathsep) if item]
SIM_DATASET_KEY = "gazebo-demo"
SIM_DATASET_DIR = ROOT / "examples/gazebo_action_demo"
PAI_CUBE_DATASET_KEY = "ros-pai-cube"
PAI_CUBE_DATASET_DIR = ROOT / "examples/ros_pai_cube"
# LeRobot's own recording folder (lerobot-record, scripts/record_switch.py); its datasets are listed too.
LEROBOT_HOME = env_path("HF_LEROBOT_HOME", Path.home() / ".cache/huggingface/lerobot")
ACTION_PACKAGES_DIR = env_path("ACTION_PACKAGES_DIR", "exports")

# Local YOLOE weights: n is fastest (0.5 s per frame on a Raspberry Pi 5), s finds
# difficult objects more reliably (1.3 s). Ignored when YOLOE_URL is set.
YOLOE_MODEL = os.getenv("YOLOE_MODEL", "yoloe-26s-seg").strip().removesuffix(".pt")

# SAM 2 fills in the mask when YOLOE misses a frame. On a CPU (Raspberry Pi) one
# frame takes about 16 s, which stalls the live view and the search, so "auto"
# uses it only with a GPU (Apple MPS or CUDA). "on" / "off" force it.
SAM2_FALLBACK = os.getenv("SAM2_FALLBACK", "auto").strip().lower()

# YOLOE on another machine (POST /predict); empty runs YOLOE locally.
YOLOE_URL = os.getenv("YOLOE_URL", "").strip()

# Browser origins allowed to call the API directly (the Vite dev server proxies /api).
FRONTEND_ORIGINS = [item.strip() for item in os.getenv(
    "FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if item.strip()]

# Gazebo gateway (backend/robots/so101/gazebo_gateway.py).
GAZEBO_BRIDGE_URL = os.getenv("GAZEBO_BRIDGE_URL", "http://127.0.0.1:8765").rstrip("/")
GAZEBO_BRIDGE_PORT = urlsplit(GAZEBO_BRIDGE_URL).port or 8765

# Single SO-101 follower: serial port (otherwise the last port that worked).
FOLLOWER_PORT = os.getenv("SO101_FOLLOWER_PORT", "").strip()

# XLeRobot: device links and LeRobot calibration ids of the two followers and the leader.
ARM_PORTS = {
    "left": (os.getenv("XLEROBOT_LEFT_PORT", "/dev/arm_left"), os.getenv("XLEROBOT_LEFT_ID", "follower_left")),
    "right": (os.getenv("XLEROBOT_RIGHT_PORT", "/dev/arm_right"), os.getenv("XLEROBOT_RIGHT_ID", "follower")),
}
LEADER_PORT = os.getenv("XLEROBOT_LEADER_PORT", "/dev/arm_leader")
LEADER_ID = os.getenv("XLEROBOT_LEADER_ID", "leader")

# Wrist cameras: named udev links <prefix><name>, e.g. /dev/camera_right.
CAMERA_LINK_PREFIX = os.getenv("CAMERA_LINK_PREFIX", "/dev/camera_")
CAMERA_INDEX = int(os.getenv("SO101_CAMERA_INDEX", "0"))
CAMERA_DEVICE = os.getenv("SO101_CAMERA_DEVICE", "").strip() or None
CAMERA_WIDTH = int(os.getenv("SO101_CAMERA_WIDTH", "640"))
CAMERA_HEIGHT = int(os.getenv("SO101_CAMERA_HEIGHT", "480"))
