"""Runtime state shared by the API routes: camera, robot, reference and search results.

Routes read and replace these values as ``state.name`` so that every module sees the
same object (and tests can patch it in one place).
"""

from __future__ import annotations

import threading
from typing import Any

from backend.config import YOLOE_URL
from backend.robots.so101.bridge import SO101Bridge
from backend.search.result import SearchResult
from backend.vision.camera import Camera
from backend.vision.segmentation import Segmentation
from backend.vision.yoloe_remote import RemoteSegmentation


# --- Camera and segmentation -------------------------------------------------
camera = Camera()
# YOLOE_URL (e.g. http://gpu-server:8000/predict) moves the YOLOE inference
# to that server; without it the model runs locally.
segmenter = RemoteSegmentation(YOLOE_URL) if YOLOE_URL else Segmentation()

# --- Reference frame and search result ----------------------------------------
# Every new reference increments the revision; results of an older revision are stale.
reference: dict[str, Any] | None = None
reference_lock = threading.Lock()
reference_revision = 0
matched_search: SearchResult | None = None
matched_reference_revision: int | None = None
failed_reference_revision: int | None = None
failed_motion_revision: int | None = None
# Image Jacobian and object distance learned by the visual servo, per reference revision.
servo_models: dict[int, Any] = {}

# --- Robot -------------------------------------------------------------------
robot = SO101Bridge()
robot_arm: str | None = None  # Which arm ``robot`` is ("left"/"right"), None for a single SO-101
robots: dict[str, SO101Bridge] = {}  # Connected XLeRobot arms, see backend/robots/arms.py
robot_task_lock = threading.Lock()  # Held while a robot task (pose, search, execution) runs.
robot_stop_event = threading.Event()


def _all_robots() -> list[Any]:
    found: list[Any] = []
    for item in (robot, *robots.values()):
        if not any(item is other for other in found):
            found.append(item)
    return found


def request_robot_stop() -> None:
    """Stop: the running task ends after its current step, inside the worker too."""
    robot_stop_event.set()
    for item in _all_robots():
        stop = getattr(item, "request_stop", None)
        if stop is not None:
            stop()


def begin_robot_task() -> None:
    """Allow motion again for a new task after an earlier Stop."""
    robot_stop_event.clear()
    for item in _all_robots():
        clear = getattr(item, "clear_stop", None)
        if clear is not None and getattr(item, "connected", False):
            clear()

# Live progress of the running pose search for the UI.
search_progress_lock = threading.Lock()
search_progress: dict[str, Any] = {"active": False, "sequence": 0, "analysis": None}
