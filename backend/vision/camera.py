"""Wrist camera: USB capture or the Gazebo camera image, read in a background thread."""

from __future__ import annotations

import threading
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
from fastapi import HTTPException

from backend.config import CAMERA_DEVICE, CAMERA_HEIGHT, CAMERA_INDEX, CAMERA_LINK_PREFIX, CAMERA_WIDTH, GAZEBO_BRIDGE_URL

# udev links named after the camera's place (camera_center, camera_left, …).
# The /dev/videoN number changes when a USB camera reconnects; the link follows it.
CAMERA_LINK_DIR = Path(CAMERA_LINK_PREFIX).parent
CAMERA_LINK_NAME = Path(CAMERA_LINK_PREFIX).name
# Failed reads in a row (0.1 s apart) before the camera counts as lost and is reopened.
MAX_READ_FAILURES = 10


def camera_links() -> list[dict[str, str]]:
    """Named camera links and the video device each currently points to."""
    links = []
    for link in sorted(CAMERA_LINK_DIR.glob(CAMERA_LINK_NAME + "*")):
        target = link.resolve()
        if target.exists():
            links.append({"name": link.name.removeprefix(CAMERA_LINK_NAME), "path": str(link), "target": str(target)})
    return links


class Camera:
    def __init__(self) -> None:
        self.index = CAMERA_INDEX
        # Named link such as "right" for /dev/camera_right; takes precedence over the index.
        self.device: str | None = CAMERA_DEVICE
        # Paused by the user: the device stays free (e.g. for a LeRobot recording) until
        # the camera is selected again. Without this, a request still running (the
        # 10 s live stream) reopened the camera right after the pause.
        self.paused = False
        self.source = "usb"
        self.gazebo_url = GAZEBO_BRIDGE_URL
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.latest: np.ndarray | None = None
        self.error: str | None = None
        # LeRobot recorded the wrist camera at 640×480. Another mode of the same
        # USB camera (e.g. 1280×720) has another aspect ratio and field of view,
        # which skews apparent size and mask overlap against training frames.
        self.width = CAMERA_WIDTH
        self.height = CAMERA_HEIGHT

    def set_resolution(self, width: int, height: int) -> bool:
        """Request a capture mode; the capture restarts on the next frame."""
        if not (16 <= width <= 4096 and 16 <= height <= 4096):
            raise ValueError("Invalid camera resolution")
        if (width, height) == (self.width, self.height):
            return False
        self.close()
        with self.lock:
            self.width, self.height = width, height
        return True

    def label(self) -> str:
        if self.device:
            return f"camera_{self.device}"
        return f"camera {self.index}"

    def _capture_loop(self, index: int, device: str | None) -> None:
        if device:
            link = CAMERA_LINK_DIR / f"{CAMERA_LINK_NAME}{device}"
            if not link.exists():
                with self.lock:
                    self.error = f"Could not open {link}: the link does not exist (camera unplugged?)"
                self.ready_event.set()
                return
            target = link.resolve()
            capture = cv2.VideoCapture(str(target), cv2.CAP_V4L2)
            name = f"{link} ({target})"
        else:
            capture = cv2.VideoCapture(index)
            name = f"camera {index}"
            if not Path(f"/dev/video{index}").exists():
                name += f" (/dev/video{index} does not exist; USB cameras get new numbers when they reconnect)"
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, 30)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not capture.isOpened():
            capture.release()
            with self.lock:
                self.error = f"Could not open {name}"
            self.ready_event.set()
            return
        failures = 0
        try:
            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if ok and frame is not None:
                    failures = 0
                    with self.lock:
                        self.latest = frame
                        self.error = None
                    self.ready_event.set()
                    continue
                failures += 1
                with self.lock:
                    self.error = f"No image from {name}"
                    if failures >= MAX_READ_FAILURES:
                        # The device is gone (e.g. a USB reconnect). Never keep serving the
                        # last frame: the live view would freeze and a search would measure it.
                        # Ending the thread makes the next frame() reopen the camera, through
                        # the named link if one is set, which follows the new device number.
                        self.latest = None
                        self.error = f"Camera lost: no image from {name} for {MAX_READ_FAILURES * 0.1:.0f} s, reconnecting"
                self.ready_event.set()
                if failures >= MAX_READ_FAILURES:
                    print(f"[camera] {self.error}", flush=True)
                    return
                self.stop_event.wait(0.1)
        finally:
            capture.release()

    def set_index(self, index: int, device: str | None = None) -> None:
        self.close()
        with self.lock:
            self.index = index
            self.device = device
            self.source = "usb"
            self.paused = False

    def set_gazebo(self, bridge_url: str) -> None:
        self.close()
        with self.lock:
            self.gazebo_url = bridge_url.rstrip("/")
            self.source = "gazebo"
            self.paused = False

    def frame(self) -> np.ndarray:
        if self.source == "gazebo":
            try:
                with urlopen(self.gazebo_url + "/frame", timeout=4) as response:
                    data = response.read(5_000_001)
                if len(data) > 5_000_000:
                    raise ValueError("Gazebo camera image is too large")
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("Gazebo returned no valid camera image")
                return frame
            except Exception as exc:
                raise HTTPException(503, f"Gazebo camera: {exc}") from exc
        with self.lock:
            if self.paused:
                raise HTTPException(503, f"{self.label()} is paused: press \"Connect camera\" to use it again")
            if self.thread is None or not self.thread.is_alive():
                self.stop_event.clear()
                self.ready_event.clear()
                self.latest = None
                self.error = None
                self.thread = threading.Thread(target=self._capture_loop, args=(self.index, self.device), daemon=True)
                self.thread.start()
        if not self.ready_event.wait(3):
            raise HTTPException(503, f"{self.label()} has no image yet")
        with self.lock:
            if self.latest is None:
                raise HTTPException(503, self.error or f"No image from {self.label()}")
            return self.latest.copy()

    def pause(self) -> None:
        """Release the device and keep it released until set_index/set_gazebo."""
        with self.lock:
            self.paused = True
        self.close()

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                raise HTTPException(503, "Camera did not stop in time")
        with self.lock:
            self.thread = None
            self.latest = None
            self.ready_event.clear()
