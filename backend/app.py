"""Small local camera and reference-frame API for visual-servoing experiments."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import os
import threading
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend import action_package
from backend.sam2_tracking import Sam2Tracker
from backend.yoloe_remote import YOLOE_MIN_CONFIDENCE, RemoteSegmentation, YoloeServerError, select_detection
from backend.so101_bridge import SO101Bridge
from backend.pose_search import SearchResult, load_demo_actions
from backend.motion_diagnostics import LOG_PATH as MOTION_LOG_PATH, record_motion
from backend.url_videos import VIDEO_TYPES, VideoImportError, cached_video_path, import_video_url
from backend.visual_matching import compare_images


CACHE_DIR = Path(__file__).resolve().parents[1] / ".model-cache"
VIDEO_CACHE_DIR = CACHE_DIR / "url-videos"
DATASET_DIR = Path(os.getenv("LEROBOT_DATASET_DIR", Path(__file__).resolve().parents[1] / "tele-test/test1_20261112_020002"))
DATASET_KEY = os.getenv("LEROBOT_DATASET_KEY", "tele-test")
# Reference joints at most this far beyond a joint limit are moved onto the limit.
REFERENCE_CLAMP_DEG = 4.0
SIM_DATASET_KEY = "gazebo-demo"
SIM_DATASET_DIR = Path(__file__).resolve().parents[1] / "examples/gazebo_action_demo"
PAI_CUBE_DATASET_KEY = "ros-pai-cube"
PAI_CUBE_DATASET_DIR = Path(__file__).resolve().parents[1] / "examples/ros_pai_cube"
CACHE_DIR.mkdir(exist_ok=True)
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE_DIR / "ultralytics"))


class Camera:
    def __init__(self) -> None:
        self.index = int(os.getenv("SO101_CAMERA_INDEX", "0"))
        self.source = "usb"
        self.gazebo_url = "http://127.0.0.1:8765"
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.ready_event = threading.Event()
        self.latest: np.ndarray | None = None
        self.error: str | None = None
        # LeRobot recorded the wrist camera at 640×480. Another mode of the same
        # USB camera (e.g. 1280×720) has another aspect ratio and field of view,
        # which skews apparent size and mask overlap against training frames.
        self.width = int(os.getenv("SO101_CAMERA_WIDTH", "640"))
        self.height = int(os.getenv("SO101_CAMERA_HEIGHT", "480"))

    def set_resolution(self, width: int, height: int) -> bool:
        """Request a capture mode; the capture restarts on the next frame."""
        if not (16 <= width <= 4096 and 16 <= height <= 4096):
            raise ValueError("Ungültige Kameraauflösung")
        if (width, height) == (self.width, self.height):
            return False
        self.close()
        with self.lock:
            self.width, self.height = width, height
        return True

    def _capture_loop(self, index: int) -> None:
        capture = cv2.VideoCapture(index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, 30)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not capture.isOpened():
            with self.lock:
                self.error = f"Kamera {index} konnte nicht geöffnet werden"
            self.ready_event.set()
            return
        try:
            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if ok and frame is not None:
                    with self.lock:
                        self.latest = frame
                        self.error = None
                    self.ready_event.set()
                else:
                    with self.lock:
                        self.error = f"Kein Bild von Kamera {index}"
                    self.ready_event.set()
                    self.stop_event.wait(0.1)
        finally:
            capture.release()

    def set_index(self, index: int) -> None:
        self.close()
        with self.lock:
            self.index = index
            self.source = "usb"

    def set_gazebo(self, bridge_url: str) -> None:
        self.close()
        with self.lock:
            self.gazebo_url = bridge_url.rstrip("/")
            self.source = "gazebo"

    def frame(self) -> np.ndarray:
        if self.source == "gazebo":
            try:
                with urlopen(self.gazebo_url + "/frame", timeout=4) as response:
                    data = response.read(5_000_001)
                if len(data) > 5_000_000:
                    raise ValueError("Gazebo-Kamerabild ist zu groß")
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("Gazebo lieferte kein gültiges Kamerabild")
                return frame
            except Exception as exc:
                raise HTTPException(503, f"Gazebo-Kamera: {exc}") from exc
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.stop_event.clear()
                self.ready_event.clear()
                self.latest = None
                self.error = None
                self.thread = threading.Thread(target=self._capture_loop, args=(self.index,), daemon=True)
                self.thread.start()
        if not self.ready_event.wait(3):
            raise HTTPException(503, f"Kamera {self.index} liefert noch kein Bild")
        with self.lock:
            if self.latest is None:
                raise HTTPException(503, self.error or f"Kein Bild von Kamera {self.index}")
            return self.latest.copy()

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                raise HTTPException(503, "Kamera konnte nicht rechtzeitig gestoppt werden")
        with self.lock:
            self.thread = None
            self.latest = None
            self.ready_event.clear()


class Segmentation:
    """YOLOE on this machine; used when ``YOLOE_URL`` is not set."""

    label = "YOLOE lokal (yoloe-26n-seg)"

    def __init__(self) -> None:
        self.model: Any = None
        self.prompt: str | None = None
        self.lock = threading.Lock()

    def mask(self, bgr: np.ndarray, prompt: str) -> tuple[np.ndarray | None, float | None]:
        from ultralytics import YOLOE
        from ultralytics.utils import SETTINGS
        from ultralytics.utils.downloads import attempt_download_asset

        with self.lock:
            # Keep both model assets and Ultralytics settings within the project.
            if SETTINGS["weights_dir"] != str(CACHE_DIR):
                SETTINGS["weights_dir"] = str(CACHE_DIR)
            if self.model is None:
                weights = attempt_download_asset(CACHE_DIR / "yoloe-26n-seg.pt")
                self.model = YOLOE(weights)
            if self.prompt != prompt:
                attempt_download_asset(CACHE_DIR / "mobileclip2_b.ts")
                self.model.set_classes([prompt])
                self.prompt = prompt
            result = self.model.predict(
                bgr, imgsz=640, conf=YOLOE_MIN_CONFIDENCE, retina_masks=True, verbose=False
            )[0]
        if result.masks is None or not len(result.boxes):
            return None, None
        # Several detections: the largest plausible one is the object (a
        # second, smaller blob is usually a reflection or a similar item).
        selected = select_detection(result.boxes.conf.cpu().numpy(),
                                    result.masks.data.flatten(1).sum(1).cpu().numpy())
        mask = result.masks.data[selected].cpu().numpy()
        if mask.shape != bgr.shape[:2]:
            mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]))
        return (mask > 0.5).astype(np.uint8) * 255, round(float(result.boxes.conf[selected]), 3)


camera = Camera()
# YOLOE_URL (e.g. http://192.168.178.30:8000/predict) moves the YOLOE inference
# to that server; without it the model runs locally.
segmenter = RemoteSegmentation(os.environ["YOLOE_URL"]) if os.getenv("YOLOE_URL") else Segmentation()
sam2_tracker = Sam2Tracker(CACHE_DIR / "sam2.1_hiera_tiny.pt")
tracking_lock = threading.Lock()
tracking_prompt: str | None = None
tracking_result: dict[str, Any] | None = None
tracking_time = 0.0
video_tracker = Sam2Tracker(CACHE_DIR / "sam2.1_hiera_tiny.pt")
video_tracking_lock = threading.Lock()
video_tracking_prompt: str | None = None
reference: dict[str, Any] | None = None
reference_lock = threading.Lock()
reference_revision = 0
matched_search: SearchResult | None = None
matched_reference_revision: int | None = None
failed_reference_revision: int | None = None
failed_motion_revision: int | None = None
# Image Jacobian and object distance learned by the visual servo, per reference revision.
servo_models: dict[int, Any] = {}
lpips_model: Any = None
lpips_device = "cpu"
lpips_lock = threading.Lock()
robot = SO101Bridge()
robot_task_lock = threading.Lock()
robot_stop_event = threading.Event()
APP_SETTINGS_PATH = Path(__file__).resolve().parents[1] / ".runtime/connection.json"
search_progress_lock = threading.Lock()
search_progress: dict[str, Any] = {"active": False, "sequence": 0, "analysis": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    camera.close()
    robot.close()


app = FastAPI(title="OneShot visual comparison", lifespan=lifespan)


@app.exception_handler(Exception)
async def unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
    logging.getLogger(__name__).exception("Unbehandelter API-Fehler", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class CameraSource(BaseModel):
    index: int = Field(ge=0, le=20)


class RobotConnection(BaseModel):
    port: str = Field(default="", max_length=200)
    robot_id: str = Field(default="follower", min_length=1, max_length=100)
    urdf_path: str | None = None
    mode: str = Field(default="hardware", pattern="^(hardware|gazebo)$")
    gazebo_url: str = "http://127.0.0.1:8765"


class SearchRequest(BaseModel):
    threshold: float = Field(gt=0, le=10)
    # The real SO-101 reached at most IoU 0.85 at the right pose (mask noise ±0.05).
    min_iou: float = Field(default=0.8, ge=0, le=1)
    max_scale_error: float = Field(default=0.1, ge=0, le=1)
    # Generous search limits: only joint limits, path checks and the stop
    # button bound the arm; these keep a lost search from running forever.
    radius_cm: float = Field(default=15.0, ge=0.5, le=30.0)
    max_roll_deg: float = Field(default=45.0, ge=0, le=90.0)
    orbit_deg: float = Field(default=30.0, ge=0, le=60.0)
    max_measurements: int = Field(default=60, ge=5, le=300)
    max_time_s: float = Field(default=360.0, ge=30, le=1800)


class ExecuteRequest(BaseModel):
    end_s: float = Field(gt=0, le=3600)
    # UI switch "Kollisionsprüfung"; off only logs URDF self-collisions.
    check_collisions: bool = True


def reset_gazebo_cube() -> None:
    request = Request(camera.gazebo_url + "/reset-cube", data=b"{}", method="POST")
    try:
        with urlopen(request, timeout=30) as response:
            if not json.load(response).get("ok"):
                raise RuntimeError("Gazebo hat den Würfel nicht zurückgesetzt")
    except HTTPError as exc:
        try:
            detail = json.load(exc).get("error", str(exc))
        except (ValueError, OSError):
            detail = str(exc)
        raise RuntimeError(f"Würfel-Reset in Gazebo fehlgeschlagen: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Würfel-Reset in Gazebo fehlgeschlagen: {exc}") from exc


def randomize_gazebo_cube() -> dict[str, float]:
    request = Request(camera.gazebo_url + "/randomize-cube", data=b"{}", method="POST")
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as exc:
        try:
            detail = json.load(exc).get("error", str(exc))
        except (ValueError, OSError):
            detail = str(exc)
        raise RuntimeError(f"Würfelversatz in Gazebo fehlgeschlagen: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Würfelversatz in Gazebo fehlgeschlagen: {exc}") from exc


class VideoUrlRequest(BaseModel):
    url: str = Field(min_length=8, max_length=4096)


def encode_jpeg(bgr: np.ndarray) -> str:
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(500, "Bild konnte nicht kodiert werden")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def encode_mask_overlay(mask: np.ndarray) -> str:
    overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
    overlay[mask > 0] = (80, 210, 100, 105)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (50, 235, 130, 230), 2)
    ok, data = cv2.imencode(".png", overlay)
    if not ok:
        raise HTTPException(500, "Maske konnte nicht kodiert werden")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected blob of a mask.

    With two blobs the centroid lay between them and the IoU stayed near
    zero, so the search could not converge (30.11.).
    """
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 2:
        return mask
    selected = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == selected, 255, 0).astype(np.uint8)


def gazebo_spray_mask(frame: np.ndarray) -> np.ndarray | None:
    """Segment the red spray placeholder in the bundled Gazebo example world."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 90, 50), (12, 255, 255)) | cv2.inRange(hsv, (170, 90, 50), (179, 255, 255))
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(red)
    if count <= 1:
        return None
    selected = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[selected, cv2.CC_STAT_AREA] < 100:
        return None
    return np.where(labels == selected, 255, 0).astype(np.uint8)


def prepare_live_frame(frame: np.ndarray) -> np.ndarray:
    """Apply the same wrist resize used when the ROS PAI episode was recorded."""
    with reference_lock:
        use_pai_resize = reference is not None and reference.get("datasetKey") == PAI_CUBE_DATASET_KEY
    if use_pai_resize and camera.source == "gazebo":
        return cv2.resize(frame, (480, 480), interpolation=cv2.INTER_AREA)
    return frame


def analyze_camera_frame(frame: np.ndarray, enabled: bool, prompt: str) -> dict[str, Any]:
    frame = prepare_live_frame(frame)
    if enabled and camera.source == "gazebo":
        return analyze(frame, True, prompt, gazebo_spray_mask(frame), None, "Gazebo · Rotmaske")
    return analyze(frame, enabled, prompt)


def analyze(
    frame: np.ndarray,
    enabled: bool,
    prompt: str = "spray bottle",
    mask_override: np.ndarray | None = None,
    confidence_override: float | None = None,
    source: str = "YOLOE",
) -> dict[str, Any]:
    height, width = frame.shape[:2]
    result: dict[str, Any] = {
        "image": encode_jpeg(frame),
        "width": width,
        "height": height,
        "object": None,
        "normalized": None,
        "maskOverlay": None,
        "prompt": prompt,
        "source": source if enabled else None,
    }
    if not enabled:
        return result

    if source == "YOLOE":
        mask, confidence = segmenter.mask(frame, prompt)
    else:
        mask, confidence = mask_override, confidence_override
    if mask is None:
        return result
    mask = largest_component(mask)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return result
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    area = int(len(xs))
    overlay = frame.copy()
    green = np.zeros_like(frame)
    green[:, :] = (80, 210, 100)
    overlay[mask > 0] = cv2.addWeighted(frame, 0.68, green, 0.32, 0)[mask > 0]
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (50, 235, 130), 2)
    result["image"] = encode_jpeg(overlay)
    result["maskOverlay"] = encode_mask_overlay(mask)
    # A short contact at the image edge can be harmless; record how much of
    # each visible object side meets it instead of treating every pixel alike.
    edge_contact = max(
        np.count_nonzero(np.any(mask[y0:y1, :3] > 0, axis=1)) / max(1, y1 - y0) if x0 <= 2 else 0,
        np.count_nonzero(np.any(mask[y0:y1, width - 3:] > 0, axis=1)) / max(1, y1 - y0) if x1 >= width - 2 else 0,
        np.count_nonzero(np.any(mask[:3, x0:x1] > 0, axis=0)) / max(1, x1 - x0) if y0 <= 2 else 0,
        np.count_nonzero(np.any(mask[height - 3:, x0:x1] > 0, axis=0)) / max(1, x1 - x0) if y1 >= height - 2 else 0,
    )
    result["object"] = {
        "x": x0,
        "y": y0,
        "width": x1 - x0,
        "height": y1 - y0,
        "areaPx": area,
        "areaPercent": round(100 * area / (width * height), 2),
        "centerX": round(float(xs.mean()), 1),
        "centerY": round(float(ys.mean()), 1),
        "confidence": confidence,
        # A clipped mask cannot provide a trustworthy size or perspective.
        "touchesBorder": x0 <= 2 or y0 <= 2 or x1 >= width - 2 or y1 >= height - 2,
        "borderContactFraction": round(float(edge_contact), 3),
    }
    result["_mask_array"] = mask.copy()

    # Isotropic scaling removes size while retaining contour, texture and viewpoint.
    crop = frame[y0:y1, x0:x1].copy()
    crop_mask = mask[y0:y1, x0:x1]
    side = 192
    scale = 160 / max(x1 - x0, y1 - y0)
    new_size = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
    crop = cv2.resize(crop, new_size, interpolation=cv2.INTER_AREA)
    crop_mask = cv2.resize(crop_mask, new_size, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((side, side, 3), 255, np.uint8)
    left = (side - new_size[0]) // 2
    top = (side - new_size[1]) // 2
    region = canvas[top : top + new_size[1], left : left + new_size[0]]
    region[crop_mask > 0] = crop[crop_mask > 0]
    result["normalized"] = encode_jpeg(canvas)
    result["_normalized_array"] = canvas
    return result


def lpips_distance(a: np.ndarray, b: np.ndarray) -> float:
    global lpips_model, lpips_device
    import lpips
    import torch

    with lpips_lock:
        if lpips_model is None:
            lpips_device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
            lpips_model = lpips.LPIPS(net="squeeze").eval().to(lpips_device)
        tensors = []
        for bgr in (a, b):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()
            tensors.append(((tensor.unsqueeze(0) / 127.5) - 1).to(lpips_device))
        with torch.inference_mode():
            return round(float(lpips_model(tensors[0], tensors[1]).item()), 4)


def public(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if not key.startswith("_")}


@app.get("/api/action-packages")
def list_action_packages() -> dict[str, Any]:
    return {"directory": str(action_package.PACKAGES_DIR), "packages": action_package.list_packages()}


@app.post("/api/action-packages/{name}/load")
def load_action_package(name: str) -> dict[str, Any]:
    """Use an exported action package as reference: object, joints and actions."""
    global reference, reference_revision, matched_search, matched_reference_revision, failed_reference_revision, failed_motion_revision
    if robot_task_lock.locked():
        raise HTTPException(409, "Referenz während einer Roboteraufgabe nicht wechseln")
    try:
        result = action_package.load_reference(action_package.package_dir(name))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(422, f"Aktionspaket „{name}“ ist unvollständig: {exc}") from exc
    mask = result["_mask_array"]
    frame = result.pop("_frame_array")
    if frame is None:
        # Packages without frame.jpg: show the mask on a dark background.
        frame = np.full((result["height"], result["width"], 3), 24, np.uint8)
    overlay = frame.copy()
    green = np.zeros_like(frame)
    green[:, :] = (80, 210, 100)
    overlay[mask > 0] = cv2.addWeighted(frame, 0.68, green, 0.32, 0)[mask > 0]
    result.update(image=encode_jpeg(overlay), maskOverlay=encode_mask_overlay(mask),
                  normalized=encode_jpeg(result["_normalized_array"]))
    with reference_lock:
        if robot_task_lock.locked():
            raise HTTPException(409, "Referenz während einer Roboteraufgabe nicht wechseln")
        reference = result
        reference_revision += 1
        matched_search = None
        matched_reference_revision = None
        failed_reference_revision = None
        failed_motion_revision = None
    if camera.source == "usb" and camera.set_resolution(int(result["width"]), int(result["height"])):
        reset_tracking()
    return public(result)


@app.get("/api/reference")
def current_reference() -> dict[str, Any]:
    with reference_lock:
        if reference is None:
            raise HTTPException(404, "Kein Referenzbild gewählt")
        return public(reference)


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


@app.exception_handler(YoloeServerError)
async def yoloe_server_error(_request: Any, exc: YoloeServerError) -> JSONResponse:
    # Server down or failing: a clear 503 instead of an internal 500.
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/api/status")
def status() -> dict[str, Any]:
    with reference_lock:
        match_ready = matched_search is not None and matched_reference_revision == reference_revision
        reference_pose_failed = failed_reference_revision == reference_revision
        motion_recovery_required = failed_motion_revision == reference_revision
    return {"cameraIndex": camera.index, "cameraSource": camera.source,
            "robotMode": getattr(robot, "mode", "hardware"), "referenceLoaded": reference is not None,
            "robotConnected": robot.connected, "robotTaskBusy": robot_task_lock.locked(),
            "matchReady": match_ready and robot.connected,
            "referencePoseFailed": reference_pose_failed,
            "motionRecoveryRequired": motion_recovery_required,
            "datasetKey": DATASET_KEY, "segmentation": segmenter.label, "defaultFollowerPort": os.getenv("SO101_FOLLOWER_PORT") or last_follower_port()}


@app.get("/api/robot/diagnostics")
def motion_diagnostics() -> FileResponse:
    if not MOTION_LOG_PATH.is_file():
        raise HTTPException(404, "Noch kein Bewegungsprotokoll vorhanden")
    return FileResponse(MOTION_LOG_PATH, media_type="application/x-ndjson",
                        filename="motion-diagnostics.jsonl")


@app.post("/api/video-url")
def load_video_url(request: VideoUrlRequest) -> dict[str, Any]:
    try:
        video_id, path, name = import_video_url(request.url, VIDEO_CACHE_DIR)
    except VideoImportError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"videoUrl": f"/api/video-url/{video_id}", "name": name,
            "demoMatches": matching_demo_videos(path)}


@app.post("/api/demo/identify-video")
async def identify_demo_video(file: UploadFile = File(...)) -> dict[str, Any]:
    """Match a browser-selected video to local LeRobot files by exact content."""
    digest = hashlib.sha256()
    size = 0
    while chunk := await file.read(1024 * 1024):
        size += len(chunk)
        if size > 512 * 1024 * 1024:
            raise HTTPException(413, "Video ist zu groß")
        digest.update(chunk)
    return {"demoMatches": matching_demo_videos_by_hash(size, digest.digest())}


@app.get("/api/video-url/{video_id}")
def serve_video_url(video_id: str) -> FileResponse:
    try:
        path = cached_video_path(video_id, VIDEO_CACHE_DIR)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return FileResponse(path, media_type=VIDEO_TYPES[path.suffix])


def _complete_dataset(path: Path) -> bool:
    """A LeRobot dataset with at least one episode, actions and videos."""
    try:
        info = json.loads((path / "meta/info.json").read_text())
        return int(info.get("total_episodes", 0)) > 0 and (path / "data").is_dir() and (path / "videos").is_dir()
    except (OSError, ValueError):
        return False


def demo_datasets() -> dict[str, Path]:
    """All usable LeRobot datasets: the fixed ones plus every dataset folder
    next to the default one (e.g. new recordings in tele-test/) and in
    ``LEROBOT_DATASET_ROOTS`` (paths separated by ``os.pathsep``)."""
    datasets: dict[str, Path] = {}
    for key, path in ((DATASET_KEY, DATASET_DIR), (SIM_DATASET_KEY, SIM_DATASET_DIR),
                      (PAI_CUBE_DATASET_KEY, PAI_CUBE_DATASET_DIR)):
        if path.is_dir():
            datasets[key] = path
    known = {path.resolve() for path in datasets.values()}
    roots = [DATASET_DIR.parent] + [Path(item) for item in os.getenv("LEROBOT_DATASET_ROOTS", "").split(os.pathsep) if item]
    for root in roots:
        candidates = [root] + (sorted(child for child in root.iterdir() if child.is_dir()) if root.is_dir() else [])
        for path in candidates:
            if path.resolve() in known or not _complete_dataset(path):
                continue
            key = path.name if path.name not in datasets else f"{root.name}/{path.name}"
            datasets[key] = path
            known.add(path.resolve())
    return datasets


def is_demo_dataset(dataset_key: str | None) -> bool:
    return dataset_key is not None and dataset_key in demo_datasets()


def demo_dataset_dir(dataset_key: str) -> Path:
    path = demo_datasets().get(dataset_key)
    if path is None:
        raise HTTPException(422, "Unbekannter Demonstrationsdatensatz")
    return path


def is_package_reference(ref: dict[str, Any] | None) -> bool:
    return ref is not None and ref.get("_package_dir") is not None


def has_joint_reference(ref: dict[str, Any] | None) -> bool:
    """The reference frame comes with joint data (LeRobot dataset or action package)."""
    return (ref is not None and ref.get("demoStartS") is not None
            and (is_demo_dataset(ref.get("datasetKey")) or is_package_reference(ref)))


def reference_duration(ref: dict[str, Any]) -> float:
    if is_package_reference(ref):
        return float(ref["packageEndS"])
    return demo_metadata(int(ref.get("episodeIndex", 0)), ref["datasetKey"])["durationS"]


def reference_actions(ref: dict[str, Any], start_s: float, end_s: float) -> tuple[Any, ...]:
    """Demo rows for the reference: from its action package or its LeRobot dataset."""
    if is_package_reference(ref):
        return action_package.load_actions(Path(ref["_package_dir"]), start_s, end_s)
    return load_demo_actions(demo_dataset_dir(ref["datasetKey"]), start_s, end_s, int(ref.get("episodeIndex", 0)))


def demo_metadata(episode_index: int = 0, dataset_key: str = DATASET_KEY) -> dict[str, Any]:
    import polars as pl

    dataset_dir = demo_dataset_dir(dataset_key)
    info_path = dataset_dir / "meta/info.json"
    if not info_path.is_file():
        raise HTTPException(404, "LeRobot-Metadaten fehlen")
    info = json.loads(info_path.read_text())
    if not 0 <= episode_index < info["total_episodes"]:
        raise HTTPException(422, "Episodenindex liegt außerhalb des Datensatzes")
    columns = [
        "episode_index", "length",
        "videos/observation.images.wrist/chunk_index",
        "videos/observation.images.wrist/file_index",
        "videos/observation.images.wrist/from_timestamp",
        "videos/observation.images.wrist/to_timestamp",
    ]
    row = None
    for path in sorted((dataset_dir / "meta/episodes").glob("chunk-*/file-*.parquet")):
        matches = pl.read_parquet(path, columns=columns).filter(pl.col("episode_index") == episode_index)
        if not matches.is_empty():
            row = matches.row(0, named=True)
            break
    if row is None:
        raise HTTPException(404, "Episode wurde in den LeRobot-Metadaten nicht gefunden")
    prefix = "videos/observation.images.wrist/"
    video_path = dataset_dir / info["video_path"].format(
        video_key="observation.images.wrist",
        chunk_index=row[prefix + "chunk_index"],
        file_index=row[prefix + "file_index"],
    )
    if not video_path.is_file():
        raise HTTPException(404, "LeRobot-Video für diese Episode fehlt")
    return {"name": dataset_dir.name, "fps": info["fps"],
            "episodeIndex": episode_index, "totalEpisodes": info["total_episodes"],
            "durationS": row["length"] / info["fps"],
            "videoStartS": row[prefix + "from_timestamp"], "videoPath": video_path}


def _sha256_file(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def matching_demo_videos_by_hash(size: int, digest: bytes) -> list[dict[str, Any]]:
    """Return every episode using this exact video file, including its time offset."""
    matches: list[dict[str, Any]] = []
    checked: dict[Path, bool] = {}
    for key in demo_datasets():
        try:
            dataset = demo_dataset_dir(key)
            total = int(json.loads((dataset / "meta/info.json").read_text())["total_episodes"])
        except (HTTPException, OSError, ValueError, KeyError):
            continue
        for episode in range(total):
            try:
                info = demo_metadata(episode, key)
                path = info["videoPath"]
                if path not in checked:
                    checked[path] = path.stat().st_size == size and _sha256_file(path) == digest
                if checked[path]:
                    matches.append({"datasetKey": key, **{name: value for name, value in info.items()
                                                      if name != "videoPath"}})
            except (HTTPException, OSError, ValueError, KeyError):
                continue
    return matches


def matching_demo_videos(path: Path) -> list[dict[str, Any]]:
    return matching_demo_videos_by_hash(path.stat().st_size, _sha256_file(path))


@app.get("/api/demo/datasets")
def list_demo_datasets() -> dict[str, Any]:
    labels = {SIM_DATASET_KEY: "Gazebo-Aktionsdemo", PAI_CUBE_DATASET_KEY: "ROS PAI · Würfel (Wrist)"}
    return {"datasets": [{"key": key, "label": labels.get(key, key), "path": str(path)}
                         for key, path in demo_datasets().items()]}


@app.get("/api/demo/info")
def demo_info(episode_index: int = 0, dataset_key: str = DATASET_KEY) -> dict[str, Any]:
    info = demo_metadata(episode_index, dataset_key)
    return {key: value for key, value in info.items() if key != "videoPath"}


@app.get("/api/demo/video")
def demo_video(episode_index: int = 0, dataset_key: str = DATASET_KEY) -> FileResponse:
    return FileResponse(demo_metadata(episode_index, dataset_key)["videoPath"], media_type="video/mp4")


@app.get("/api/demo/actions")
def demo_actions(start_s: float, end_s: float, episode_index: int = 0, dataset_key: str = DATASET_KEY) -> dict[str, Any]:
    if dataset_key.startswith(action_package.PACKAGE_KEY_PREFIX):
        try:
            actions = action_package.load_actions(
                action_package.package_dir(dataset_key.removeprefix(action_package.PACKAGE_KEY_PREFIX)), start_s, end_s)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"count": len(actions), "firstS": actions[0].timestamp_s, "lastS": actions[-1].timestamp_s}
    if not 0 <= start_s < end_s <= demo_metadata(episode_index, dataset_key)["durationS"]:
        raise HTTPException(422, "Ungültiges Demonstrationsintervall")
    try:
        actions = load_demo_actions(demo_dataset_dir(dataset_key), start_s, end_s, episode_index)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"count": len(actions), "firstS": actions[0].timestamp_s,
            "lastS": actions[-1].timestamp_s}


@app.post("/api/robot/connect")
def connect_robot(connection: RobotConnection) -> dict[str, Any]:
    global matched_search, matched_reference_revision
    if not robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Roboter führt bereits eine Aufgabe aus")
    try:
        gazebo_url = None
        if connection.mode == "gazebo":
            parsed = urlsplit(connection.gazebo_url)
            if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
                    or parsed.username or parsed.password or parsed.path not in {"", "/"}):
                raise HTTPException(422, "Gazebo-Bridge muss eine lokale HTTP-Adresse sein")
            gazebo_url = connection.gazebo_url.rstrip("/")
        port = connection.port.strip() or os.getenv("SO101_FOLLOWER_PORT") or last_follower_port()
        if connection.mode != "gazebo" and not port:
            raise HTTPException(422, "Follower-Port fehlt")
        result = robot.connect(port, connection.robot_id, connection.urdf_path,
                               gazebo_url=gazebo_url)
        if connection.mode == "hardware":
            try:
                remember_follower_port(port)
            except OSError:
                pass  # A successful hardware connection must not fail on settings I/O.
        if gazebo_url:
            camera.set_gazebo(gazebo_url)
            try:
                camera.frame()
            except Exception:
                robot.close()
                camera.set_index(camera.index)
                raise
        with reference_lock:
            matched_search = None
            matched_reference_revision = None
        return result
    except HTTPException:
        raise
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        robot_task_lock.release()


@app.post("/api/robot/disconnect")
def disconnect_robot() -> dict[str, bool]:
    global matched_search, matched_reference_revision
    if not robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Roboter führt bereits eine Aufgabe aus")
    try:
        robot.close()
        if camera.source == "gazebo":
            camera.set_index(camera.index)
        with reference_lock:
            matched_search = None
            matched_reference_revision = None
        return {"ok": True}
    finally:
        robot_task_lock.release()


@app.post("/api/robot/stop")
def stop_robot_task() -> dict[str, bool]:
    robot_stop_event.set()
    return {"ok": True}


@app.post("/api/robot/reference-pose")
@app.post("/api/robot/sim/initial-pose")
def load_reference_pose() -> dict[str, Any]:
    global matched_search, matched_reference_revision, failed_reference_revision, failed_motion_revision
    if not robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Roboter führt bereits eine Aufgabe aus")
    try:
        def hold_position() -> None:
            # Hold the last verified goal. Re-sending the measured, sagged pose
            # would release the gravity load and lower the arm further.
            try:
                held = robot.hold_position()
                record_motion("reference_hold", holdJoints=list(held))
            except (RuntimeError, ValueError) as exc:
                record_motion("reference_hold_failed", error=str(exc))

        if not robot.connected:
            raise HTTPException(409, "SO-101 zuerst verbinden")
        with reference_lock:
            ref = reference
            revision = reference_revision
            matched_search = None
            matched_reference_revision = None
        if ref is None:
            raise HTTPException(409, "Zuerst ein Referenzbild übernehmen")
        if not has_joint_reference(ref):
            raise HTTPException(409, "Dieses Referenzbild enthält keine Gelenkpose; wähle einen Frame aus einem LeRobot-Datensatz oder ein Aktionspaket")
        start_s = float(ref["demoStartS"])
        dataset_key = ref["datasetKey"]
        if robot.mode != "gazebo" and dataset_key in {SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY}:
            raise HTTPException(409, "Diese Demonstration darf nur in Gazebo geladen werden")
        if robot.mode == "gazebo":
            robot.configure_gazebo_profile("ros-pai-cube" if dataset_key == PAI_CUBE_DATASET_KEY else "default")
        actions = reference_actions(ref, start_s, min(start_s + 0.1, reference_duration(ref)))
        if not actions:
            raise HTTPException(422, "Keine Gelenkposition am Referenzzeitpunkt gefunden")
        from backend.robot_workflow import reference_joint_targets
        from backend.so101_worker import ALL_NAMES, BODY_LIMITS_DEG
        target = reference_joint_targets(actions[0].observed_joints)
        # On hardware these are the calibrated servo ranges, not the URDF's.
        read_limits = getattr(robot, "joint_limits", None)
        limits = read_limits() if read_limits is not None else BODY_LIMITS_DEG
        target = list(target)
        for index, (name, value, (lower, upper)) in enumerate(zip(ALL_NAMES[:5], target[:5], limits)):
            if not lower <= value <= upper:
                # Recordings often rest at a servo stop (bottle1: shoulder
                # -89.1° vs. planning limit -86.9°). A few degrees are clamped;
                # the visual search corrects the slightly different view.
                if min(abs(value - lower), abs(value - upper)) > REFERENCE_CLAMP_DEG:
                    raise HTTPException(422, f"Referenzpose: {name} liegt außerhalb der Gelenkgrenzen "
                                             f"({value:.1f}° bei Grenze {lower:.1f}°…{upper:.1f}°)")
                target[index] = min(max(value, lower), upper)
                record_motion("reference_clamped", joint=name, recordedDeg=value, targetDeg=target[index])
        if not 0 <= target[5] <= 100:
            raise HTTPException(422, "Referenzpose: Greiferöffnung liegt außerhalb der Gelenkgrenzen")
        with reference_lock:
            failed_reference_revision = revision
        origin = robot.sync_command_state()
        steps = max(1, math.ceil(max(abs(a - b) for a, b in zip(origin, target)) / 7.0))
        robot_stop_event.clear()
        deadline = time.monotonic() + max(12, min(45, steps * 2.5))
        for index in range(1, steps + 1):
            if robot_stop_event.is_set():
                raise HTTPException(409, "Startpose gestoppt")
            waypoint = tuple(a + (b - a) * index / steps for a, b in zip(origin, target))
            robot.send_action(waypoint)
            # Do not queue the next joint step while the follower is still
            # catching up with this one.
            step_deadline = min(deadline, time.monotonic() + 2.5)
            while time.monotonic() < step_deadline:
                if robot_stop_event.is_set():
                    raise HTTPException(409, "Startpose gestoppt")
                measured = robot.current_joints()
                record_motion("reference_waypoint", step=index, steps=steps,
                              targetJoints=waypoint, measuredJoints=measured)
                if max(abs(a - b) for a, b in zip(measured, waypoint)) <= 3:
                    break
                time.sleep(0.1)
            else:
                actual = robot.current_joints()
                record_motion("reference_waypoint_blocked", step=index, steps=steps,
                              targetJoints=waypoint, measuredJoints=actual)
                hold_position()
                lag = max(range(6), key=lambda joint: abs(actual[joint] - waypoint[joint]))
                raise HTTPException(422, f"Referenzpose: {ALL_NAMES[lag]} blieb bei "
                                    f"{actual[lag]:.1f} statt {waypoint[lag]:.1f} "
                                    f"(Zwischenschritt {index}/{steps})")
        try:
            # The servos stop a few degrees short of a loaded goal; correct
            # that steady-state error so the camera really sees the demo view.
            robot.settle_joints(target, tolerance_deg=1.0, settle_timeout_s=8.0)
        except RuntimeError as exc:
            record_motion("reference_settle_failed", targetJoints=target, error=str(exc))
        deadline = time.monotonic() + 6
        stable_reads = 0
        while time.monotonic() < deadline:
            if max(abs(a - b) for a, b in zip(robot.current_joints(), target)) <= 2:
                stable_reads += 1
            else:
                stable_reads = 0
            if stable_reads >= 3:
                cube_reset = robot.mode == "gazebo" and dataset_key == PAI_CUBE_DATASET_KEY
                if cube_reset:
                    reset_gazebo_cube()
                with reference_lock:
                    if reference_revision == revision:
                        failed_reference_revision = None
                        failed_motion_revision = None
                return {"joints": list(target), "cubeReset": cube_reset}
            time.sleep(0.1)
        actual = robot.current_joints()
        record_motion("reference_pose_blocked", targetJoints=target, measuredJoints=actual)
        hold_position()
        lag = max(range(6), key=lambda joint: abs(actual[joint] - target[joint]))
        raise HTTPException(422, f"SO-101 erreichte die Referenzpose nicht: {ALL_NAMES[lag]} "
                            f"{actual[lag]:.1f} statt {target[lag]:.1f}")
    except HTTPException:
        raise
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        robot_task_lock.release()


@app.post("/api/robot/sim/randomize-cube")
def randomize_sim_cube() -> dict[str, float]:
    global matched_search, matched_reference_revision
    if not robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Roboter führt bereits eine Aufgabe aus")
    try:
        if not robot.connected or robot.mode != "gazebo":
            raise HTTPException(409, "Zuerst Gazebo verbinden")
        with reference_lock:
            if reference is None or reference.get("datasetKey") != PAI_CUBE_DATASET_KEY:
                raise HTTPException(409, "Zuerst einen ROS-PAI-Würfelframe übernehmen")
        result = randomize_gazebo_cube()
        with reference_lock:
            matched_search = None
            matched_reference_revision = None
        return result
    except HTTPException:
        raise
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        robot_task_lock.release()


@app.post("/api/robot/search")
def search_pose(request: SearchRequest) -> dict[str, Any]:
    global matched_search, matched_reference_revision, failed_motion_revision
    if not robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Roboter führt bereits eine Aufgabe aus")
    revision: int | None = None
    try:
        with search_progress_lock:
            search_progress.update(active=True, sequence=0, analysis=None)
        reset_search_memory()
        robot_stop_event.clear()
        with reference_lock:
            ref = reference
            revision = reference_revision
            matched_search = None
            matched_reference_revision = None
        if ref is None or ref.get("object") is None or ref.get("_mask_array") is None:
            raise HTTPException(409, "Zuerst ein segmentiertes Referenzbild übernehmen")
        # A search may always start from the current pose, also after a failed
        # reference pose or XYZ move; the arm now holds its last verified goal.
        if not robot.connected:
            raise HTTPException(409, "SO-101 zuerst verbinden")
        dataset_key = ref.get("datasetKey")
        if robot.mode == "gazebo":
            robot.configure_gazebo_profile("ros-pai-cube" if dataset_key == PAI_CUBE_DATASET_KEY else "default")
        robot.sync_command_state()
        prompt = ref["prompt"]
        from backend.robot_workflow import align_reference_roll_opening, find_matching_pose
        if has_joint_reference(ref):
            start_s = float(ref["demoStartS"])
            actions = reference_actions(ref, start_s, min(start_s + 0.1, reference_duration(ref)))
            align_reference_roll_opening(
                robot, actions[0].observed_joints,
                gazebo_gripper_degrees=False,
                should_stop=robot_stop_event.is_set,
            )
        from backend.staged_search import SearchLimits
        from backend.visual_servo import ServoModel
        with reference_lock:
            # Keep what earlier searches learned for this reference image only.
            for stale in [key for key in servo_models if key != revision]:
                del servo_models[stale]
            servo_model = servo_models.setdefault(revision, ServoModel())
        result = find_matching_pose(robot, lambda: measure_current_visual(prompt), request.threshold,
                                    min_iou=request.min_iou, max_scale_error=request.max_scale_error,
                                    radius_m=request.radius_cm / 100, max_roll_deg=request.max_roll_deg,
                                    should_stop=robot_stop_event.is_set, model=servo_model,
                                    limits=SearchLimits(radius_m=request.radius_cm / 100,
                                                        max_measurements=request.max_measurements,
                                                        max_time_s=request.max_time_s,
                                                        orbit_deg=request.orbit_deg,
                                                        roll_deg=request.max_roll_deg),
                                    log=record_motion)
        if result.stop_reason and any(reason in result.stop_reason for reason in
                                      ("XYZ-Ziel", "XYZ-Pfad", "Gelenkziel", "SO-101-Gelenke")):
            with reference_lock:
                if reference_revision == revision:
                    failed_motion_revision = revision
        if result.matched:
            result = replace(result, best_joints=tuple(robot.current_joints()))
            with reference_lock:
                if reference_revision != revision:
                    raise HTTPException(409, "Referenzbild wurde während der Suche geändert")
                matched_search = result
                matched_reference_revision = revision
        return {"matched": result.matched, "stopReason": result.stop_reason,
                # JSON has no infinity: no valid measurement gives no score.
                "bestDistance": result.best.distance if math.isfinite(result.best.distance) else None,
                "bestMetrics": result.best.metrics, "lastPhase": result.trials[-1].phase if result.trials else "start",
                "bestPositionM": result.best.position_m, "trials": len(result.trials),
                "trialDetails": [{"positionM": trial.position_m, "score": trial.distance,
                                  "phase": trial.phase, "rollDeg": trial.roll_deg,
                                  "metrics": trial.metrics} for trial in result.trials],
                "matchReady": result.matched, **yoloe_warning(),
                "motionRecoveryRequired": failed_motion_revision == revision}
    except HTTPException:
        raise
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        if any(reason in str(exc) for reason in
               ("XYZ-Ziel", "XYZ-Pfad", "Gelenkziel", "SO-101-Gelenke")):
            with reference_lock:
                if reference_revision == revision:
                    failed_motion_revision = revision
        raise HTTPException(422, str(exc)) from exc
    finally:
        with search_progress_lock:
            search_progress["active"] = False
        robot_task_lock.release()


@app.get("/api/robot/search/progress")
def get_search_progress(since: int = 0) -> dict[str, Any]:
    with search_progress_lock:
        return {"active": search_progress["active"], "sequence": search_progress["sequence"],
                "analysis": search_progress["analysis"] if search_progress["active"] and search_progress["sequence"] > since else None,
                **yoloe_warning()}


def yoloe_warning() -> dict[str, Any]:
    return {"yoloeMissStreak": yoloe_misses["streak"], "yoloeMissStreakMax": yoloe_misses["max"],
            "yoloeConfidence": yoloe_misses["confidence"], "yoloeMissWarningFrames": YOLOE_MISS_WARNING_FRAMES}


@app.post("/api/robot/execute")
def execute_action(request: ExecuteRequest) -> dict[str, Any]:
    global matched_search, matched_reference_revision
    if not robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Roboter führt bereits eine Aufgabe aus")
    try:
        with reference_lock:
            ref = reference
            result = matched_search
            valid_match = result is not None and matched_reference_revision == reference_revision
        # The demo segment is defined by the reference frame; a pose match is
        # optional. Without one, the segment is replayed from the current pose.
        if not has_joint_reference(ref):
            raise HTTPException(409, "Für die Aktionsausführung zuerst einen Frame aus einem LeRobot-Datensatz oder ein Aktionspaket als Referenz übernehmen")
        dataset_key = ref["datasetKey"]
        if dataset_key in {SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY} and getattr(robot, "mode", "hardware") != "gazebo":
            raise HTTPException(409, "Gazebo-Demonstration darf nur im Gazebo-Modus ausgeführt werden")
        start_s = float(ref["demoStartS"])
        episode_index = int(ref.get("episodeIndex", 0))
        # The UI's episode length counts frames, one frame past the last row.
        if request.end_s <= start_s or request.end_s > reference_duration(ref) + 0.05:
            raise HTTPException(422, "Endzeit muss nach dem Referenzframe und innerhalb der Demonstration liegen")
        if not robot.connected:
            raise HTTPException(409, "SO-101 zuerst verbinden")
        if valid_match and (
                math.dist(robot.end_effector_position_m(), result.best.position_m) > 0.005
                or (result.best_joints is not None
                    and max(abs(a - b) for a, b in zip(robot.current_joints(), result.best_joints)) > 2)):
            # The arm left the matched pose: still execute, but from where it is now.
            valid_match = False
        if not valid_match:
            result = None
        def consume_match() -> None:
            global matched_search, matched_reference_revision
            with reference_lock:
                matched_search = None
                matched_reference_revision = None
        robot_stop_event.clear()
        from backend.robot_workflow import execute_demo_segment
        record_motion("execute_start", datasetKey=dataset_key, startS=start_s, endS=request.end_s,
                      checkCollisions=request.check_collisions,
                      fromMatchedPose=result is not None)
        ignored: list[dict[str, Any]] = []
        sent = execute_demo_segment(robot, result, None, start_s, request.end_s,
                                    episode_index=episode_index,
                                    actions=reference_actions(ref, start_s, request.end_s),
                                    settle_grip=(dataset_key == PAI_CUBE_DATASET_KEY and robot.mode == "gazebo"),
                                    should_stop=robot_stop_event.is_set,
                                    on_preflight_complete=consume_match,
                                    check_collisions=request.check_collisions,
                                    on_plan=lambda plan: ignored.extend(plan.get("ignored_collisions") or []))
        consume_match()
        record_motion("execute_end", actionsSent=sent, checkCollisions=request.check_collisions)
        return {"actionsSent": sent, "fromMatchedPose": result is not None, "ignoredCollisions": ignored}
    except HTTPException:
        raise
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        robot_task_lock.release()


@app.post("/api/camera/source")
def set_camera_source(source: CameraSource) -> dict[str, Any]:
    global tracking_result, tracking_time, tracking_prompt
    if robot_task_lock.locked():
        raise HTTPException(409, "Kamera während einer Roboteraufgabe nicht wechseln")
    if robot.connected and robot.mode == "gazebo":
        raise HTTPException(409, "Gazebo-Kamera während der Simulation nicht wechseln")
    camera.set_index(source.index)
    with tracking_lock:
        sam2_tracker.reset()
        tracking_result = None
        tracking_time = 0.0
        tracking_prompt = None
    return {"cameraIndex": camera.index}


@app.post("/api/tracking/reset")
def reset_tracking() -> dict[str, bool]:
    global tracking_result, tracking_time, tracking_prompt
    with tracking_lock:
        sam2_tracker.reset()
        tracking_result = None
        tracking_time = 0.0
        tracking_prompt = None
    return {"ok": True}


@app.post("/api/video-tracking/reset")
def reset_video_tracking() -> dict[str, bool]:
    global video_tracking_prompt
    with video_tracking_lock:
        video_tracker.reset()
        video_tracking_prompt = None
    return {"ok": True}


@app.post("/api/camera/close")
def close_camera() -> dict[str, bool]:
    if robot_task_lock.locked():
        raise HTTPException(409, "Kamera während einer Roboteraufgabe nicht schließen")
    reset_tracking()
    camera.close()
    return {"ok": True}


@app.post("/api/reference")
async def set_reference(
    file: UploadFile = File(...), segment: bool = Form(True), prompt: str = Form("spray bottle"),
    dataset_key: str | None = Form(None, alias="datasetKey"),
    demo_start_s: float | None = Form(None, alias="demoStartS"),
    episode_index: int = Form(0, alias="episodeIndex"),
) -> dict[str, Any]:
    global reference, reference_revision, matched_search, matched_reference_revision, failed_reference_revision, failed_motion_revision
    if robot_task_lock.locked():
        raise HTTPException(409, "Referenzbild während einer Roboteraufgabe nicht wechseln")
    data = await file.read()
    if len(data) > 25_000_000:
        raise HTTPException(413, "Bild ist zu groß")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(422, "Ungültiges Bild")
    prompt = prompt.strip()
    if not prompt or len(prompt) > 100:
        raise HTTPException(422, "Objektbeschreibung muss 1 bis 100 Zeichen lang sein")
    if dataset_key in {SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY} and segment:
        result = analyze(frame, True, prompt, gazebo_spray_mask(frame), None, "Gazebo · Rotmaske")
    else:
        result = analyze(frame, segment, prompt)
    if dataset_key is not None:
        if not is_demo_dataset(dataset_key) or demo_start_s is None or not segment or result["object"] is None:
            raise HTTPException(422, "Demonstrationsframe muss aus einem unterstützten Video stammen und segmentiert sein")
        if not 0 <= demo_start_s < demo_metadata(episode_index, dataset_key)["durationS"]:
            raise HTTPException(422, "Demonstrationszeit liegt außerhalb des Videos")
        result["datasetKey"] = dataset_key
        result["demoStartS"] = demo_start_s
        result["episodeIndex"] = episode_index
    with reference_lock:
        if robot_task_lock.locked():
            raise HTTPException(409, "Referenzbild während einer Roboteraufgabe nicht wechseln")
        reference = result
        reference_revision += 1
        matched_search = None
        matched_reference_revision = None
        failed_reference_revision = None
        failed_motion_revision = None
    if dataset_key is not None and camera.source == "usb":
        # A training frame came from this wrist camera: capture live frames in
        # the same mode, so both images share aspect ratio and field of view.
        if camera.set_resolution(int(result["width"]), int(result["height"])):
            reset_tracking()
    return public(result)


def camera_mjpeg_frames():
    """Send a short-lived stream so development reloads can finish promptly."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        started = time.monotonic()
        try:
            frame = prepare_live_frame(camera.frame())
        except HTTPException:
            return
        if frame.shape[1] > 640:
            preview_height = max(1, round(frame.shape[0] * 640 / frame.shape[1]))
            frame = cv2.resize(frame, (640, preview_height), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        payload = jpeg.tobytes()
        yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
               + str(len(payload)).encode() + b"\r\n\r\n" + payload + b"\r\n")
        remaining = 1 / 30 - (time.monotonic() - started)
        if remaining > 0:
            time.sleep(remaining)


@app.get("/api/live-stream")
def live_stream() -> StreamingResponse:
    return StreamingResponse(camera_mjpeg_frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/api/live-frame")
def live_frame(segment: bool = True, prompt: str = "spray bottle", sam2: bool = False) -> dict[str, Any]:
    global tracking_result, tracking_time, tracking_prompt
    prompt = prompt.strip()
    if not prompt or len(prompt) > 100:
        raise HTTPException(422, "Objektbeschreibung muss 1 bis 100 Zeichen lang sein")
    if segment and sam2:
        with tracking_lock:
            now = time.monotonic()
            if tracking_prompt != prompt:
                sam2_tracker.reset()
                tracking_result = None
                tracking_prompt = prompt
            if tracking_result is not None and now - tracking_time < 1.0:
                return public(tracking_result)
            frame = prepare_live_frame(camera.frame())
            if sam2_tracker.state is None:
                mask, confidence = (gazebo_spray_mask(frame), None) if camera.source == "gazebo" else segmenter.mask(frame, prompt)
                if mask is not None:
                    mask = sam2_tracker.seed(frame, largest_component(mask))
                source = ("Gazebo-Rotmaske → SAM 2.1 Tiny" if mask is not None else "Gazebo-Rotmaske (Suche)") if camera.source == "gazebo" else ("YOLOE → SAM 2.1 Tiny" if mask is not None else "YOLOE (Suche)")
            else:
                try:
                    mask = sam2_tracker.track(frame)
                except RuntimeError as exc:
                    tracking_result = None
                    tracking_time = 0.0
                    raise HTTPException(409, str(exc)) from exc
                confidence = None
                source = "SAM 2.1 Tiny"
            result = analyze(frame, True, prompt, mask, confidence, source)
            add_comparison(result, prompt)
            tracking_result = result
            tracking_time = now
            return public(result)
    else:
        if sam2_tracker.state is not None:
            reset_tracking()
        frame = camera.frame()
        result = analyze_camera_frame(frame, segment, prompt)
        add_comparison(result, prompt)
        return public(result)


@app.post("/api/video-frame")
def video_frame(
    file: UploadFile = File(...),
    prompt: str = Form("spray bottle"),
    segment: bool = Form(True),
    sam2: bool = Form(True),
    start: bool = Form(False),
    auto_seed: bool = Form(False, alias="autoSeed"),
    point_x: int | None = Form(None, alias="pointX"),
    point_y: int | None = Form(None, alias="pointY"),
) -> dict[str, Any]:
    global video_tracking_prompt
    prompt = prompt.strip()
    if not prompt or len(prompt) > 100:
        raise HTTPException(422, "Objektbeschreibung muss 1 bis 100 Zeichen lang sein")
    data = file.file.read(10_000_001)
    if len(data) > 10_000_000:
        raise HTTPException(413, "Videoframe ist zu groß")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(422, "Ungültiger Videoframe")

    if not segment or not sam2:
        with video_tracking_lock:
            video_tracker.reset()
            video_tracking_prompt = None
        result = analyze(frame, segment, prompt)
    else:
        with video_tracking_lock:
            if start or video_tracking_prompt != prompt:
                video_tracker.reset()
                video_tracking_prompt = prompt
            if video_tracker.state is None:
                if point_x is not None and point_y is not None:
                    if not (0 <= point_x < frame.shape[1] and 0 <= point_y < frame.shape[0]):
                        raise HTTPException(422, "Startpunkt liegt außerhalb des Bildes")
                    mask = video_tracker.seed_point(frame, point_x, point_y)
                    confidence = None
                    source = "SAM 2.1 Tiny · Punkt"
                elif auto_seed:
                    mask, confidence = segmenter.mask(frame, prompt)
                    if mask is None:
                        raise HTTPException(422, "YOLOE fand kein Objekt im Startbild")
                    mask = video_tracker.seed(frame, largest_component(mask))
                    source = "YOLOE → SAM 2.1 Tiny"
                else:
                    raise HTTPException(409, "Spray im Startbild anklicken oder YOLOE-Start wählen")
            else:
                mask = video_tracker.track(frame)
                confidence = None
                source = "SAM 2.1 Tiny"
            result = analyze(frame, True, prompt, mask, confidence, source)
    add_comparison(result, prompt)
    return public(result)


def add_comparison(result: dict[str, Any], prompt: str) -> None:
    with reference_lock:
        ref = reference
    result["comparison"] = None
    if ref and ref["prompt"] == prompt and ref["object"] and result["object"]:
        result["comparison"] = comparison_metrics(ref, result)


def comparison_metrics(ref: dict[str, Any], live: dict[str, Any], size_weight: float = 0.2) -> dict[str, Any]:
    """Keep live display and pose search on the same metric implementation."""
    return compare_images(ref, live, lpips_distance, size_weight=size_weight)


def measure_current_distance(prompt: str = "spray bottle", size_weight: float = 0.2) -> float:
    """Fresh pose-search score: normalized LPIPS plus apparent-size error.

    The size term is |log(sqrt(live_area/reference_area))|, zero at equal
    apparent linear size. It supplies depth information removed by normalization.
    """
    if not math.isfinite(size_weight) or size_weight < 0:
        raise ValueError("size_weight muss endlich und nichtnegativ sein")
    with reference_lock:
        ref = reference
    if ref is None or ref["prompt"] != prompt or ref.get("_normalized_array") is None:
        raise ValueError("Zuerst ein segmentiertes Referenzbild mit demselben Objektprompt wählen")
    result = analyze_camera_frame(camera.frame(), True, prompt)
    if result.get("_normalized_array") is None:
        raise ValueError("Objekt im aktuellen Kamerabild nicht segmentiert")
    return comparison_metrics(ref, result, size_weight)["distance"]


SEARCH_MEASUREMENT_SAMPLES = 3
MEDIAN_METRICS = ("scaleRatio", "iou", "centerDx", "centerDy", "centerDistance", "lpips", "distance",
                  "borderContactFraction")


def median_metrics(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Robust per-metric median of several frames taken at one pose.

    At a fixed pose, single frames varied by up to 0.08 LPIPS, 0.06 scale and
    0.1 IoU (mask flicker). The median removes such outliers without delay.
    """
    combined = dict(samples[0])
    for key in MEDIAN_METRICS:
        values = [sample[key] for sample in samples if sample.get(key) is not None]
        combined[key] = float(np.median(values)) if values else None
    combined["objectClipped"] = sum(bool(sample.get("objectClipped")) for sample in samples) * 2 > len(samples)
    combined["depthDirection"] = ("zurück" if combined["scaleRatio"] > 1.03 else
                                  "näher" if combined["scaleRatio"] < 0.97 else "passend")
    combined["samples"] = len(samples)
    return combined


# At most this many frames per search measurement may come from SAM 2 (~1 s each).
SEARCH_TRACKED_FRAMES = 2
search_tracker = Sam2Tracker(CACHE_DIR / "sam2.1_hiera_tiny.pt")
search_memory: dict[str, Any] = {}  # Last frame/mask YOLOE segmented during the current search.


# Consecutive frames without a YOLOE detection from which the UI warns (two failed measurements).
YOLOE_MISS_WARNING_FRAMES = 6
yoloe_misses = {"streak": 0, "max": 0, "confidence": None}


def reset_search_memory() -> None:
    search_memory.clear()
    search_tracker.reset()
    yoloe_misses.update(streak=0, max=0, confidence=None)


def note_yoloe_frame(detected: bool, confidence: float | None = None) -> None:
    """Count frames in a row in which YOLOE found nothing (SAM 2 may still have
    filled in). A long streak usually means the prompt does not fit: on 1.12.
    "spray" instead of "spray bottle" gave confidences of only 0.05-0.13."""
    if detected:
        yoloe_misses.update(streak=0, confidence=confidence)
    else:
        yoloe_misses["streak"] += 1
        yoloe_misses["max"] = max(yoloe_misses["max"], yoloe_misses["streak"])


def remember_search_mask(frame: np.ndarray, mask: np.ndarray, prompt: str) -> None:
    search_memory.update(frame=prepare_live_frame(frame).copy(), mask=mask.copy(), prompt=prompt, seeded=False)


def track_search_mask(frame: np.ndarray, prompt: str) -> dict[str, Any] | None:
    """Follow the last YOLOE mask of this search into ``frame`` with SAM 2.

    Seeded from the last frame YOLOE segmented; further misses keep tracking
    from there. A mask that is empty or changed size by more than 3x is
    rejected as a lost track.
    """
    if camera.source == "gazebo" or search_memory.get("prompt") != prompt or search_memory.get("mask") is None:
        return None
    frame = prepare_live_frame(frame)
    try:
        with tracking_lock:
            if search_tracker.predictor is None and sam2_tracker.predictor is not None:
                search_tracker.predictor, search_tracker.device = sam2_tracker.predictor, sam2_tracker.device
            if not search_memory.get("seeded"):
                search_tracker.seed(search_memory["frame"], search_memory["mask"])
                search_memory["seeded"] = True
            elif search_tracker.state is not None and search_tracker.state["num_frames"] >= 8:
                # Tracking time grew from 0.6 to 1.8 s per frame with the memory; restart it.
                search_tracker.seed(search_tracker.last_frame, search_tracker.last_mask)
            mask = largest_component(search_tracker.track(frame))
    except (RuntimeError, ValueError) as exc:
        record_motion("search_tracking_failed", error=str(exc))
        search_memory["seeded"] = False
        return None
    area, previous = int(np.count_nonzero(mask)), int(np.count_nonzero(search_memory["mask"]))
    if area == 0 or not previous / 3 <= area <= previous * 3:
        record_motion("search_tracking_failed", error="SAM-2-Maske leer oder Größe unplausibel",
                      areaPx=area, previousAreaPx=previous)
        search_memory["seeded"] = False
        return None
    return analyze(frame, True, prompt, mask, None, "SAM 2.1 (YOLOE-Aussetzer)")


def measure_current_visual(prompt: str = "spray bottle",
                           samples: int = SEARCH_MEASUREMENT_SAMPLES) -> dict[str, Any]:
    """Acquire fresh segmented camera frames and return their median metrics."""
    with reference_lock:
        ref = reference
    if ref is None or ref["prompt"] != prompt or ref.get("_mask_array") is None:
        raise ValueError("Zuerst ein segmentiertes Referenzbild mit demselben Objektprompt wählen")
    measured: list[tuple[dict[str, Any], dict[str, Any]]] = []
    unsegmented: dict[str, Any] | None = None
    confidences: list[float] = []
    frames = 0
    # Adaptive sampling: 3 frames normally; if the detector flickers (on 1.12.
    # 64 of 90 measurements failed, sometimes 0.5 s after a success at the
    # same pose), take up to 3 more frames before reporting "not segmented".
    # A failed measurement makes the servo return to its best view, which
    # looked like the arm wrongly backing away from the object.
    tracked_frames = 0
    while frames < max(1, samples) or (samples > 1 and len(measured) < 2 and frames < 2 * samples):
        frames += 1
        raw = camera.frame()
        frame_result = analyze_camera_frame(raw, True, prompt)
        note_yoloe_frame(frame_result.get("_mask_array") is not None,
                         (frame_result.get("object") or {}).get("confidence"))
        if frame_result.get("_mask_array") is None:
            # YOLOE missed it (confidence was only 0.055-0.13 on 1.12.):
            # let SAM 2 follow the last good mask into this frame instead.
            tracked = track_search_mask(raw, prompt) if tracked_frames < SEARCH_TRACKED_FRAMES else None
            if tracked is None:
                unsegmented = frame_result
                continue
            tracked_frames += 1
            frame_result = tracked
        else:
            remember_search_mask(raw, frame_result["_mask_array"], prompt)
        if (frame_result.get("object") or {}).get("confidence") is not None:
            confidences.append(float(frame_result["object"]["confidence"]))
        frame_metrics = comparison_metrics(ref, frame_result)
        if frame_metrics["resolutionMismatch"]:
            # Different aspect ratios mean different fields of view; the search
            # would converge at a systematically wrong distance.
            raise RuntimeError(f"Kamerabild {frame_metrics['liveSize']} und Referenz {frame_metrics['referenceSize']} haben "
                               "unterschiedliche Seitenverhältnisse; Kamera auf die Auflösung des Trainingsvideos stellen")
        measured.append((frame_result, frame_metrics))
    # Lost masks are tolerated; at least two frames (one when sampling once) must segment.
    if not measured or len(measured) < min(2, max(1, samples)):
        record_motion("search_measurement_failed", reason="Objekt nicht segmentiert",
                      segmentedFrames=len(measured), frames=frames)
        if unsegmented is not None:
            # Show the frame without a mask, so the user sees what the camera saw.
            with search_progress_lock:
                if search_progress["active"]:
                    search_progress["sequence"] += 1
                    search_progress["analysis"] = public(unsegmented)
        raise ValueError("Objekt im aktuellen Kamerabild nicht segmentiert")
    metrics = median_metrics([item[1] for item in measured])
    metrics["segmentedFrames"] = f"{len(measured)}/{frames}"
    if tracked_frames:
        metrics["sam2TrackedFrames"] = tracked_frames
    if confidences:
        metrics["detectionConfidence"] = round(float(np.median(confidences)), 3)
    # Show the frame closest to the median size so image and numbers agree.
    result = min(measured, key=lambda item: abs(item[1]["scaleRatio"] - metrics["scaleRatio"]))[0]
    result["comparison"] = metrics
    if robot.connected:
        state_reader = getattr(robot, "motion_state", None)
        if callable(state_reader):
            try:
                motion_state = state_reader()
            except (RuntimeError, ValueError):
                motion_state = None
        else:
            motion_state = None
        record_motion("search_measurement", metrics=metrics, motionState=motion_state)
    with search_progress_lock:
        if search_progress["active"]:
            search_progress["sequence"] += 1
            search_progress["analysis"] = public(result)
    return metrics
