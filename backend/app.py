"""Small local camera and reference-frame API for visual-servoing experiments."""

from __future__ import annotations

import base64
import json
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
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.sam2_tracking import Sam2Tracker
from backend.so101_bridge import SO101Bridge
from backend.pose_search import SearchResult, load_demo_actions
from backend.url_videos import VIDEO_TYPES, VideoImportError, cached_video_path, import_video_url


CACHE_DIR = Path(__file__).resolve().parents[1] / ".model-cache"
VIDEO_CACHE_DIR = CACHE_DIR / "url-videos"
DATASET_DIR = Path(os.getenv("LEROBOT_DATASET_DIR", Path(__file__).resolve().parents[1] / "tele-test/test1_20261112_020002"))
DATASET_KEY = os.getenv("LEROBOT_DATASET_KEY", "tele-test")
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

    def _capture_loop(self, index: int) -> None:
        capture = cv2.VideoCapture(index)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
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
                bgr, imgsz=640, conf=0.05, retina_masks=True, verbose=False
            )[0]
        if result.masks is None or not len(result.boxes):
            return None, None
        selected = int(result.boxes.conf.argmax().item())
        mask = result.masks.data[selected].cpu().numpy()
        if mask.shape != bgr.shape[:2]:
            mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]))
        return (mask > 0.5).astype(np.uint8) * 255, round(float(result.boxes.conf[selected]), 3)


camera = Camera()
segmenter = Segmentation()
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
lpips_model: Any = None
lpips_device = "cpu"
lpips_lock = threading.Lock()
robot = SO101Bridge()
robot_task_lock = threading.Lock()
robot_stop_event = threading.Event()
search_progress_lock = threading.Lock()
search_progress: dict[str, Any] = {"active": False, "sequence": 0, "analysis": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    camera.close()
    robot.close()


app = FastAPI(title="OneShot visual comparison", lifespan=lifespan)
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
    min_iou: float = Field(default=0.9, ge=0, le=1)
    max_scale_error: float = Field(default=0.1, ge=0, le=1)
    radius_cm: float = Field(default=3.0, ge=0.5, le=6.0)
    max_roll_deg: float = Field(default=15.0, ge=0, le=30.0)


class ExecuteRequest(BaseModel):
    end_s: float = Field(gt=0, le=3600)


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


@app.get("/api/reference")
def current_reference() -> dict[str, Any]:
    with reference_lock:
        if reference is None:
            raise HTTPException(404, "Kein Referenzbild gewählt")
        return public(reference)


@app.get("/api/status")
def status() -> dict[str, Any]:
    with reference_lock:
        match_ready = matched_search is not None and matched_reference_revision == reference_revision
    return {"cameraIndex": camera.index, "cameraSource": camera.source,
            "robotMode": getattr(robot, "mode", "hardware"), "referenceLoaded": reference is not None,
            "robotConnected": robot.connected, "matchReady": match_ready and robot.connected,
            "datasetKey": DATASET_KEY, "defaultFollowerPort": os.getenv("SO101_FOLLOWER_PORT", "")}


@app.post("/api/video-url")
def load_video_url(request: VideoUrlRequest) -> dict[str, str]:
    try:
        video_id, _, name = import_video_url(request.url, VIDEO_CACHE_DIR)
    except VideoImportError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"videoUrl": f"/api/video-url/{video_id}", "name": name}


@app.get("/api/video-url/{video_id}")
def serve_video_url(video_id: str) -> FileResponse:
    try:
        path = cached_video_path(video_id, VIDEO_CACHE_DIR)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return FileResponse(path, media_type=VIDEO_TYPES[path.suffix])


def demo_dataset_dir(dataset_key: str) -> Path:
    if dataset_key == DATASET_KEY:
        return DATASET_DIR
    if dataset_key == SIM_DATASET_KEY and SIM_DATASET_DIR.is_dir():
        return SIM_DATASET_DIR
    if dataset_key == PAI_CUBE_DATASET_KEY and PAI_CUBE_DATASET_DIR.is_dir():
        return PAI_CUBE_DATASET_DIR
    raise HTTPException(422, "Unbekannter Demonstrationsdatensatz")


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


@app.get("/api/demo/info")
def demo_info(episode_index: int = 0, dataset_key: str = DATASET_KEY) -> dict[str, Any]:
    info = demo_metadata(episode_index, dataset_key)
    return {key: value for key, value in info.items() if key != "videoPath"}


@app.get("/api/demo/video")
def demo_video(episode_index: int = 0, dataset_key: str = DATASET_KEY) -> FileResponse:
    return FileResponse(demo_metadata(episode_index, dataset_key)["videoPath"], media_type="video/mp4")


@app.get("/api/demo/actions")
def demo_actions(start_s: float, end_s: float, episode_index: int = 0, dataset_key: str = DATASET_KEY) -> dict[str, Any]:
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
        elif not connection.port.strip():
            raise HTTPException(422, "Follower-Port fehlt")
        result = robot.connect(connection.port, connection.robot_id, connection.urdf_path,
                               gazebo_url=gazebo_url)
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


@app.post("/api/robot/sim/initial-pose")
def set_sim_initial_pose() -> dict[str, Any]:
    global matched_search, matched_reference_revision
    if not robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Roboter führt bereits eine Aufgabe aus")
    try:
        if not robot.connected or robot.mode != "gazebo":
            raise HTTPException(409, "Zuerst Gazebo verbinden")
        with reference_lock:
            ref = reference
            matched_search = None
            matched_reference_revision = None
        if ref is None or ref.get("datasetKey") not in {DATASET_KEY, SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY} or ref.get("demoStartS") is None:
            raise HTTPException(409, "Zuerst einen Demonstrationsframe übernehmen")
        start_s = float(ref["demoStartS"])
        episode = int(ref.get("episodeIndex", 0))
        dataset_key = ref["datasetKey"]
        robot.configure_gazebo_profile("ros-pai-cube" if dataset_key == PAI_CUBE_DATASET_KEY else "default")
        actions = load_demo_actions(demo_dataset_dir(dataset_key), start_s,
                                    min(start_s + 0.1, demo_metadata(episode, dataset_key)["durationS"]), episode)
        if not actions:
            raise HTTPException(422, "Keine Gelenkposition am Referenzzeitpunkt gefunden")
        from backend.robot_workflow import reference_joint_targets
        target = reference_joint_targets(actions[0].observed_joints)
        origin = robot.sync_command_state()
        steps = max(1, math.ceil(max(abs(a - b) for a, b in zip(origin, target)) / 7.0))
        robot_stop_event.clear()
        for index in range(1, steps + 1):
            if robot_stop_event.is_set():
                raise HTTPException(409, "Startpose gestoppt")
            robot.send_action(tuple(a + (b - a) * index / steps for a, b in zip(origin, target)))
            time.sleep(0.2)
        deadline = time.monotonic() + 4
        stable_reads = 0
        while time.monotonic() < deadline:
            if max(abs(a - b) for a, b in zip(robot.current_joints(), target)) <= 1:
                stable_reads += 1
            else:
                stable_reads = 0
            if stable_reads >= 3:
                cube_reset = dataset_key == PAI_CUBE_DATASET_KEY
                if cube_reset:
                    reset_gazebo_cube()
                return {"joints": list(target), "cubeReset": cube_reset}
            time.sleep(0.1)
        raise HTTPException(422, "Gazebo erreichte die Startpose nicht")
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
    global matched_search, matched_reference_revision
    if not robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Roboter führt bereits eine Aufgabe aus")
    try:
        with search_progress_lock:
            search_progress.update(active=True, sequence=0, analysis=None)
        robot_stop_event.clear()
        with reference_lock:
            ref = reference
            revision = reference_revision
            matched_search = None
            matched_reference_revision = None
        if ref is None or ref.get("object") is None or ref.get("_mask_array") is None:
            raise HTTPException(409, "Zuerst ein segmentiertes Referenzbild übernehmen")
        if not robot.connected:
            raise HTTPException(409, "SO-101 zuerst verbinden")
        dataset_key = ref.get("datasetKey")
        if robot.mode == "gazebo":
            robot.configure_gazebo_profile("ros-pai-cube" if dataset_key == PAI_CUBE_DATASET_KEY else "default")
        robot.sync_command_state()
        prompt = ref["prompt"]
        from backend.robot_workflow import align_reference_roll_opening, find_matching_pose
        if dataset_key in {DATASET_KEY, SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY} and ref.get("demoStartS") is not None:
            start_s = float(ref["demoStartS"])
            episode = int(ref.get("episodeIndex", 0))
            actions = load_demo_actions(demo_dataset_dir(dataset_key), start_s,
                                        min(start_s + 0.1, demo_metadata(episode, dataset_key)["durationS"]), episode)
            align_reference_roll_opening(
                robot, actions[0].observed_joints,
                gazebo_gripper_degrees=False,
                should_stop=robot_stop_event.is_set,
            )
        result = find_matching_pose(robot, lambda: measure_current_visual(prompt), request.threshold,
                                    min_iou=request.min_iou, max_scale_error=request.max_scale_error,
                                    radius_m=request.radius_cm / 100, max_roll_deg=request.max_roll_deg,
                                    should_stop=robot_stop_event.is_set)
        if result.matched:
            result = replace(result, best_joints=tuple(robot.current_joints()))
            with reference_lock:
                if reference_revision != revision:
                    raise HTTPException(409, "Referenzbild wurde während der Suche geändert")
                matched_search = result
                matched_reference_revision = revision
        return {"matched": result.matched, "bestDistance": result.best.distance,
                "bestMetrics": result.best.metrics, "lastPhase": result.trials[-1].phase,
                "bestPositionM": result.best.position_m, "trials": len(result.trials),
                "trialDetails": [{"positionM": trial.position_m, "score": trial.distance,
                                  "phase": trial.phase, "rollDeg": trial.roll_deg,
                                  "metrics": trial.metrics} for trial in result.trials],
                "matchReady": result.matched}
    except HTTPException:
        raise
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        with search_progress_lock:
            search_progress["active"] = False
        robot_task_lock.release()


@app.get("/api/robot/search/progress")
def get_search_progress(since: int = 0) -> dict[str, Any]:
    with search_progress_lock:
        return {"active": search_progress["active"], "sequence": search_progress["sequence"],
                "analysis": search_progress["analysis"] if search_progress["active"] and search_progress["sequence"] > since else None}


@app.post("/api/robot/execute")
def execute_action(request: ExecuteRequest) -> dict[str, int]:
    global matched_search, matched_reference_revision
    if not robot_task_lock.acquire(blocking=False):
        raise HTTPException(409, "Roboter führt bereits eine Aufgabe aus")
    try:
        with reference_lock:
            ref = reference
            result = matched_search
            valid_match = result is not None and matched_reference_revision == reference_revision
        if not valid_match or ref is None or ref.get("datasetKey") not in {DATASET_KEY, SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY} or ref.get("demoStartS") is None:
            raise HTTPException(409, "Für die Aktionsausführung einen LeRobot-Demonstrationsframe wählen und eine passende Pose suchen")
        dataset_key = ref["datasetKey"]
        if dataset_key in {SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY} and getattr(robot, "mode", "hardware") != "gazebo":
            raise HTTPException(409, "Gazebo-Demonstration darf nur im Gazebo-Modus ausgeführt werden")
        start_s = float(ref["demoStartS"])
        episode_index = int(ref.get("episodeIndex", 0))
        if request.end_s <= start_s or request.end_s > demo_metadata(episode_index, dataset_key)["durationS"]:
            raise HTTPException(422, "Endzeit muss nach dem Referenzframe und innerhalb des Videos liegen")
        if not robot.connected:
            raise HTTPException(409, "SO-101 zuerst verbinden")
        if math.dist(robot.end_effector_position_m(), result.best.position_m) > 0.005:
            with reference_lock:
                matched_search = None
                matched_reference_revision = None
            raise HTTPException(409, "Roboter hat die gefundene Pose verlassen; erneut suchen")
        if result.best_joints is not None and max(abs(a - b) for a, b in zip(robot.current_joints(), result.best_joints)) > 2:
            with reference_lock:
                matched_search = None
                matched_reference_revision = None
            raise HTTPException(409, "Kameraausrichtung oder Gelenkzustand haben sich verändert; erneut suchen")
        def consume_match() -> None:
            global matched_search, matched_reference_revision
            with reference_lock:
                matched_search = None
                matched_reference_revision = None
        robot_stop_event.clear()
        from backend.robot_workflow import execute_demo_segment
        sent = execute_demo_segment(robot, result, demo_dataset_dir(dataset_key), start_s, request.end_s,
                                    episode_index=episode_index,
                                    settle_grip=(dataset_key == PAI_CUBE_DATASET_KEY and robot.mode == "gazebo"),
                                    should_stop=robot_stop_event.is_set,
                                    on_preflight_complete=consume_match)
        consume_match()
        return {"actionsSent": sent}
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
    global reference, reference_revision, matched_search, matched_reference_revision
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
        if dataset_key not in {DATASET_KEY, SIM_DATASET_KEY, PAI_CUBE_DATASET_KEY} or demo_start_s is None or not segment or result["object"] is None:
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
    return public(result)


def camera_mjpeg_frames():
    """Send fresh camera frames independently of segmentation and robot tasks."""
    while True:
        started = time.monotonic()
        try:
            frame = prepare_live_frame(camera.frame())
        except HTTPException:
            return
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
                    mask = sam2_tracker.seed(frame, mask)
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
                    mask = video_tracker.seed(frame, mask)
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
    """Use one formula for the displayed and searched visual distance."""
    live_fraction = live["object"]["areaPx"] / (live["width"] * live["height"])
    ref_fraction = ref["object"]["areaPx"] / (ref["width"] * ref["height"])
    scale_ratio = math.sqrt(live_fraction / ref_fraction)
    center_dx = live["object"]["centerX"] / live["width"] - ref["object"]["centerX"] / ref["width"]
    center_dy = live["object"]["centerY"] / live["height"] - ref["object"]["centerY"] / ref["height"]
    iou = None
    if ref.get("_mask_array") is not None and live.get("_mask_array") is not None:
        ref_mask = ref["_mask_array"] > 0
        live_mask = cv2.resize(live["_mask_array"], (ref_mask.shape[1], ref_mask.shape[0]),
                               interpolation=cv2.INTER_NEAREST) > 0
        union = np.count_nonzero(ref_mask | live_mask)
        iou = float(np.count_nonzero(ref_mask & live_mask) / union) if union else 0.0
    lpips = None
    distance = None
    if ref.get("_normalized_array") is not None and live.get("_normalized_array") is not None:
        lpips = lpips_distance(ref["_normalized_array"], live["_normalized_array"])
        distance = lpips + size_weight * abs(math.log(scale_ratio))
    return {
        "scaleRatio": round(scale_ratio, 3),
        "depthDirection": "zurück" if scale_ratio > 1.03 else "näher" if scale_ratio < 0.97 else "passend",
        "iou": round(iou, 4) if iou is not None else None,
        "centerDx": round(center_dx, 4),
        "centerDy": round(center_dy, 4),
        "centerDistance": round(math.hypot(center_dx, center_dy), 4),
        "lpips": lpips,
        "distance": round(distance, 4) if distance is not None else None,
    }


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


def measure_current_visual(prompt: str = "spray bottle") -> dict[str, Any]:
    """Acquire a fresh segmented camera frame for the multi-criterion search."""
    with reference_lock:
        ref = reference
    if ref is None or ref["prompt"] != prompt or ref.get("_mask_array") is None:
        raise ValueError("Zuerst ein segmentiertes Referenzbild mit demselben Objektprompt wählen")
    result = analyze_camera_frame(camera.frame(), True, prompt)
    if result.get("_mask_array") is None:
        raise ValueError("Objekt im aktuellen Kamerabild nicht segmentiert")
    metrics = comparison_metrics(ref, result)
    result["comparison"] = metrics
    with search_progress_lock:
        if search_progress["active"]:
            search_progress["sequence"] += 1
            search_progress["analysis"] = public(result)
    return metrics
