"""YOLOE segmentation on a remote server (``YOLOE_URL``).

The server's ``POST /predict`` takes a multipart image ``file``, comma-separated
``prompts`` and ``conf`` and answers with
``{"prompts": [...], "detections": [{"confidence", "box", "segments": {"x": [...], "y": [...]}}]}``;
segments are the mask outline in pixel coordinates of the sent image.
"""

from __future__ import annotations

import threading
from urllib.parse import urlsplit, urlunsplit

import cv2
import httpx
import numpy as np

# Detections below this confidence are ignored (same as the local model).
YOLOE_MIN_CONFIDENCE = 0.05


class YoloeServerError(RuntimeError):
    """The YOLOE server could not be reached or answered with an error."""


def select_detection(confidences: np.ndarray, areas: np.ndarray) -> int:
    """Index of the object among several detections.

    The largest plausible one (confidence at least half of the best) is the
    object; a second, smaller blob is usually a reflection or a similar item.
    """
    plausible = np.flatnonzero(confidences >= 0.5 * float(confidences.max()))
    return int(plausible[np.argmax(areas[plausible])])


def predict_endpoint(url: str) -> str:
    """Accept ``http://host:8000`` as well as ``http://host:8000/predict``."""
    parts = urlsplit(url.strip())
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError(f"YOLOE_URL ist keine gültige HTTP-Adresse: {url!r}")
    path = parts.path.rstrip("/")
    if not path.endswith("/predict"):
        path += "/predict"
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def mask_from_detection(detection: dict, shape: tuple[int, int]) -> np.ndarray | None:
    segments = detection.get("segments") or {}
    xs, ys = segments.get("x") or [], segments.get("y") or []
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    polygon = np.round(np.column_stack((xs, ys))).astype(np.int32)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [polygon], 255)
    return mask if mask.any() else None


class RemoteSegmentation:
    """Drop-in replacement for the local ``Segmentation`` that calls the server."""

    def __init__(self, url: str, timeout_s: float = 15.0, client: httpx.Client | None = None) -> None:
        self.url = predict_endpoint(url)
        self.client = client or httpx.Client(timeout=timeout_s)
        self.lock = threading.Lock()

    @property
    def label(self) -> str:
        return f"YOLOE-Server {self.url}"

    def mask(self, bgr: np.ndarray, prompt: str) -> tuple[np.ndarray | None, float | None]:
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("Kamerabild konnte für den YOLOE-Server nicht kodiert werden")
        try:
            with self.lock:  # One request at a time, like the local model.
                response = self.client.post(
                    self.url, files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
                    data={"prompts": prompt, "conf": str(YOLOE_MIN_CONFIDENCE)})
            response.raise_for_status()
            detections = response.json().get("detections") or []
        except httpx.HTTPStatusError as exc:
            raise YoloeServerError(f"YOLOE-Server antwortete mit HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise YoloeServerError(f"YOLOE-Server unter {self.url} nicht erreichbar: {exc}") from exc
        candidates = []
        for detection in detections:
            mask = mask_from_detection(detection, bgr.shape[:2])
            if mask is not None and detection.get("confidence") is not None:
                candidates.append((float(detection["confidence"]), mask))
        if not candidates:
            return None, None
        confidences = np.array([confidence for confidence, _ in candidates])
        areas = np.array([np.count_nonzero(mask) for _, mask in candidates])
        selected = select_detection(confidences, areas)
        return candidates[selected][1], round(float(confidences[selected]), 3)
