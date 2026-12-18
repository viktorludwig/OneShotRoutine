"""YOLOE segmentation on a remote server (``YOLOE_URL``).

The server's ``POST /predict`` takes a multipart image ``file``, comma-separated
``prompts`` and ``conf`` and answers with
``{"prompts": [...], "detections": [{"confidence", "box", "segments": {"x": [...], "y": [...]}}]}``;
segments are the mask outline in pixel coordinates of the sent image.
"""

from __future__ import annotations

import threading
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import cv2
import httpx
import numpy as np

# Detections below this confidence are ignored (same as the local model).
YOLOE_MIN_CONFIDENCE = 0.05


class YoloeServerError(RuntimeError):
    """The YOLOE server could not be reached or answered with an error."""


# Without a reference, a detection below this fraction of the best confidence is
# not the object. With one, the reference decides among all detections down to
# REFERENCE_CANDIDATE_FRACTION (at most REFERENCE_CANDIDATES, by confidence): a
# glass lid at 0.25 was dropped behind an opaque object at 0.48 and the search
# followed that object for nine measurements.
PLAUSIBLE_FRACTION = 0.5
REFERENCE_CANDIDATE_FRACTION = 0.25
REFERENCE_CANDIDATES = 4


def select_detection(confidences: np.ndarray, areas: np.ndarray,
                     masks: Callable[[int], np.ndarray] | None = None,
                     prefer: Callable[[np.ndarray], float] | None = None) -> int:
    """Index of the object among several detections.

    With a reference (``prefer`` gives each candidate mask a distance to the
    reference object) the closest one is the object: a prompt can also match
    another item in view, e.g. "glass cover" a green plastic funnel next to
    the lid. Without a reference the largest plausible one is the object; a
    second, smaller blob is usually a reflection or a similar item.
    """
    best = float(confidences.max())
    if prefer is not None and masks is not None:
        candidates = [int(i) for i in np.argsort(-confidences)
                      if confidences[i] >= REFERENCE_CANDIDATE_FRACTION * best][:REFERENCE_CANDIDATES]
        if len(candidates) > 1:
            distances = [float(prefer(masks(index))) for index in candidates]
            chosen = candidates[int(np.argmin(distances))]
            from backend.robots.motion_diagnostics import record_motion
            record_motion("detection_choice", chosen=chosen,
                          candidates=[{"index": index, "confidence": round(float(confidences[index]), 3),
                                       "referenceDistance": round(distance, 3)}
                                      for index, distance in zip(candidates, distances)])
            return chosen
    plausible = np.flatnonzero(confidences >= PLAUSIBLE_FRACTION * best)
    return int(plausible[np.argmax(areas[plausible])])


def predict_endpoint(url: str) -> str:
    """Accept ``http://host:8000`` as well as ``http://host:8000/predict``."""
    parts = urlsplit(url.strip())
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError(f"YOLOE_URL is not a valid HTTP address: {url!r}")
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
    supports_visual = False  # The server only takes text.
    """Drop-in replacement for the local ``Segmentation`` that calls the server."""

    def __init__(self, url: str, timeout_s: float = 15.0, client: httpx.Client | None = None) -> None:
        self.url = predict_endpoint(url)
        self.client = client or httpx.Client(timeout=timeout_s)
        self.lock = threading.Lock()

    @property
    def label(self) -> str:
        return f"YOLOE server {self.url}"

    def mask(self, bgr: np.ndarray, prompt: str,
             prefer: Callable[[np.ndarray], float] | None = None,
             visual: Any = None) -> tuple[np.ndarray | None, float | None]:
        if visual is not None:
            raise YoloeServerError("The YOLOE server only understands text: unset YOLOE_URL to search with a drawn box")
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("Could not encode the camera image for the YOLOE server")
        try:
            with self.lock:  # One request at a time, like the local model.
                response = self.client.post(
                    self.url, files={"file": ("frame.jpg", encoded.tobytes(), "image/jpeg")},
                    data={"prompts": prompt, "conf": str(YOLOE_MIN_CONFIDENCE)})
            response.raise_for_status()
            detections = response.json().get("detections") or []
        except httpx.HTTPStatusError as exc:
            raise YoloeServerError(f"YOLOE server answered with HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise YoloeServerError(f"YOLOE server at {self.url} not reachable: {exc}") from exc
        candidates = []
        for detection in detections:
            mask = mask_from_detection(detection, bgr.shape[:2])
            if mask is not None and detection.get("confidence") is not None:
                candidates.append((float(detection["confidence"]), mask))
        if not candidates:
            return None, None
        confidences = np.array([confidence for confidence, _ in candidates])
        areas = np.array([np.count_nonzero(mask) for _, mask in candidates])
        selected = select_detection(confidences, areas, lambda index: candidates[index][1], prefer)
        return candidates[selected][1], round(float(confidences[selected]), 3)
