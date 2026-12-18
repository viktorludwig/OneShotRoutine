"""Object masks: local YOLOE model and the red-colour mask for the Gazebo spray."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from backend.config import CACHE_DIR, YOLOE_MODEL
from backend.vision.yoloe_remote import YOLOE_MIN_CONFIDENCE, select_detection


MIN_BOX_PX = 12


@dataclass(eq=False)
class VisualPrompt:
    """An object shown to YOLOE as a box in an image instead of described in words.

    YOLOE turns the box into an embedding (512 numbers), which takes the place
    of the text embedding. It is computed on first use and only fits the model
    that made it, so packages store the image and the box, not the embedding.
    """

    frame: np.ndarray
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels of ``frame``
    # Drawn by the user, e.g. around a transparent lid: use the filled outline of the
    # mask. False: the box surrounds what a text found; its mask is used as it is.
    drawn: bool = True
    embedding: Any = field(default=None, repr=False)


def visual_prompt(frame: np.ndarray, box: Sequence[float], drawn: bool = True) -> VisualPrompt:
    """Check and clip a box; raises ValueError if it cannot show an object."""
    if len(box) != 4 or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in box):
        raise ValueError("The box needs four numbers: x0, y0, x1, y1")
    height, width = frame.shape[:2]
    x0, x1 = sorted(min(max(float(v), 0.0), float(width)) for v in (box[0], box[2]))
    y0, y1 = sorted(min(max(float(v), 0.0), float(height)) for v in (box[1], box[3]))
    if x1 - x0 < MIN_BOX_PX or y1 - y0 < MIN_BOX_PX:
        raise ValueError(f"The box is too small: draw at least {MIN_BOX_PX}×{MIN_BOX_PX} pixels around the object")
    return VisualPrompt(frame, (round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)), drawn)


class Segmentation:
    """YOLOE on this machine; used when ``YOLOE_URL`` is not set."""

    label = f"YOLOE local ({YOLOE_MODEL})"
    supports_visual = True

    def __init__(self) -> None:
        self.model: Any = None
        # What the model currently looks for: a text or a VisualPrompt.
        self.prompt: str | VisualPrompt | None = None
        self.lock = threading.Lock()

    def mask(self, bgr: np.ndarray, prompt: str,
             prefer: Callable[[np.ndarray], float] | None = None,
             visual: VisualPrompt | None = None) -> tuple[np.ndarray | None, float | None]:
        """Mask of the object described by ``prompt`` or, if given, shown by ``visual``."""
        from ultralytics import YOLOE
        from ultralytics.utils import SETTINGS
        from ultralytics.utils.downloads import attempt_download_asset

        with self.lock:
            # Keep both model assets and Ultralytics settings within the project.
            if SETTINGS["weights_dir"] != str(CACHE_DIR):
                SETTINGS["weights_dir"] = str(CACHE_DIR)
            if self.model is None:
                weights = attempt_download_asset(CACHE_DIR / f"{YOLOE_MODEL}.pt")
                self.model = YOLOE(weights)
            if visual is not None:
                if self.prompt is not visual:
                    self.prompt = None  # Stays unset if the embedding fails.
                    self._look_for(visual)
                    self.prompt = visual
            elif self.prompt != prompt:
                attempt_download_asset(CACHE_DIR / "mobileclip2_b.ts")
                self.model.set_classes([prompt])
                self.prompt = prompt
            result = self.model.predict(
                bgr, imgsz=640, conf=YOLOE_MIN_CONFIDENCE, retina_masks=True, verbose=False
            )[0]
        if result.masks is None or not len(result.boxes):
            return None, None

        def binary(index: int) -> np.ndarray:
            mask = result.masks.data[index].cpu().numpy()
            if mask.shape != bgr.shape[:2]:
                mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]))
            mask = (mask > 0.5).astype(np.uint8) * 255
            return filled_outline(mask) if visual is not None and visual.drawn else mask

        # Several detections: the one closest to the reference, else the largest plausible one.
        selected = select_detection(result.boxes.conf.cpu().numpy(),
                                    result.masks.data.flatten(1).sum(1).cpu().numpy(), binary, prefer)
        return binary(selected), round(float(result.boxes.conf[selected]), 3)

    def _look_for(self, visual: VisualPrompt) -> None:
        if visual.embedding is None:
            from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

            # With refer_image, predict() stores the embedding as the model's only class.
            self.model.predict(visual.frame, refer_image=visual.frame, predictor=YOLOEVPSegPredictor, imgsz=640,
                               visual_prompts={"bboxes": np.array([visual.box], np.float32), "cls": np.array([0])},
                               conf=YOLOE_MIN_CONFIDENCE, verbose=False)
            visual.embedding = self.model.model.pe.clone()
        else:
            self.model.set_classes(["object0"], visual.embedding)


def filled_outline(mask: np.ndarray) -> np.ndarray:
    """Convex outline around the parts of a mask, filled.

    Of a transparent object YOLOE marks rim and lettering plus a changing share
    of the see-through area: for a glass lid the area varied between 5400 and
    9100 px at nearly the same view, its convex outline only between 12600 and
    14100 px. The search reads the distance from this area. Blobs below 10 % of
    the largest one are dropped, they would stretch the outline.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask
    areas = stats[:, cv2.CC_STAT_AREA]
    parts = [i for i in range(1, count) if areas[i] >= 0.1 * areas[1:].max()]
    outline = np.zeros(mask.shape[:2], np.uint8)
    points = cv2.findNonZero(np.isin(labels, parts).astype(np.uint8))
    cv2.fillConvexPoly(outline, cv2.convexHull(points), 255)
    return outline


def box_overlap(mask: np.ndarray, box: Sequence[float]) -> float:
    """IoU of the bounding box of ``mask`` with ``box``."""
    ys, xs = np.where(mask > 0)
    if not len(xs):
        return 0.0
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    shared = max(0.0, min(x1, box[2]) - max(x0, box[0])) * max(0.0, min(y1, box[3]) - max(y0, box[1]))
    return float(shared / ((x1 - x0) * (y1 - y0) + (box[2] - box[0]) * (box[3] - box[1]) - shared))


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected blob of a mask.

    With two blobs the centroid lay between them and the IoU stayed near
    zero, so the search could not converge.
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
