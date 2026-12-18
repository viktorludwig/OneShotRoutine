"""Segment a frame, encode images for the UI and compare live and reference objects."""

from __future__ import annotations

import base64
import math
import threading
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from fastapi import HTTPException

from backend import state
from backend.config import PAI_CUBE_DATASET_KEY
from backend.vision.segmentation import (
    VisualPrompt, box_overlap, gazebo_spray_mask, largest_component, visual_prompt,
)
from backend.vision.visual_matching import compare_images

lpips_model: Any = None
lpips_device = "cpu"
lpips_lock = threading.Lock()


def encode_jpeg(bgr: np.ndarray) -> str:
    ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(500, "Could not encode the image")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


# Mask colours (BGR fill, BGR outline) by where the mask came from, so the app
# shows whether YOLOE found the object or SAM 2 filled in a YOLOE miss.
MASK_COLORS = {
    "yoloe": ((80, 210, 100), (50, 235, 130)),   # green
    "sam2": ((40, 150, 255), (20, 120, 255)),    # orange
    "gazebo": ((230, 170, 60), (255, 190, 40)),  # blue (the Gazebo object itself is red)
}


def mask_kind(source: str | None) -> str:
    """Map a segmentation source label to its mask colour key."""
    text = (source or "").lower()
    return "gazebo" if "gazebo" in text else "sam2" if "sam" in text else "yoloe"


def encode_mask_overlay(mask: np.ndarray, kind: str = "yoloe") -> str:
    fill, outline = MASK_COLORS[kind]
    overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
    overlay[mask > 0] = (*fill, 105)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (*outline, 230), 2)
    ok, data = cv2.imencode(".png", overlay)
    if not ok:
        raise HTTPException(500, "Could not encode the mask")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def prepare_live_frame(frame: np.ndarray) -> np.ndarray:
    """Apply the same wrist resize used when the ROS PAI episode was recorded."""
    with state.reference_lock:
        use_pai_resize = state.reference is not None and state.reference.get("datasetKey") == PAI_CUBE_DATASET_KEY
    if use_pai_resize and state.camera.source == "gazebo":
        return cv2.resize(frame, (480, 480), interpolation=cv2.INTER_AREA)
    return frame


# A mask for a drawn box must cover about the same area as the box (IoU of the boxes).
MIN_BOX_OVERLAP = 0.4


def analyze_camera_frame(frame: np.ndarray, enabled: bool, prompt: str,
                         reference: dict[str, Any] | None = None) -> dict[str, Any]:
    """``reference``: if YOLOE finds several objects, take the one most like it."""
    frame = prepare_live_frame(frame)
    if enabled and state.camera.source == "gazebo":
        return analyze(frame, True, prompt, gazebo_spray_mask(frame), None, "Gazebo · red mask")
    if not enabled:
        return analyze(frame, False, prompt)
    return analyze(frame, True, prompt, prefer=reference_preference(frame, reference, prompt),
                   visual=reference_visual(reference, prompt))


def reference_visual(reference: dict[str, Any] | None, prompt: str) -> VisualPrompt | None:
    """The drawn box of the reference, if it was selected with one instead of a text."""
    if reference is None or reference.get("prompt") != prompt:
        return None
    return reference.get("_visual")


def analyze_box(frame: np.ndarray, box: Sequence[float], prompt: str, drawn: bool = True) -> dict[str, Any]:
    """Segment the object in a drawn box of a reference frame; ``prompt`` is only its name.

    Raises ValueError if the box is unusable or YOLOE marks something else.
    The result carries ``promptBox`` and the ``_visual`` to find the object again.
    """
    visual = visual_prompt(frame, box, drawn)
    result = analyze(frame, True, prompt, visual=visual, prefer=lambda mask: 1 - box_overlap(mask, visual.box))
    if result["object"] is None:
        raise ValueError("YOLOE cannot recognise the object in the box: draw it closer around the object "
                         "or choose a frame that shows it more clearly")
    if box_overlap(result["_mask_array"], visual.box) < MIN_BOX_OVERLAP:
        raise ValueError("YOLOE marked something other than the object in the box: draw it closer around the object "
                         "or choose a frame that shows it more clearly")
    result["promptBox"] = list(visual.box) if drawn else None
    if drawn:
        result["image"] = encode_jpeg(drawn_box_image(frame, result["_mask_array"], visual.box))
    result["embedding"] = True
    result["_visual"] = visual
    return result


def drawn_box_image(frame: np.ndarray, mask: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """The frame with the box exactly as the user drew it and YOLOE's mask inside.

    The usual rectangle encloses the mask. After drawing a box it looked as if
    that box had shrunk, as a mask rarely fills it."""
    fill, outline = MASK_COLORS["yoloe"]
    image = frame.copy()
    tint = np.full_like(frame, fill)
    image[mask > 0] = cv2.addWeighted(frame, 0.68, tint, 0.32, 0)[mask > 0]
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image, contours, -1, outline, 1)
    x0, y0, x1, y1 = (int(round(value)) for value in box)
    cv2.rectangle(image, (x0, y0), (x1, y1), outline, 2)
    return image


def object_box(found: dict[str, Any]) -> list[float]:
    return [found["x"], found["y"], found["x"] + found["width"], found["y"] + found["height"]]


def analyze_reference(frame: np.ndarray, prompt: str) -> dict[str, Any]:
    """Segment a reference frame by text, then look for that very object.

    A text only just fits many objects ("spray bottle" reached 0.05-0.17 on
    bottle1), so it drops out or jumps to other items in later frames. The
    embedding of the object it found stayed at 0.84-0.99 with the same mask. The
    text is kept only if the server or the object does not allow an embedding.
    """
    found = analyze(frame, True, prompt)
    if found["object"] is None or not getattr(state.segmenter, "supports_visual", False):
        return found
    try:
        result = analyze_box(frame, object_box(found["object"]), prompt, drawn=False)
    except ValueError:
        return found
    result["textConfidence"] = found["object"]["confidence"]
    return result


def analyze(
    frame: np.ndarray,
    enabled: bool,
    prompt: str = "spray bottle",
    mask_override: np.ndarray | None = None,
    confidence_override: float | None = None,
    source: str = "YOLOE",
    prefer: Callable[[np.ndarray], float] | None = None,
    visual: VisualPrompt | None = None,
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
        "maskKind": None,
        # Set by analyze_box(); None here so that a new text replaces an earlier box.
        "promptBox": None,
        "embedding": False,
        "textConfidence": None,
        "_visual": None,
    }
    if not enabled:
        return result

    if source == "YOLOE":
        # Only pass options that are set: other segmenters (and test doubles) take (frame, prompt).
        options = {key: value for key, value in (("prefer", prefer), ("visual", visual)) if value is not None}
        mask, confidence = state.segmenter.mask(frame, prompt, **options)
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
    kind = mask_kind(source)
    fill, outline = MASK_COLORS[kind]
    overlay = frame.copy()
    tint = np.zeros_like(frame)
    tint[:, :] = fill
    overlay[mask > 0] = cv2.addWeighted(frame, 0.68, tint, 0.32, 0)[mask > 0]
    cv2.rectangle(overlay, (x0, y0), (x1, y1), outline, 2)
    result["image"] = encode_jpeg(overlay)
    result["maskOverlay"] = encode_mask_overlay(mask, kind)
    result["maskKind"] = kind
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

    canvas = normalized_object(frame, mask)
    result["normalized"] = encode_jpeg(canvas)
    result["_normalized_array"] = canvas
    return result


def normalized_object(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Object on white, scaled to a fixed size: the image LPIPS compares.

    Isotropic scaling removes size while retaining contour, texture and viewpoint.
    """
    ys, xs = np.where(mask > 0)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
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
    return canvas


def reference_preference(frame: np.ndarray, reference: dict[str, Any] | None,
                         prompt: str) -> Callable[[np.ndarray], float] | None:
    """Distance of a candidate mask to the reference object (LPIPS of the normalized images).

    Used when YOLOE finds several plausible objects for the prompt: the one
    that looks most like the reference object is taken.
    """
    if reference is None or reference.get("prompt") != prompt or reference.get("_normalized_array") is None:
        return None
    ref_object = reference["_normalized_array"]

    def distance(mask: np.ndarray) -> float:
        mask = largest_component(mask)
        if not np.any(mask):
            return math.inf
        return lpips_distance(ref_object, normalized_object(frame, mask))

    return distance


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


def add_comparison(result: dict[str, Any], prompt: str) -> None:
    with state.reference_lock:
        ref = state.reference
    result["comparison"] = None
    if ref and ref["prompt"] == prompt and ref["object"] and result["object"]:
        result["comparison"] = comparison_metrics(ref, result)


def comparison_metrics(ref: dict[str, Any], live: dict[str, Any], size_weight: float = 0.2) -> dict[str, Any]:
    """Keep live display and pose search on the same metric implementation."""
    return compare_images(ref, live, lpips_distance, size_weight=size_weight)
