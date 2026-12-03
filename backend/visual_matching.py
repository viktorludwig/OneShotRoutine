"""Image measurements shared by the live display and pose search.

The search consumes the public metric names returned here. To try another
overlap, centroid, scale, or perspective metric, supply a different provider
for that component without changing the search or HTTP response format.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np


ImageAnalysis = dict[str, Any]


ASPECT_TOLERANCE = 0.02


def aspect_mismatch(ref: ImageAnalysis, live: ImageAnalysis) -> bool:
    """True when the two images have different aspect ratios.

    A camera mode with another aspect ratio (e.g. 1280×720 live versus a
    640×480 training video) usually has another field of view. Apparent size,
    centroid and mask overlap are then systematically distorted.
    """
    if not all(image.get(key) for image in (ref, live) for key in ("width", "height")):
        return False  # Size unknown (e.g. a custom metric provider): nothing to compare.
    ref_aspect = ref["width"] / ref["height"]
    live_aspect = live["width"] / live["height"]
    return abs(live_aspect / ref_aspect - 1) > ASPECT_TOLERANCE


def _size(image: ImageAnalysis) -> str | None:
    return f"{image['width']}×{image['height']}" if image.get("width") and image.get("height") else None


def apparent_scale(ref: ImageAnalysis, live: ImageAnalysis) -> float:
    """Ratio of apparent linear sizes, normalized for image resolution."""
    ref_fraction = ref["object"]["areaPx"] / (ref["width"] * ref["height"])
    live_fraction = live["object"]["areaPx"] / (live["width"] * live["height"])
    return math.sqrt(live_fraction / ref_fraction)


def centroid_offset(ref: ImageAnalysis, live: ImageAnalysis) -> tuple[float, float]:
    """Signed image offset in fractions of width and height."""
    return (
        live["object"]["centerX"] / live["width"] - ref["object"]["centerX"] / ref["width"],
        live["object"]["centerY"] / live["height"] - ref["object"]["centerY"] / ref["height"],
    )


def mask_overlap(ref: ImageAnalysis, live: ImageAnalysis) -> float | None:
    """IoU after aligning the live mask to the reference image resolution."""
    if ref.get("_mask_array") is None or live.get("_mask_array") is None:
        return None
    ref_mask = ref["_mask_array"] > 0
    live_mask = cv2.resize(live["_mask_array"], (ref_mask.shape[1], ref_mask.shape[0]),
                           interpolation=cv2.INTER_NEAREST) > 0
    union = np.count_nonzero(ref_mask | live_mask)
    return float(np.count_nonzero(ref_mask & live_mask) / union) if union else 0.0


@dataclass(frozen=True)
class MetricProviders:
    """Replace one image metric at a time while keeping the output contract."""

    scale: Callable[[ImageAnalysis, ImageAnalysis], float]
    center: Callable[[ImageAnalysis, ImageAnalysis], tuple[float, float]]
    overlap: Callable[[ImageAnalysis, ImageAnalysis], float | None]
    perspective: Callable[[np.ndarray, np.ndarray], float]


def compare_images(
    ref: ImageAnalysis,
    live: ImageAnalysis,
    perspective_distance: Callable[[np.ndarray, np.ndarray], float],
    *,
    size_weight: float = 0.2,
    providers: MetricProviders | None = None,
) -> dict[str, Any]:
    """Compute the stable metric payload used by the UI and search.

    `distance` is the display's combined LPIPS/size diagnostic. Pose search
    has separate scores for XYZ, radial, and roll moves.
    """
    metrics = providers or MetricProviders(apparent_scale, centroid_offset, mask_overlap,
                                           perspective_distance)
    scale_ratio = metrics.scale(ref, live)
    center_dx, center_dy = metrics.center(ref, live)
    iou = metrics.overlap(ref, live)
    lpips = None
    distance = None
    if ref.get("_normalized_array") is not None and live.get("_normalized_array") is not None:
        lpips = metrics.perspective(ref["_normalized_array"], live["_normalized_array"])
        distance = lpips + size_weight * abs(math.log(scale_ratio))
    return {
        "scaleRatio": round(scale_ratio, 3),
        "depthDirection": "zurück" if scale_ratio > 1.03 else "näher" if scale_ratio < 0.97 else "passend",
        "iou": round(iou, 4) if iou is not None else None,
        "objectClipped": bool(live.get("object", {}).get("touchesBorder", False)),
        "borderContactFraction": live.get("object", {}).get("borderContactFraction", 0.0),
        "centerDx": round(center_dx, 4),
        "centerDy": round(center_dy, 4),
        "centerDistance": round(math.hypot(center_dx, center_dy), 4),
        "lpips": lpips,
        "distance": round(distance, 4) if distance is not None else None,
        "referenceSize": _size(ref),
        "liveSize": _size(live),
        "resolutionMismatch": aspect_mismatch(ref, live),
    }
