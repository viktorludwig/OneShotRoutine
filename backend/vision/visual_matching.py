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


def edge_contact(mask: np.ndarray) -> np.ndarray:
    """Share of the object's extent along each image edge (left, right, top, bottom)
    that lies on that edge, 0 where the object does not touch it."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros(4)
    height, width = mask.shape[:2]
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rows, columns = max(1, y1 - y0), max(1, x1 - x0)
    return np.array([
        np.count_nonzero(np.any(mask[y0:y1, :3], axis=1)) / rows if x0 <= 2 else 0.0,
        np.count_nonzero(np.any(mask[y0:y1, width - 3:], axis=1)) / rows if x1 >= width - 2 else 0.0,
        np.count_nonzero(np.any(mask[:3, x0:x1], axis=0)) / columns if y0 <= 2 else 0.0,
        np.count_nonzero(np.any(mask[height - 3:, x0:x1], axis=0)) / columns if y1 >= height - 2 else 0.0,
    ])


def clipped_beyond_reference(ref: ImageAnalysis, live: ImageAnalysis) -> tuple[bool, float] | None:
    """Contact with image edges that the object does not touch in the reference
    (None without both masks).

    An object cut off by an image edge in the reference frame is meant to extend
    past that edge, however much of it: in one run a grinder touching the top
    left of the reference counted as clipped at the right view, and the search
    backed away. Near that view its contact with those edges varied from 0.5 to
    1.0 of its extent, so only the other edges count."""
    if ref.get("_mask_array") is None or live.get("_mask_array") is None:
        return None
    contact = np.where(edge_contact(ref["_mask_array"] > 0) > 0, 0.0, edge_contact(live["_mask_array"] > 0))
    worst = float(contact.max())
    return worst > 0, round(worst, 3)


def _image_position(image: ImageAnalysis) -> dict[str, float | None]:
    found = image.get("object") or {}
    if found.get("centerX") is None or not image.get("width") or not image.get("height"):
        return {"imageX": None, "imageY": None}
    return {"imageX": round(found["centerX"] / image["width"] - 0.5, 4),
            "imageY": round(found["centerY"] / image["height"] - 0.5, 4)}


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


# Shape comparison: both masks are drawn centred on this canvas at this area
# (a 1:8 ellipse still fits; the outline is resolved to about 1 % of its size).
SHAPE_CANVAS_PX, SHAPE_AREA_PX = 160, 1600


def _normalized_shape(mask: np.ndarray) -> np.ndarray | None:
    """The mask moved to the canvas centre and scaled to SHAPE_AREA_PX (as 0..1 floats)."""
    moments = cv2.moments((mask > 0).astype(np.uint8), binaryImage=True)
    if moments["m00"] < 1:
        return None
    centre = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
    matrix = cv2.getRotationMatrix2D(centre, 0.0, math.sqrt(SHAPE_AREA_PX / moments["m00"]))
    matrix[:, 2] += np.array([SHAPE_CANVAS_PX / 2, SHAPE_CANVAS_PX / 2]) - np.array(centre)
    return cv2.warpAffine((mask > 0).astype(np.float32), matrix, (SHAPE_CANVAS_PX, SHAPE_CANVAS_PX),
                          flags=cv2.INTER_AREA)


def shape_alignment(ref: ImageAnalysis, live: ImageAnalysis) -> dict[str, float] | None:
    """Compare the outline of the two masks apart from position, size and turn.

    ``shapeIou``: IoU of the masks with centroids and areas made equal and the
    live mask turned to fit best; a sphere and a pear differ here, a pear and
    a turned pear do not. ``uprightShapeIou``: the same without turning.
    ``imageRotationDeg``: the turn (counter-clockwise in the image) that makes
    the live mask fit the reference; turning the camera can supply it. For
    round outlines every turn fits about equally and the two IoUs agree.
    """
    if ref.get("_mask_array") is None or live.get("_mask_array") is None:
        return None
    target, shape = _normalized_shape(ref["_mask_array"]), _normalized_shape(live["_mask_array"])
    if target is None or shape is None:
        return None
    target = target > 0.5
    centre = (SHAPE_CANVAS_PX / 2, SHAPE_CANVAS_PX / 2)

    def fit(angle: float) -> float:
        turned = cv2.warpAffine(shape, cv2.getRotationMatrix2D(centre, angle, 1.0),
                                (SHAPE_CANVAS_PX, SHAPE_CANVAS_PX), flags=cv2.INTER_LINEAR) > 0.5
        union = np.count_nonzero(turned | target)
        return float(np.count_nonzero(turned & target) / union) if union else 0.0

    # Turns beyond ±90° would mostly match an outline upside down.
    fits = {float(angle): fit(angle) for angle in range(-90, 91, 3)}
    coarse = max(fits, key=fits.get)
    fits.update({coarse + step: fit(coarse + step) for step in (-2.0, -1.0, 1.0, 2.0)})
    best = max(fits, key=fits.get)
    return {"shapeIou": round(fits[best], 4), "uprightShapeIou": round(fits[0.0], 4),
            "imageRotationDeg": round(best, 1)}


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
    clipped = clipped_beyond_reference(ref, live) or (
        bool(live.get("object", {}).get("touchesBorder", False)),
        live.get("object", {}).get("borderContactFraction", 0.0))
    center_dx, center_dy = metrics.center(ref, live)
    iou = metrics.overlap(ref, live)
    shape = shape_alignment(ref, live) or {"shapeIou": None, "uprightShapeIou": None, "imageRotationDeg": None}
    lpips = None
    distance = None
    if ref.get("_normalized_array") is not None and live.get("_normalized_array") is not None:
        lpips = metrics.perspective(ref["_normalized_array"], live["_normalized_array"])
        distance = lpips + size_weight * abs(math.log(scale_ratio))
    return {
        "scaleRatio": round(scale_ratio, 3),
        "depthDirection": "move back" if scale_ratio > 1.03 else "move closer" if scale_ratio < 0.97 else "on target",
        "iou": round(iou, 4) if iou is not None else None,
        **shape,
        "objectClipped": clipped[0],
        "borderContactFraction": clipped[1],
        "centerDx": round(center_dx, 4),
        "centerDy": round(center_dy, 4),
        "centerDistance": round(math.hypot(center_dx, center_dy), 4),
        # Where the object lies in the live image, from the image centre (fractions):
        # the search turns about it, not about the image centre.
        **_image_position(live),
        "lpips": lpips,
        "distance": round(distance, 4) if distance is not None else None,
        "referenceSize": _size(ref),
        "liveSize": _size(live),
        "resolutionMismatch": aspect_mismatch(ref, live),
    }
