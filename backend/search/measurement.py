"""Visual measurement during the pose search: several frames per pose, SAM 2 fallback, YOLOE miss counter."""

from __future__ import annotations

import functools
import math
import threading
from typing import Any, Callable

import numpy as np

from backend.errors import MotionStopped, NotSegmentedError
from backend import state
from backend.config import CACHE_DIR, SAM2_FALLBACK
from backend.robots.motion_diagnostics import record_motion
from backend.vision.analysis import (
    analyze,
    analyze_camera_frame,
    comparison_metrics,
    prepare_live_frame,
    public,
)
from backend.vision.sam2_tracking import Sam2Tracker
from backend.vision.segmentation import largest_component


def yoloe_warning() -> dict[str, Any]:
    return {"yoloeMissStreak": yoloe_misses["streak"], "yoloeMissStreakMax": yoloe_misses["max"],
            "yoloeConfidence": yoloe_misses["confidence"], "yoloeMissWarningFrames": YOLOE_MISS_WARNING_FRAMES}


SEARCH_MEASUREMENT_SAMPLES = 3
# A quick measurement stops after one confident YOLOE frame whose object is at
# least this far (fraction of the image) from its reference location: single
# frames only vary by a few percent, which does not matter that far out.
QUICK_MEASUREMENT_MIN_OFFSET = 0.06
QUICK_MEASUREMENT_MIN_CONFIDENCE = 0.5


def far_from_reference(frame_result: dict[str, Any], metrics: dict[str, Any]) -> bool:
    confidence = (frame_result.get("object") or {}).get("confidence")
    return (confidence is not None and confidence >= QUICK_MEASUREMENT_MIN_CONFIDENCE
            and math.hypot(metrics["centerDx"], metrics["centerDy"]) > QUICK_MEASUREMENT_MIN_OFFSET)


MEDIAN_METRICS = ("scaleRatio", "iou", "centerDx", "centerDy", "centerDistance", "lpips", "distance",
                  "borderContactFraction", "shapeIou", "uprightShapeIou", "imageRotationDeg",
                  "imageX", "imageY")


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
    combined["depthDirection"] = ("move back" if combined["scaleRatio"] > 1.03 else
                                  "move closer" if combined["scaleRatio"] < 0.97 else "on target")
    combined["samples"] = len(samples)
    return combined


# At most this many frames per search measurement may come from SAM 2 (~1 s each).
SEARCH_TRACKED_FRAMES = 2
search_tracker = Sam2Tracker(CACHE_DIR / "sam2.1_hiera_tiny.pt")
search_memory: dict[str, Any] = {}  # Last frame/mask YOLOE segmented (search or live view).
# Search and live view share the camera, YOLOE and the SAM 2 fallback; one measurement at a time.
measure_lock = threading.RLock()
# Consecutive frames without a YOLOE detection from which the UI warns (two failed measurements).
YOLOE_MISS_WARNING_FRAMES = 6
yoloe_misses = {"streak": 0, "max": 0, "confidence": None}


def reset_search_memory() -> None:
    with measure_lock:
        search_memory.clear()
        search_tracker.reset()
    yoloe_misses.update(streak=0, max=0, confidence=None)


def note_yoloe_frame(detected: bool, confidence: float | None = None) -> None:
    """Count frames in a row in which YOLOE found nothing (SAM 2 may still have
    filled in). A long streak usually means the prompt does not fit: in one run
    "spray" instead of "spray bottle" gave confidences of only 0.05-0.13."""
    if detected:
        yoloe_misses.update(streak=0, confidence=confidence)
    else:
        yoloe_misses["streak"] += 1
        yoloe_misses["max"] = max(yoloe_misses["max"], yoloe_misses["streak"])


def remember_search_mask(frame: np.ndarray, mask: np.ndarray, prompt: str) -> None:
    search_memory.update(frame=prepare_live_frame(frame).copy(), mask=mask.copy(), prompt=prompt, seeded=False)


@functools.cache
def sam2_fallback_enabled() -> bool:
    """Whether SAM 2 may stand in for YOLOE misses (see SAM2_FALLBACK in backend.config)."""
    if SAM2_FALLBACK in {"on", "1", "true", "yes"}:
        return True
    if SAM2_FALLBACK in {"off", "0", "false", "no"}:
        return False
    import torch

    return bool(torch.backends.mps.is_available() or torch.cuda.is_available())


def track_search_mask(frame: np.ndarray, prompt: str) -> dict[str, Any] | None:
    """Follow the last YOLOE mask of this search into ``frame`` with SAM 2.

    Seeded from the last frame YOLOE segmented; further misses keep tracking
    from there. A mask that is empty or changed size by more than 3x is
    rejected as a lost track.
    """
    if not sam2_fallback_enabled():
        return None
    if state.camera.source == "gazebo" or search_memory.get("prompt") != prompt or search_memory.get("mask") is None:
        return None
    frame = prepare_live_frame(frame)
    try:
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
        record_motion("search_tracking_failed", error="SAM 2 mask empty or implausible size",
                      areaPx=area, previousAreaPx=previous)
        search_memory["seeded"] = False
        return None
    return analyze(frame, True, prompt, mask, None, "SAM 2.1 (YOLOE miss)")


# The stop button (or a client such as RoboCrew) ended the search during a measurement.
SearchStopped = MotionStopped


class ViewMeasurement:
    """What one measurement saw: the frame to show, its metrics and frame counts."""

    def __init__(self) -> None:
        self.result: dict[str, Any] | None = None  # Frame shown to the user (median size, or unsegmented).
        self.metrics: dict[str, Any] | None = None  # Median comparison; None without reference or mask.
        self.frames = 0
        self.segmented = 0
        self.tracked = 0
        self.confidences: list[float] = []
        self.kinds: list[str | None] = []  # Mask source per segmented frame ("yoloe", "sam2", "gazebo").


def measure_view(prompt: str,
                 ref: dict[str, Any] | None,
                 samples: int = SEARCH_MEASUREMENT_SAMPLES,
                 should_stop: Callable[[], bool] | None = None,
                 quick: bool = False,
                 count_misses: bool = False) -> ViewMeasurement:
    """Segment fresh camera frames exactly as the pose search does.

    Used by the search and by the live view, so the app shows what the robot
    measures: YOLOE on every frame, SAM 2 only for YOLOE misses, median of the
    frames. Without ``ref`` only the segmentation runs (no metrics).
    """
    with measure_lock:
        view = _measure_view(prompt, ref, samples, should_stop, quick, count_misses)
    if view.result is not None:
        # Shown next to the image: how many frames of this measurement YOLOE or SAM 2 segmented.
        view.result["maskKinds"] = {kind: view.kinds.count(kind) for kind in dict.fromkeys(view.kinds) if kind}
        view.result["segmentedFrames"] = f"{view.segmented}/{view.frames}"
    return view


def _measure_view(prompt: str, ref: dict[str, Any] | None, samples: int,
                  should_stop: Callable[[], bool] | None, quick: bool, count_misses: bool) -> ViewMeasurement:
    view = ViewMeasurement()
    measured: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    unsegmented: dict[str, Any] | None = None
    # Adaptive sampling: 3 frames normally; if the detector flickers (in one run
    # 64 of 90 measurements failed, sometimes 0.5 s after a success at the
    # same pose), take up to 3 more frames before reporting "not segmented".
    # A failed measurement makes the servo return to its best view, which
    # looked like the arm wrongly backing away from the object.
    while view.frames < max(1, samples) or (samples > 1 and len(measured) < 2 and view.frames < 2 * samples):
        if should_stop is not None and should_stop():
            raise SearchStopped("Search stopped")
        view.frames += 1
        raw = state.camera.frame()
        # Several YOLOE objects for the prompt: take the one that looks most like the reference.
        frame_result = analyze_camera_frame(raw, True, prompt, ref)
        if count_misses:
            note_yoloe_frame(frame_result.get("_mask_array") is not None,
                             (frame_result.get("object") or {}).get("confidence"))
        if frame_result.get("_mask_array") is None:
            # YOLOE missed it (confidence was only 0.055-0.13 in one run):
            # let SAM 2 follow the last good mask into this frame instead.
            tracked = track_search_mask(raw, prompt) if view.tracked < SEARCH_TRACKED_FRAMES else None
            if tracked is None:
                unsegmented = frame_result
                continue
            view.tracked += 1
            frame_result = tracked
        else:
            remember_search_mask(raw, frame_result["_mask_array"], prompt)
        if (frame_result.get("object") or {}).get("confidence") is not None:
            view.confidences.append(float(frame_result["object"]["confidence"]))
        frame_metrics = comparison_metrics(ref, frame_result) if ref is not None else None
        if frame_metrics is not None and frame_metrics["resolutionMismatch"]:
            # Different aspect ratios mean different fields of view; the search
            # would converge at a systematically wrong distance.
            raise RuntimeError(f"Camera image {frame_metrics['liveSize']} and reference {frame_metrics['referenceSize']} have "
                               "different aspect ratios; set the camera to the resolution of the training video")
        measured.append((frame_result, frame_metrics))
        if (quick and frame_metrics is not None and len(measured) == 1 and not view.tracked
                and far_from_reference(frame_result, frame_metrics)):
            samples = 1  # Ends the loop: no further frames needed.
            break
    view.segmented = len(measured)
    view.kinds = [frame.get("maskKind") for frame, _ in measured]
    # Lost masks are tolerated; at least two frames (one when sampling once) must segment.
    if not measured or len(measured) < min(2, max(1, samples)):
        view.result = unsegmented if unsegmented is not None else (measured[-1][0] if measured else None)
        if view.result is not None:
            view.result["comparison"] = None
        return view
    if ref is None:
        view.result = measured[len(measured) // 2][0]
        view.result["comparison"] = None
        return view
    metrics = median_metrics([item[1] for item in measured])
    metrics["segmentedFrames"] = f"{len(measured)}/{view.frames}"
    if view.tracked:
        metrics["sam2TrackedFrames"] = view.tracked
    if view.confidences:
        metrics["detectionConfidence"] = round(float(np.median(view.confidences)), 3)
    # Show the frame closest to the median size so image and numbers agree.
    view.result = min(measured, key=lambda item: abs(item[1]["scaleRatio"] - metrics["scaleRatio"]))[0]
    view.result["comparison"] = metrics
    view.metrics = metrics
    return view


def measure_current_visual(prompt: str = "spray bottle",
                           samples: int = SEARCH_MEASUREMENT_SAMPLES,
                           should_stop: Callable[[], bool] | None = None,
                           quick: bool = False) -> dict[str, Any]:
    """Acquire fresh segmented camera frames and return their median metrics.

    ``quick``: one confident frame is enough while the object is still far
    from its reference location (see ``far_from_reference``).

    ``should_stop`` is checked before every frame: one frame with SAM 2 tracking
    took 16 s on the Raspberry Pi CPU, so a stop otherwise waited for the whole
    measurement (once RoboCrew gave up after 30 s and lost the arm).
    """
    with state.reference_lock:
        ref = state.reference
    if ref is None or ref["prompt"] != prompt or ref.get("_mask_array") is None:
        raise ValueError("Select a segmented reference image with the same object prompt first")
    view = measure_view(prompt, ref, samples, should_stop, quick, count_misses=True)
    if view.metrics is None:
        record_motion("search_measurement_failed", reason="Object not segmented",
                      segmentedFrames=view.segmented, frames=view.frames)
        if view.result is not None:
            # Show the frame without a mask, so the user sees what the camera saw.
            publish_search_frame(view.result)
        raise NotSegmentedError("Object not segmented in the current camera image")
    metrics, result = view.metrics, view.result
    if state.robot.connected:
        state_reader = getattr(state.robot, "motion_state", None)
        if callable(state_reader):
            try:
                motion_state = state_reader()
            except (RuntimeError, ValueError):
                motion_state = None
        else:
            motion_state = None
        record_motion("search_measurement", metrics=metrics, motionState=motion_state)
    publish_search_frame(result)
    return metrics


def publish_search_frame(result: dict[str, Any]) -> None:
    """Hand the measured frame to the app (search progress and live view)."""
    with state.search_progress_lock:
        if state.search_progress["active"]:
            state.search_progress["sequence"] += 1
            state.search_progress["analysis"] = public(result)
