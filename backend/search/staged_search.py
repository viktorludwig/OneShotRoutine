"""Three-stage view search: focus, perspective, depth — repeated until all match.

1. **Focus** (centroid, visibility): visual servoing moves the object to its
   location in the reference frame. While it touches the image edge, every
   step also backs away along the viewing axis.
2. **Perspective** (LPIPS, mask shape): the camera orbits up/down around the
   object (elevation about the horizontal axis through it). A pattern search
   keeps moves that improve the view and undoes the others, halving the step
   when no direction helps. The wrist is not rolled to improve LPIPS: it turns
   only by the image rotation measured between the masks ("turn"), when
   position and shape already fit but the overlap does not. A horizontal orbit is not
   possible: with five joints the viewing axis always lies in the vertical
   plane through the base, so the horizontal viewing angle follows from the
   object's position and is already set while focusing (the arm turns about
   its base to centre the object).
3. **Depth** (size, IoU): visual servoing along the viewing axis to the
   reference size, keeping the object at its image location.

With known camera image directions (the real arm) stages 1 and 3 run together
("approach"): the steps that centre the object also close in on it as soon as
it is roughly centred. A separate depth stage then only follows if needed.

After a cycle, all criteria are checked again; only violated stages run in the
next cycle. An acceptable view is confirmed right after the step that found it
(one servo run or one perspective move) and then ends the search. It also ends
when the best view has not improved for a while or the measurement/time budget
is used up. Without a match the arm returns to the best measured view (exact joint pose).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from backend.robots.so101.constants import SAME_POSE_DEG
from backend.errors import MotionStopped, NotSegmentedError, RollLimitError
from backend.search.result import SearchResult, Trial
from backend.search.visual_servo import (
    APPROACH_DISTANCE_RANGE_M,
    PRIOR_APPROACH_DISTANCE_M,
    PRIOR_IMAGE_GAINS,
    PRIOR_REFERENCE_DISTANCE_M,
    ServoModel,
    is_motion_limit,
    servo_to_reference,
    visible,
)

# Object not recognised at the reference pose: look from up to 10 cm further back.
RETREAT_MAX_M = 0.10
RETREAT_STEP_M = 0.02
# Joints within this of the last measured pose: the arm has not moved since.
SAME_POSE_DEG = 0.2
# A view counts as better than another only by more than this overall score
# (the same margin that counts as an improvement of the best view).
SCORE_MARGIN = 0.02
# Smallest wrist turn worth making: the image rotation is resolved to 1°.
MIN_TURN_DEG = 1.0


class SearchMatched(Exception):
    """An acceptable view was confirmed; the arm stands there."""


class SearchStalled(Exception):
    """The best view has not improved for ``max_without_improvement`` measurements."""


class SearchBudgetExhausted(Exception):
    """The measurement or time budget is used up."""


@dataclass(frozen=True)
class SearchLimits:
    radius_m: float = 0.15
    max_measurements: int = 60
    max_time_s: float = 360.0
    orbit_deg: float = 30.0
    roll_deg: float = 45.0
    max_cycles: int = 8
    # One full perspective pattern takes up to 12 views plus re-centring. In the
    # logged searches the longest pause before a match was 14.
    max_without_improvement: int = 18


@dataclass
class SearchRobot:
    """Motion primitives the staged search needs (all positions in the base frame)."""

    position: Callable[[], tuple[float, float, float]]
    joints: Callable[[], tuple[float, ...]]
    move_to: Callable[[tuple[float, float, float]], None]
    move_to_view: Callable[[tuple[float, float, float], tuple[float, float, float]], object]
    move_to_joints: Callable[[tuple[float, ...]], object]
    set_roll: Callable[[float], None]
    camera_axis: Callable[[], tuple[float, float, float]]
    lock_orientation: Callable[[], None]
    # XY of the vertical shoulder-pan axis; sideways servo fallbacks turn about it.
    pan_axis: Callable[[], tuple[float, float]] | None = None
    # Directions "right" and "down" of the camera image; without them the servo probes.
    image_axes: Callable[[], tuple] | None = None


def _rotation(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle_rad) * skew + (1 - math.cos(angle_rad)) * skew @ skew


def staged_search(
    robot: SearchRobot,
    measure: Callable[[], dict],
    *,
    lpips_threshold: float,
    min_iou: float,
    max_scale_error: float,
    center_tolerance: float = 0.03,
    limits: SearchLimits = SearchLimits(),
    model: ServoModel | None = None,
    should_stop: Callable[[], bool] | None = None,
    log: Callable[..., None] | None = None,
    measure_quick: Callable[[], dict] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> SearchResult:
    """``measure_quick`` may use fewer frames while the object is far off.

    The final confirmation always uses ``measure``.
    """
    model = model if model is not None else ServoModel()
    origin = np.asarray(robot.position(), dtype=float)
    started = clock()
    trials: list[Trial] = []
    trial_joints: list[tuple[float, ...]] = []
    note = log or (lambda *_args, **_kwargs: None)
    best_score, improved_at = math.inf, 0  # Best trial so far and after how many measurements.
    confirmed_until = 0  # Trials before this one were checked for a match.
    rejected: set[int] = set()  # Trials that looked like a match but did not repeat.

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise MotionStopped("Pose search stopped")

    def budget_left() -> bool:
        return len(trials) < limits.max_measurements and clock() - started < limits.max_time_s

    # --- criteria -------------------------------------------------------
    def centred(m: dict) -> bool:
        return visible(m) and math.hypot(m["centerDx"], m["centerDy"]) <= center_tolerance

    def size_ok(m: dict) -> bool:
        return abs(math.log(m["scaleRatio"])) <= max_scale_error

    def perspective_ok(m: dict) -> bool:
        return m.get("lpips") is not None and m["lpips"] <= lpips_threshold

    def iou_ok(m: dict) -> bool:
        return m.get("iou") is not None and m["iou"] >= min_iou

    def size_free_iou(m: dict) -> float:
        """A size ratio s caps the IoU at min(s, 1/s)²; dividing by that cap
        leaves the part of the overlap that the depth stage does not fix."""
        cap = min(m["scaleRatio"], 1 / m["scaleRatio"]) ** 2
        return min(1.0, (m.get("iou") or 0.0) / max(cap, 1e-3))

    def shape_iou(m: dict) -> float:
        """Overlap of the outlines apart from what other stages fix: ``shapeIou``
        has position, size and image rotation taken out.

        Never below the overlap as the masks lie: of an object cut off by the
        image edge (niche2.41) the visible part's centroid and area
        shift, and aligning them gave 0.887 where the masks overlapped 0.913.
        """
        return max(float(m.get("shapeIou") or 0.0), size_free_iou(m))

    def shape_iou_ok(m: dict) -> bool:
        return (m.get("iou") is not None or m.get("shapeIou") is not None) and shape_iou(m) >= min_iou

    def upright_iou(m: dict) -> float:
        return max(float(m.get("uprightShapeIou") or 0.0), size_free_iou(m))

    def turn_needed(m: dict) -> bool:
        """Position and outline fit, the overlap does not, and turning the image would fix that."""
        return (visible(m) and not iou_ok(m) and m.get("uprightShapeIou") is not None
                and m.get("imageRotationDeg") is not None and shape_iou_ok(m)
                and upright_iou(m) < min_iou
                and math.hypot(m["centerDx"], m["centerDy"]) <= 2 * center_tolerance)

    def match(m: dict) -> bool:
        return centred(m) and size_ok(m) and perspective_ok(m) and iou_ok(m)

    def unmet_criteria(m: dict) -> str:
        """Which tolerance the best view missed, e.g. "IoU 0.89 < 0.90"."""
        parts = []
        if not visible(m):
            parts.append("object at the image edge")
        offset = math.hypot(m["centerDx"], m["centerDy"])
        if offset > center_tolerance:
            parts.append(f"image offset {offset:.3f} > {center_tolerance:.3f}")
        if not size_ok(m):
            parts.append(f"size {m['scaleRatio']:.2f} (tolerance ±{max_scale_error:.2f})")
        if not perspective_ok(m):
            parts.append(f"LPIPS {(m.get('lpips') or 1.0):.3f} > {lpips_threshold:.3f}")
        if not iou_ok(m):
            parts.append(f"IoU {(m.get('iou') or 0.0):.2f} < {min_iou:.2f}")
        return ", ".join(parts)

    def overall_score(m: dict) -> float:
        """Sum of normalized limit excesses, plus a small raw term to break ties."""
        ratios = (math.hypot(m["centerDx"], m["centerDy"]) / center_tolerance,
                  abs(math.log(m["scaleRatio"])) / max(max_scale_error, 1e-3),
                  (m["lpips"] if m.get("lpips") is not None else 1.0) / max(lpips_threshold, 1e-3),
                  (1 - (m.get("iou") or 0.0)) / max(1 - min_iou, 1e-3))
        return (sum(max(0.0, ratio - 1) for ratio in ratios) + 0.05 * sum(ratios)
                + (0.0 if visible(m) else 10.0))

    def optimality(m: dict | None) -> float:
        """Distance from the ideal view on fixed scales (lower is better).

        Picks the best of several acceptable views.
        """
        if m is None:
            return math.inf
        lpips = m["lpips"] if m.get("lpips") is not None else 1.0
        return (math.hypot(m["centerDx"], m["centerDy"]) / 0.03 + abs(math.log(m["scaleRatio"])) / 0.05
                + lpips / max(lpips_threshold, 0.05) + (1 - (m.get("iou") or 0.0)) / 0.2
                + (0.0 if visible(m) else 10.0))

    def holds_repeatedly(samples: list[dict]) -> bool:
        """Whether repeated measurements of one unmoved view meet all limits.

        The limits apply to the median, give or take its standard error: how much
        this view varies by itself is measured, not assumed. In one run a view
        with IoU 0.908 measured 0.889 the next time; the limit was 0.90.
        """
        def within(excess: Callable[[dict], float]) -> bool:
            values = [excess(m) for m in samples]
            return float(np.median(values)) <= float(np.std(values, ddof=1)) / math.sqrt(len(values))

        return all(visible(m) for m in samples) and all(within(excess) for excess in (
            lambda m: math.hypot(m["centerDx"], m["centerDy"]) - center_tolerance,
            lambda m: abs(math.log(m["scaleRatio"])) - max_scale_error,
            lambda m: (m["lpips"] if m.get("lpips") is not None else 1.0) - lpips_threshold,
            lambda m: min_iou - (m.get("iou") or 0.0)))

    # --- measurements -----------------------------------------------------
    def measure_now(phase: str) -> dict | None:
        check_stop()
        if not budget_left():
            raise SearchBudgetExhausted()
        try:
            metrics = (measure_quick or measure)()
        except NotSegmentedError:
            return None
        position = tuple(float(v) for v in robot.position())
        joints = tuple(float(v) for v in robot.joints())
        trials.append(Trial(position, overall_score(metrics), metrics, phase, joints[4]))
        trial_joints.append(joints)
        nonlocal best_score, improved_at
        if trials[-1].distance < best_score - SCORE_MARGIN:
            best_score, improved_at = trials[-1].distance, len(trials)
        elif len(trials) - improved_at >= limits.max_without_improvement and not match(metrics):
            raise SearchStalled()
        return metrics

    def confirm_match(current: dict | None) -> dict | None:
        """Confirm an acceptable view of the step just finished, if there is one.

        Raises SearchMatched if it holds. Otherwise its metrics become the median
        of the repeated measurements, and the search goes on from there.
        """
        nonlocal confirmed_until, best_score
        new = [index for index in range(confirmed_until, len(trials)) if match(trials[index].metrics)]
        confirmed_until = len(trials)
        if not new:
            return current
        chosen = min(new, key=lambda index: optimality(trials[index].metrics))
        joints = trial_joints[chosen]
        if float(np.max(np.abs(np.asarray(robot.joints()) - np.asarray(joints)))) > SAME_POSE_DEG:
            try:
                robot.move_to_joints(joints)
            except (RuntimeError, ValueError) as exc:
                if not is_motion_limit(exc):
                    raise
                return current
        samples = [trials[chosen].metrics]
        while len(samples) < 3:
            check_stop()
            try:
                samples.append(measure())  # May exceed the budget by these measurements.
            except NotSegmentedError:
                break
            if match(samples[-1]):
                break
        holds = len(samples) > 1 and (match(samples[-1]) or (len(samples) == 3 and holds_repeatedly(samples)))
        metrics = dict(samples[-1])
        if not match(metrics):
            for key in ("scaleRatio", "iou", "centerDx", "centerDy", "lpips"):
                values = [m[key] for m in samples if m.get(key) is not None]
                metrics[key] = float(np.median(values)) if values else None
        now = tuple(float(v) for v in robot.joints())
        trials.append(Trial(tuple(float(v) for v in robot.position()), overall_score(metrics), metrics,
                            "confirm", now[4]))
        trial_joints.append(now)
        confirmed_until = len(trials)
        note("search_phase", phase="confirm", confirmed=holds, measurements=len(samples),
             iou=[m.get("iou") for m in samples], lpips=[m.get("lpips") for m in samples], metrics=metrics)
        if holds:
            raise SearchMatched()
        rejected.add(chosen)  # A lucky measurement: not the best view either.
        best_score = trials[best_index()].distance
        return metrics

    def best_index() -> int:
        return min((index for index in range(len(trials)) if index not in rejected),
                   key=lambda index: trials[index].distance)

    pan_center = tuple(robot.pan_axis()) if robot.pan_axis is not None else (0.0, 0.0)
    search_start_roll = float(robot.joints()[4])
    # How the measured image rotation changes per degree of wrist roll (+1 or -1);
    # depends on how the camera is mounted, so it is learned from the first turn.
    turn_sign: float | None = None
    failed_turns = 0
    # Joints at which a whole perspective pass found nothing better: from the same
    # pose it would only repeat the same moves (cycles 1 and 2 did in one run).
    fruitless_perspective: list[tuple[float, ...]] = []

    def object_centre(m: dict, position: np.ndarray, axis: np.ndarray) -> np.ndarray:
        """Estimated object centre, the point the camera orbits about.

        Along the viewing axis at the estimated distance and, with known image
        directions, beside it where the object lies in the image: the image
        shift per metre the servo learned gives that offset in metres. In one run
        the object lay off-centre and an orbit about the image centre moved it
        by 0.08 image heights per 8°; the view was then judged off-centre.
        """
        prior = PRIOR_REFERENCE_DISTANCE_M if robot.image_axes is None else PRIOR_APPROACH_DISTANCE_M
        distance = (model.reference_distance_m or prior) / max(m["scaleRatio"], 1e-3)
        centre = position + distance * axis
        if robot.image_axes is None or m.get("imageX") is None or m.get("imageY") is None:
            return centre
        right, down = (np.asarray(value, dtype=float) / np.linalg.norm(value) for value in robot.image_axes())
        gain_x, gain_y = np.asarray(model.image_gains or PRIOR_IMAGE_GAINS) * min(1.5, max(0.5, m["scaleRatio"]))
        return centre + float(m["imageX"]) / gain_x * right + float(m["imageY"]) / gain_y * down

    def learn_orbit_distance(before: dict, after: dict, pivot: np.ndarray, position: np.ndarray,
                             axis: np.ndarray, rotation: np.ndarray, image_axes) -> None:
        """Correct the object distance from how far an orbit moved the object in the image.

        About the right point the object stays put. If the object lies e metres
        beyond the pivot, it moves sideways by e·(Rᵀa − a) in camera terms; the
        learned image shift per metre turns the observed image shift into metres.
        """
        if image_axes is None or not (visible(before) and visible(after)):
            return
        right, down = image_axes
        gain_x, gain_y = np.asarray(model.image_gains or PRIOR_IMAGE_GAINS) * min(1.5, max(0.5, before["scaleRatio"]))
        moved = ((after["centerDx"] - before["centerDx"]) / gain_x * right
                 + (after["centerDy"] - before["centerDy"]) / gain_y * down)
        expected = rotation.T @ axis - axis  # Sideways shift per metre beyond the pivot.
        expected -= np.dot(expected, axis) * axis
        if float(np.dot(expected, expected)) < 1e-4:
            return
        beyond = float(np.dot(moved, expected) / np.dot(expected, expected))
        observed = float(np.dot(pivot - position, axis)) + beyond
        reference = float(np.clip(observed * before["scaleRatio"], *APPROACH_DISTANCE_RANGE_M))
        prior = PRIOR_REFERENCE_DISTANCE_M if robot.image_axes is None else PRIOR_APPROACH_DISTANCE_M
        model.reference_distance_m = 0.5 * ((model.reference_distance_m or prior) + reference)
        note("search_phase", phase="orbit_distance", objectBeyondPivotM=round(beyond, 4),
             referenceDistanceM=round(model.reference_distance_m, 4))

    def return_to(joints: tuple[float, ...]) -> None:
        """Back to a measured pose, with the view direction held from there.

        The worker reports and holds the orientation locked last; after a
        rejected view that was the rejected one. In one run every later orbit
        turned about a view 12° below the best one, and all 18 were rejected.
        """
        robot.move_to_joints(joints)
        robot.lock_orientation()
    search_start_axis = np.asarray(robot.camera_axis(), dtype=float)

    def servo(mode: str, max_steps: int, center_goal: float | None = None,
              size_goal: float | None = None) -> dict | None:
        robot.lock_orientation()
        phase_name = mode if mode in ("focus", "approach") else "depth"

        # The servo starts by measuring where the arm already stands; reuse the
        # last measurement when it was taken at this very pose.
        unmoved = bool(trials) and float(np.max(np.abs(
            np.asarray(robot.joints()) - np.asarray(trial_joints[-1])))) <= SAME_POSE_DEG
        known = [trials[-1].metrics] if unmoved else []

        def servo_measure() -> dict:
            if known:
                check_stop()
                if not budget_left():
                    raise SearchBudgetExhausted()
                return known.pop()
            metrics = measure_now(phase_name)
            if metrics is None:
                raise NotSegmentedError("Object not segmented in the current camera image")
            return metrics

        def move_inside(position: tuple[float, float, float]) -> None:
            if float(np.linalg.norm(np.asarray(position) - origin)) > limits.radius_m:
                raise RuntimeError("XYZ target outside the search radius")
            robot.move_to(position)

        result = servo_to_reference(
            tuple(robot.position()), move_inside, servo_measure, robot.position,
            view_axis=robot.camera_axis(), model=model, mode=mode, read_axis=robot.camera_axis,
            radius_m=0.3,  # The search radius around the start is enforced in move_inside.
            # Depth aims at half the tolerance so the IoU is not capped by a
            # size error just inside the limit (at most 5 %, also with loose settings).
            gain=0.6 if robot.image_axes is None else 0.8,  # Known directions allow longer steps.
            max_steps=max_steps, center_tolerance=center_goal or center_tolerance,
            scale_tolerance=size_goal or (min(0.05, max_scale_error / 2) if mode != "focus"
                                          else max_scale_error),
            should_stop=should_stop, measurement_budget=budget_left, pan_axis_xy=pan_center,
            image_axes=robot.image_axes,
        )
        note("search_phase", phase=phase_name, aligned=result.aligned, stopReason=result.stop_reason,
             steps=len(result.steps), metrics=result.metrics)
        return confirm_match(result.metrics)

    def perspective(current: dict, strict: bool = False) -> dict:
        """Pattern search over the orbit elevation.

        Orbit limits count from the start of the whole search.
        """
        here = tuple(float(v) for v in robot.joints())
        if any(float(np.max(np.abs(np.asarray(here) - np.asarray(joints)))) <= SAME_POSE_DEG
               for joints in fruitless_perspective):
            return current
        azimuth = elevation = 0.0
        orbit_step = 8.0
        improved_any = False
        # Orbit offsets (elevation, from this pass's start) already measured: after a
        # kept step the reverse step, and after halving some steps, land on them again.
        measured = [0.0]
        # No horizontal (azimuth) orbit: unreachable for a 5-joint arm, see module doc.
        # No roll: in one run roll moves were kept for LPIPS gains below the noise,
        # and the action then ran turned by 5-10°. See turn_to_reference.
        moves = (("elevation", 1), ("elevation", -1))
        # A direction in which the object left the image is not tried again
        # with smaller steps: in one run eight such views (and ~40 s) were lost.
        lost: set[tuple[str, int]] = set()
        while orbit_step >= 2.0 and budget_left():
            improved = False
            for kind, sign in moves:
                if (kind, sign) in lost:
                    continue
                if perspective_ok(current) and (iou_ok(current) if strict else shape_iou_ok(current)):
                    break
                step = orbit_step
                new_azimuth = azimuth + (sign * step if kind == "azimuth" else 0.0)
                new_elevation = elevation + (sign * step if kind == "elevation" else 0.0)
                if any(abs(new_elevation - done) < 0.5 for done in measured):
                    continue
                saved = tuple(robot.joints())
                robot.lock_orientation()  # Orbit about the view the arm really has.
                position = np.asarray(robot.position(), dtype=float)
                axis = np.asarray(robot.camera_axis(), dtype=float)
                pivot = object_centre(current, position, axis)
                axes_before = (tuple(np.asarray(v, dtype=float) / np.linalg.norm(v) for v in robot.image_axes())
                               if robot.image_axes is not None else None)
                try:
                    if kind == "azimuth":
                        rotation_axis = np.array([0.0, 0.0, 1.0])
                    else:
                        rotation_axis = np.cross(axis, [0.0, 0.0, 1.0])
                    rotation = _rotation(rotation_axis, math.radians(sign * step))
                    new_position = pivot + rotation @ (position - pivot)
                    new_axis = rotation @ axis
                    turned = math.degrees(math.acos(float(np.clip(
                        np.dot(new_axis, search_start_axis) / np.linalg.norm(new_axis), -1, 1))))
                    if (float(np.linalg.norm(new_position - origin)) > limits.radius_m
                            or turned > limits.orbit_deg):
                        continue
                    robot.move_to_view(tuple(float(v) for v in new_position),
                                       tuple(float(v) for v in rotation @ axis))
                except (RuntimeError, ValueError) as exc:
                    if not is_motion_limit(exc):
                        raise
                    continue
                candidate = measure_now("perspective")
                measured.append(new_elevation)
                if candidate is not None:
                    learn_orbit_distance(current, candidate, pivot, position, axis, rotation, axes_before)
                if candidate is None:
                    lost.add((kind, sign))
                if candidate is not None and visible(candidate) and \
                        math.hypot(candidate["centerDx"], candidate["centerDy"]) > 2 * center_tolerance:
                    # The pivot is only estimated: re-centre before judging the view.
                    candidate = servo("focus", max_steps=3) or candidate
                candidate = confirm_match(candidate)
                # Kept by the same score that picks the best view: in one run orbits were
                # kept for a little less LPIPS at the cost of IoU 0.91 -> 0.73.
                if candidate is not None and overall_score(candidate) < overall_score(current) - SCORE_MARGIN:
                    current = candidate
                    azimuth, elevation = new_azimuth, new_elevation
                    improved = improved_any = True
                    note("search_phase", phase="perspective", accepted=kind, sign=sign, stepDeg=step,
                         metrics=candidate)
                else:
                    return_to(saved)
            if not improved:
                orbit_step /= 2
        if not improved_any:
            fruitless_perspective.append(tuple(float(v) for v in robot.joints()))
        return current

    def turn_to_reference(current: dict) -> dict:
        """Roll the wrist by the image rotation measured between the masks.

        Which way a wrist roll turns the image depends on the camera mounting:
        the first turn guesses, its measurement tells, and a wrong guess is
        undone and turned the other way. A turn is kept only if the outline
        then fits better without turning (``upright_iou``).
        """
        nonlocal turn_sign, failed_turns
        for _attempt in range(2):
            rotation = float(current["imageRotationDeg"])
            sign = turn_sign if turn_sign is not None else 1.0
            roll_now = float(robot.joints()[4])
            target = float(np.clip(roll_now - rotation / sign, search_start_roll - limits.roll_deg,
                                   search_start_roll + limits.roll_deg))
            change = target - roll_now
            if abs(change) < MIN_TURN_DEG:
                return current
            saved = tuple(robot.joints())
            try:
                robot.set_roll(target)
            except (RuntimeError, ValueError) as exc:
                if not is_motion_limit(exc) and not isinstance(exc, RollLimitError):
                    raise
                failed_turns += 1
                return current
            candidate = measure_now("turn")
            if candidate is not None and visible(candidate) and \
                    math.hypot(candidate["centerDx"], candidate["centerDy"]) > 2 * center_tolerance:
                # The camera sits off the roll axis: the object moves in the image.
                candidate = servo("focus", max_steps=3) or candidate
            learned = False
            if turn_sign is None and candidate is not None and candidate.get("imageRotationDeg") is not None:
                # Image rotation after minus before, per degree of roll.
                ratio = (float(candidate["imageRotationDeg"]) - rotation) / change
                if abs(ratio) >= 0.3:
                    turn_sign, learned = math.copysign(1.0, ratio), True
            kept = (candidate is not None and candidate.get("uprightShapeIou") is not None
                    and upright_iou(candidate) > upright_iou(current))
            note("search_phase", phase="turn", imageRotationDeg=rotation, rollDeg=round(change, 1),
                 kept=kept, turnSign=turn_sign, metrics=candidate)
            candidate = confirm_match(candidate)
            if kept:
                return candidate
            return_to(saved)
            if not (learned and turn_sign != sign):
                failed_turns += 1
                return current
            # The guess was the wrong way round: try again the right way.
        return current

    def retreat_until_visible() -> dict | None:
        """Object not segmented at the reference pose: look from further away.

        Tries points 2, 4, ... 10 cm behind the camera (against the viewing
        axis), straight above and horizontally back towards the base, nearest
        distances first, and stays at the first (= nearest) point where the
        object is recognised. Without a hit the arm returns to the start.
        """
        robot.lock_orientation()  # Hold the reference view direction, not one from an earlier search.
        start_joints = tuple(float(v) for v in robot.joints())
        axis = np.asarray(robot.camera_axis(), dtype=float)
        axis /= np.linalg.norm(axis)
        towards_base = np.array([pan_center[0] - origin[0], pan_center[1] - origin[1], 0.0])
        directions = [("back", -axis), ("up", np.array([0.0, 0.0, 1.0]))]
        if float(np.linalg.norm(towards_base)) > 1e-6:
            directions.append(("towards base", towards_base / np.linalg.norm(towards_base)))
        reached = {name: start_joints for name, _ in directions}
        blocked: set[str] = set()
        max_distance = min(RETREAT_MAX_M, limits.radius_m)
        distance = 0.0
        while distance < max_distance - 1e-9:
            distance = min(max_distance, distance + RETREAT_STEP_M)
            for name, direction in directions:
                if name in blocked:
                    continue
                check_stop()
                target = origin + distance * direction
                try:
                    if float(np.max(np.abs(np.asarray(robot.joints()) - np.asarray(reached[name])))) > SAME_POSE_DEG:
                        robot.move_to_joints(reached[name])
                    robot.move_to(tuple(float(v) for v in target))
                except (RuntimeError, ValueError) as exc:
                    if not is_motion_limit(exc):
                        raise
                    blocked.add(name)  # Further out in this direction is not reachable either.
                    continue
                reached[name] = tuple(float(v) for v in robot.joints())
                metrics = measure_now("retreat")
                note("search_phase", phase="retreat", direction=name, distanceM=round(distance, 3),
                     found=metrics is not None, metrics=metrics)
                if metrics is not None:
                    return metrics
        try:
            robot.move_to_joints(start_joints)
        except (RuntimeError, ValueError) as exc:
            if not is_motion_limit(exc):
                raise
        return None

    # --- main loop --------------------------------------------------------
    stop_reason: str | None = None
    matched = False
    try:
        current = measure_now("start")
        if current is None:
            current = retreat_until_visible()
        if current is None:
            # Never search blindly: the arm is back at the reference pose.
            reason = (f"Object not detected at the reference pose or up to {RETREAT_MAX_M * 100:.0f} cm "
                      "behind/above it; check object and prompt")
            note("search_result", matched=False, stopReason=reason, measurements=0)
            return SearchResult(False, Trial(tuple(float(v) for v in origin), math.inf, None, "start"), (),
                                stop_reason=reason)
        current = confirm_match(current)
        stalled = 0
        for cycle in range(limits.max_cycles):
            score_before = trials[best_index()].distance
            best = best_index()
            if score_before < overall_score(current) - SCORE_MARGIN:
                # Go on from the best view so far, not from where the last stage
                # stopped: in one run IoU 0.91 came at measurement 4 of 35.
                try:
                    return_to(trial_joints[best])
                    current = trials[best].metrics
                    note("search_phase", phase="back_to_best", trial=best + 1, metrics=current)
                except (RuntimeError, ValueError) as exc:
                    if not is_motion_limit(exc):
                        raise
            if robot.image_axes is not None and not (centred(current) and size_ok(current)):
                # Centre and reach the reference size in the same steps.
                current = servo("approach", max_steps=12, center_goal=center_tolerance * 2 / 3) or current
            elif not centred(current):
                current = servo("focus", max_steps=12) or current
            # Perspective only once the object sits at its reference location
            # (with some slack); orbiting an off-centre object wasted 20+
            # measurements in one run without improving anything.
            near_reference = visible(current) and \
                math.hypot(current["centerDx"], current["centerDy"]) <= 2 * center_tolerance
            if near_reference and failed_turns < 2 and turn_needed(current):
                current = turn_to_reference(current)
            if near_reference and not (perspective_ok(current) and shape_iou_ok(current)):
                current = perspective(current)
            ran_depth = not size_ok(current) or not centred(current)
            if ran_depth:
                current = servo("depth", max_steps=12) or current
            if not match(current) and centred(current) and size_ok(current) and perspective_ok(current):
                # Every stage criterion holds but the overall overlap is still
                # short. Residual offset or size just inside their tolerance
                # cap the IoU: tighten the larger of the two first, otherwise
                # refine the view around the object.
                center_ratio = math.hypot(current["centerDx"], current["centerDy"]) / (center_tolerance / 2)
                size_ratio = abs(math.log(current["scaleRatio"])) / (max_scale_error / 2)
                if max(center_ratio, size_ratio) > 1:
                    if center_ratio >= size_ratio:
                        current = servo("focus", max_steps=6, center_goal=center_tolerance / 2) or current
                    else:
                        current = servo("depth", max_steps=6, center_goal=center_tolerance / 2) or current
                elif failed_turns < 2 and turn_needed(current):
                    current = turn_to_reference(current)
                else:
                    current = perspective(current, strict=True)
            if trials[best_index()].distance >= score_before - SCORE_MARGIN:
                stalled += 1
                if stalled >= 2:
                    stop_reason = "Two search cycles without improvement; keeping the best view"
                    break
            else:
                stalled = 0
            note("search_phase", phase="cycle", cycle=cycle + 1, metrics=current)
        else:
            stop_reason = "Maximum number of search cycles reached"
    except SearchMatched:
        matched = True
    except SearchStalled:
        stop_reason = (f"No better view in the last {limits.max_without_improvement} measurements "
                       f"({len(trials)} in total, {clock() - started:.0f} s); keeping the best view")
    except SearchBudgetExhausted:
        stop_reason = (f"Search budget used up ({len(trials)} measurements, "
                       f"{clock() - started:.0f} s)")
    if not matched and trials:
        try:
            confirm_match(None)  # A match within the step that was cut short.
        except SearchMatched:
            matched, stop_reason = True, None
    if not trials:
        raise RuntimeError("No valid measurement during the search")
    if not matched and trials[best_index()].metrics is not None:
        unmet = unmet_criteria(trials[best_index()].metrics)
        if unmet:
            stop_reason = f"{stop_reason or 'No match'} · not met: {unmet}"
    if matched:
        best = trials[-1]
        best_joints = trial_joints[-1]
    else:
        index = best_index()
        best, best_joints = trials[index], trial_joints[index]
        if float(np.max(np.abs(np.asarray(robot.joints()) - np.asarray(best_joints)))) > SAME_POSE_DEG:
            try:
                robot.move_to_joints(best_joints)
            except (RuntimeError, ValueError) as exc:
                if not is_motion_limit(exc):
                    raise
                stop_reason = (stop_reason or "") + "; could not return to the best view"
    note("search_result", matched=matched, stopReason=stop_reason, measurements=len(trials),
         durationS=round(clock() - started, 1), bestMetrics=best.metrics, bestPositionM=list(best.position_m))
    return SearchResult(matched, best, tuple(trials), best_joints=best_joints, stop_reason=stop_reason)
