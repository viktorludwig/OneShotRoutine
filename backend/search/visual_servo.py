"""Image-based visual servoing that centres the object and matches its size.

The pose search used to explore small base-frame probes and needed 20+ trials
to move an object from 16 % off-centre into the middle of the image; with the
object touching the image edge it did not progress at all. Here every step is
computed from the image error:

* ``e = (centerDx, centerDy, log scaleRatio)`` must become zero.
* A 3×3 Jacobian ``de/dp`` maps a tool translation ``p`` (base frame) to the
  change of ``e``. Its depth column follows from the pinhole model (moving by
  ``δ`` along the viewing axis changes ``log scale`` by ``δ / d``); its two
  lateral columns come from two small probes, or from a previous search with
  the same reference.
* Each step is a damped Gauss-Newton step ``-gain · J⁺ e``. After every move
  Broyden's rule corrects ``J`` from the measured change, so the model stays
  accurate without extra probes.
* A step that makes the image clearly worse is undone and the gain halved.

With known image directions (``image_axes``, the wrist camera on the real arm)
nothing is probed: the camera moves towards the side on which the mask's
centroid lies relative to the reference centroid, from the very first step.
Only how far to move is learned, never the direction.

A view whose object touches the image edge still shows in which direction the
object lies. Such views are used for centring; their size is ignored unless the
object is already too large (a cropped mask can only understate the size).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from backend.errors import MotionLimitError, MotionStopped, NotSegmentedError

CENTER_TOLERANCE = 0.03
PRIOR_REFERENCE_DISTANCE_M = 0.10


def is_motion_limit(exc: Exception) -> bool:
    """A refused or incomplete move: try a smaller step instead of failing."""
    return isinstance(exc, MotionLimitError)


def visible(metrics: dict) -> bool:
    return (not metrics.get("objectClipped", False)
            or float(metrics.get("borderContactFraction", 1.0)) <= 0.15)


@dataclass
class ServoModel:
    """What one search learned about the camera; reused by the next search."""

    jacobian: np.ndarray | None = None  # rows: dx, dy, log scale; columns: base x, y, z (per metre)
    reference_distance_m: float | None = None
    # With known image directions: image shift per metre (x, y) at reference size.
    image_gains: tuple[float, float] | None = None


@dataclass
class ServoResult:
    position_m: tuple[float, float, float]
    metrics: dict | None
    aligned: bool
    steps: list[tuple[tuple[float, float, float], dict]] = field(default_factory=list)
    stop_reason: str | None = None


# Image shift (fraction of the image) per metre of sideways camera motion at the
# reference size: medians of 80 logged moves; learned further online.
PRIOR_IMAGE_GAINS = (4.7, 3.5)
# Object distance in the reference view with known image directions: first guess
# (below 90 % of the 17 approach moves logged, median 0.195 m) and
# the range of learned values. Too small is cautious, too large overshoots.
PRIOR_APPROACH_DISTANCE_M = 0.15
APPROACH_DISTANCE_RANGE_M = (0.08, 0.25)
# "approach" closes in on the object once its offset is below this fraction of the image.
APPROACH_NEAR_OFFSET = 0.15
# Towards the object, per step: this share of the estimated distance, at most 4 cm.
FORWARD_STEP_SHARE = 0.18
MAX_FORWARD_STEP_M = 0.04
IMAGE_GAIN_RANGE = 3.0  # A learned gain stays within this factor of the prior.

# Image offset (fraction of the image) from which focus uses its largest steps.
FOCUS_FAR_OFFSET = 0.15


def servo_to_reference(
    origin_m: tuple[float, float, float],
    move_to: Callable[[tuple[float, float, float]], None],
    measure: Callable[[], dict],
    read_position: Callable[[], tuple[float, float, float]],
    *,
    view_axis: tuple[float, float, float],
    model: ServoModel,
    radius_m: float = 0.08,
    max_steps: int = 8,
    center_tolerance: float = CENTER_TOLERANCE,
    scale_tolerance: float = 0.1,
    gain: float = 0.6,
    max_step_m: float = 0.025,
    probe_m: float = 0.008,
    should_stop: Callable[[], bool] | None = None,
    mode: str = "full",
    read_axis: Callable[[], tuple[float, float, float]] | None = None,
    # Per cropped view; 1 cm overshot the depth in one run (size 0.94 -> 0.88).
    retreat_m: float = 0.006,
    measurement_budget: Callable[[], bool] | None = None,
    pan_axis_xy: tuple[float, float] = (0.0, 0.0),
    image_axes: Callable[[], tuple] | None = None,
) -> ServoResult:
    """Move the camera until the object is centred (and, unless ``mode`` is
    ``"focus"``, has the reference size).

    ``mode="focus"`` only centres the object at its reference image location;
    while it touches the image edge every step also backs away along the
    viewing axis. ``mode="depth"``/``"full"`` also corrects the size.
    ``mode="approach"`` (needs ``image_axes``) centres first and corrects the
    size in the same steps as soon as the object is roughly centred.
    ``radius_m`` bounds the distance from ``origin_m``. ``read_axis`` returns
    the current viewing axis (it turns with the arm about the base).
    ``image_axes`` returns the current directions "right" and "down" of the
    camera image in the base frame; with it the servo never probes.
    ``measurement_budget`` returns False once the search budget is used up.
    """
    if mode not in {"focus", "depth", "full", "approach"}:
        raise ValueError("Unknown servo mode")
    if mode == "approach" and image_axes is None:
        raise ValueError("Approach needs known camera image directions")
    axis = np.asarray(view_axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-6:
        raise ValueError("Invalid viewing axis")
    axis /= np.linalg.norm(axis)
    if not 0 < radius_m <= 0.3 or not 1 <= max_steps <= 60 or not 0 < gain <= 1:
        raise ValueError("Invalid servo parameters")
    origin = np.asarray(origin_m, dtype=float)
    # Orthonormal basis: two lateral directions and the viewing axis.
    helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    lateral_u = np.cross(axis, helper)
    lateral_u /= np.linalg.norm(lateral_u)
    lateral_v = np.cross(axis, lateral_u)
    basis = np.column_stack((lateral_u, lateral_v, axis))

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise MotionStopped("Pose search stopped")

    def error(metrics: dict) -> np.ndarray:
        return np.array([metrics["centerDx"], metrics["centerDy"], math.log(metrics["scaleRatio"])])

    near = False  # "approach": the object has been roughly centred.

    def roughly_centred(metrics: dict) -> bool:
        return visible(metrics) and math.hypot(metrics["centerDx"], metrics["centerDy"]) <= APPROACH_NEAR_OFFSET

    def weights(metrics: dict) -> np.ndarray:
        size_weight = 1 / scale_tolerance
        if mode == "approach" and not near:
            size_weight = 0.0  # Centre first; from there on the size counts, too.
        if mode == "focus" or (not visible(metrics) and metrics["scaleRatio"] <= 1):
            size_weight = 0.0  # Focus ignores size; a cropped mask understates it.
        return np.array([1 / center_tolerance, 1 / center_tolerance, size_weight])

    def cost(metrics: dict) -> float:
        # A cropped view is never better than a comparable visible one.
        return float(np.linalg.norm(weights(metrics) * error(metrics))) + (0.0 if visible(metrics) else 2.0)

    def aligned(metrics: dict) -> bool:
        centred = visible(metrics) and math.hypot(metrics["centerDx"], metrics["centerDy"]) <= center_tolerance
        return centred if mode == "focus" else centred and abs(math.log(metrics["scaleRatio"])) <= scale_tolerance

    def current_axis() -> np.ndarray:
        if read_axis is None:
            return axis
        value = np.asarray(read_axis(), dtype=float)
        return value / np.linalg.norm(value) if np.linalg.norm(value) > 1e-6 else axis

    def budget_left() -> bool:
        return measurement_budget is None or measurement_budget()

    def measured_position() -> np.ndarray:
        return np.asarray(read_position(), dtype=float)

    def try_measure() -> dict | None:
        try:
            return measure()
        except NotSegmentedError:
            return None

    def inside(target: np.ndarray) -> bool:
        return float(np.linalg.norm(target - origin)) <= radius_m

    def go(target: np.ndarray) -> bool:
        check_stop()
        try:
            move_to(tuple(float(v) for v in target))
        except (RuntimeError, ValueError) as exc:
            if is_motion_limit(exc):
                return False
            raise
        return True

    steps: list[tuple[tuple[float, float, float], dict]] = []
    position = measured_position()
    metrics = try_measure()
    if metrics is None:
        return ServoResult(tuple(position), None, False, steps, "Object not segmented in the start image")
    steps.append((tuple(position), metrics))
    if aligned(metrics):
        return ServoResult(tuple(position), metrics, True, steps)

    def distance_now(current: dict) -> float:
        reference = model.reference_distance_m or (
            PRIOR_REFERENCE_DISTANCE_M if image_axes is None else PRIOR_APPROACH_DISTANCE_M)
        return reference / max(current["scaleRatio"], 1e-3)

    # Jacobian in basis coordinates (lateral u, lateral v, axis). The depth
    # column is known from the pinhole model: approaching by δ scales image
    # offsets and the apparent size by d / (d - δ).
    def probe_jacobian(position: np.ndarray, metrics: dict):
        """Two lateral probes give the image direction of each lateral move.

        Probes grow with the image offset too (8 -> 16 mm): a larger probe
        measures the image direction more reliably when the steps are large.
        """
        probe_size = probe_m * (1 + min(1.0, math.hypot(metrics["centerDx"], metrics["centerDy"]) / FOCUS_FAR_OFFSET)) \
            if mode == "focus" else probe_m
        depth = distance_now(metrics)
        jacobian = np.zeros((3, 3))
        jacobian[:, 2] = np.array([metrics["centerDx"], metrics["centerDy"], 1.0]) / depth
        current_position, current_metrics = position, metrics
        for column, direction in ((0, lateral_u), (1, lateral_v)):
            probed = False
            for sign in (1, -1):
                target = current_position + sign * probe_size * direction
                if not inside(target) or not go(target):
                    continue
                probe_metrics = try_measure()
                actual = measured_position()
                travel = float(np.dot(actual - current_position, direction))
                if probe_metrics is None or abs(travel) < 0.3 * probe_size:
                    continue
                steps.append((tuple(actual), probe_metrics))
                jacobian[:2, column] = (error(probe_metrics)[:2] - error(current_metrics)[:2]) / travel
                current_position, current_metrics = actual, probe_metrics
                probed = True
                break
            if not probed:
                return None
        return jacobian @ basis.T, current_position, current_metrics

    def read_image_axes() -> tuple[np.ndarray, np.ndarray]:
        right, down = (np.asarray(value, dtype=float) for value in image_axes())
        return right / np.linalg.norm(right), down / np.linalg.norm(down)

    def image_gains(current: dict) -> np.ndarray:
        # Offsets scale with 1/distance, i.e. with the apparent size.
        return np.asarray(model.image_gains or PRIOR_IMAGE_GAINS) * min(1.5, max(0.5, current["scaleRatio"]))

    def image_jacobian(current: dict) -> np.ndarray:
        """Camera moves right -> the object moves left in the image, and so on."""
        right, down = read_image_axes()
        gain_x, gain_y = image_gains(current)
        jacobian = np.array([-gain_x * right, -gain_y * down, np.zeros(3)])
        if weights(current)[2] > 0:  # Otherwise purely sideways.
            forward = np.cross(right, down)
            jacobian += np.outer([current["centerDx"], current["centerDy"], 1.0], forward) / distance_now(current)
        return jacobian

    def learn_image_gains(before: dict, after: dict, travel: np.ndarray, axes) -> None:
        # The centroid of a cropped mask is biased; there only an overshoot past
        # the reference (the offset changed sides) proves the step was too long.
        cropped = not (visible(before) and visible(after))
        learned = list(model.image_gains or PRIOR_IMAGE_GAINS)
        for index, key in enumerate(("centerDx", "centerDy")):
            moved_m = float(np.dot(travel, axes[index]))
            if abs(moved_m) < 0.004 or (cropped and before[key] * after[key] >= 0):
                continue
            scale = min(1.5, max(0.5, before["scaleRatio"]))
            observed = -(after[key] - before[key]) / moved_m / scale
            if observed > 0:
                prior = PRIOR_IMAGE_GAINS[index]
                learned[index] = float(np.clip(0.5 * (learned[index] + observed),
                                               prior / IMAGE_GAIN_RANGE, prior * IMAGE_GAIN_RANGE))
        model.image_gains = tuple(learned)

    def learn_distance(before: dict, after: dict, travel: np.ndarray, forward: np.ndarray) -> None:
        """Pinhole: 1/size changes linearly while moving along the viewing axis."""
        along = float(np.dot(travel, forward))
        if not (visible(before) and visible(after)) or abs(along) < 0.005 \
                or abs(along) < 0.6 * float(np.linalg.norm(travel)):
            return
        change = 1 / before["scaleRatio"] - 1 / after["scaleRatio"]
        if change * along <= 0 or abs(change) < 0.01:
            return
        observed = float(np.clip(along / change, *APPROACH_DISTANCE_RANGE_M))
        model.reference_distance_m = 0.5 * ((model.reference_distance_m or PRIOR_APPROACH_DISTANCE_M) + observed)

    reprobed = model.jacobian is None or image_axes is not None
    if image_axes is not None:
        near = roughly_centred(metrics)
        jacobian_base = image_jacobian(metrics)
    elif model.jacobian is not None:
        jacobian_base = model.jacobian.copy()
    else:
        probed = probe_jacobian(position, metrics)
        if probed is None:
            return ServoResult(tuple(position), metrics, False, steps,
                               "Sideways probe for the image mapping not possible")
        jacobian_base, position, metrics = probed

    best_position, best_metrics = position, metrics
    best_cost = cost(metrics)
    step_gain = gain
    stop_reason = None
    blocked_moves = 0
    for _ in range(max_steps):
        if aligned(metrics):
            break
        if not near and roughly_centred(metrics):
            near = True
            if mode == "approach":
                # The size counts from here on: earlier costs do not compare.
                best_position, best_metrics, best_cost = position, metrics, cost(metrics)
        if not budget_left():
            stop_reason = "Search measurement or time budget used up"
            break
        weight = weights(metrics)
        if image_axes is not None:
            jacobian_base = image_jacobian(metrics)  # The image directions turn with the arm.
        weighted = weight[:, None] * jacobian_base
        if mode == "focus" and image_axes is None:
            # Centre by lateral motion only. Backing away also shrinks the
            # image offset (offsets scale with 1/distance), and the minimum-
            # norm solution exploited that: in one run the arm rose 4.5 cm
            # instead of turning sideways, until joint limits stopped it.
            view = current_axis()
            lateral_only = np.eye(3) - np.outer(view, view)
            weighted = weighted @ lateral_only
        # Far from the reference centroid, focus may take larger steps: gain
        # and step cap grow with the image offset (up to x1.5 and x2 at 15 %).
        far = min(1.0, math.hypot(metrics["centerDx"], metrics["centerDy"]) / FOCUS_FAR_OFFSET) \
            if mode in ("focus", "approach") else 0.0
        step_gain_now = min(0.95, step_gain * (1 + 0.5 * far))
        step = -step_gain_now * (np.linalg.pinv(weighted, rcond=0.05) @ (weight * error(metrics)))
        if not visible(metrics) and (mode in ("focus", "approach") or metrics["scaleRatio"] > 1):
            # Object at the image edge: back away along the viewing axis too.
            step = step - retreat_m * current_axis()
        if image_axes is not None:
            forward = np.cross(*read_image_axes())
            excess = float(np.dot(step, forward)) - min(MAX_FORWARD_STEP_M,
                                                        FORWARD_STEP_SHARE * distance_now(metrics))
            if excess > 0:
                step = step - excess * forward
        length = float(np.linalg.norm(step))
        if length < 0.0005 and not reprobed and math.hypot(metrics["centerDx"], metrics["centerDy"]) > 2 * center_tolerance:
            # A learned Jacobian that maps a large image error to a sub-mm step
            # is broken (e.g. learned while the mask jumped between two blobs).
            # In one run every search stopped here at once: learn it again.
            reprobed = True
            probed = probe_jacobian(position, metrics)
            if probed is None:
                stop_reason = "Sideways probe for the image mapping not possible"
                break
            jacobian_base, position, metrics = probed
            continue
        if length < 0.0005:
            stop_reason = "Servo step below 0.5 mm; image error no longer decreases"
            break
        step_cap = max_step_m * (1 + far)
        if length > step_cap:
            step *= step_cap / length
        target = position + step
        axes_before = read_image_axes() if image_axes is not None else None
        for _shrink in range(4):
            if inside(target):
                break
            target = position + 0.5 * (target - position)
        if not inside(target):
            stop_reason = "Servo reached the search radius"
            break
        moved = go(target)
        if not moved:
            # A joint limit or path check refused the move: try half the step.
            target = position + 0.5 * (target - position)
            moved = go(target)
        if not moved:
            # Split the step: the part about the base (shoulder pan) stays
            # possible at any shoulder/elbow limit. In one run the reference
            # pose sat at the shoulder stop; every step also asked for
            # "down and inwards", so all moves were refused and the arm
            # never moved although the object lay 35 % off-centre.
            wanted = 2.0 * (target - position)
            radial = np.array([position[0] - pan_axis_xy[0], position[1] - pan_axis_xy[1], 0.0])
            radius = float(np.linalg.norm(radial))
            if radius > 0.02:
                # Turn about the pan axis on the circle (same radius and height).
                tangent = np.cross([0.0, 0.0, 1.0], radial / radius)
                angle = float(np.dot(wanted, tangent)) / radius
                c, s = math.cos(angle), math.sin(angle)
                turned = np.array([c * radial[0] - s * radial[1], s * radial[0] + c * radial[1], 0.0])
                around = turned - radial
                for part in (around, wanted - around, 0.5 * around):
                    if float(np.linalg.norm(part)) < 0.001 or not inside(position + part):
                        continue
                    if go(position + part):
                        target = position + part
                        moved = True
                        break
        if not moved:
            step_gain *= 0.5
            if step_gain < 0.1:
                stop_reason = "Servo motion repeatedly blocked by joint limits"
                break
            continue
        new_metrics = try_measure()
        new_position = measured_position()
        if new_metrics is None:
            # Object lost: return to the best view and continue more carefully.
            go(best_position)
            position, metrics = measured_position(), best_metrics
            step_gain *= 0.5
            if step_gain < 0.1:
                stop_reason = "Object repeatedly lost during servoing"
                break
            continue
        steps.append((tuple(new_position), new_metrics))
        # A refused or cut-short component (e.g. at a joint limit) shows as a
        # much shorter real move than commanded. Repeated: stop with a reason.
        commanded = target - position
        achieved = float(np.dot(new_position - position, commanded)) / max(float(np.dot(commanded, commanded)), 1e-12)
        if achieved < 0.4:
            blocked_moves += 1
            step_gain = max(0.15, step_gain * 0.7)
            if blocked_moves >= 3:
                stop_reason = "Servo direction repeatedly blocked (motion only partly executed)"
        else:
            blocked_moves = 0
        # Broyden update from the measured motion; rows with unreliable size skipped.
        # (With known image directions only their gains and the distance are learned.)
        delta_p = new_position - position
        if float(np.dot(delta_p, delta_p)) > 1e-6:
            delta_e = error(new_metrics) - error(metrics)
            valid = (weights(metrics) > 0) & (weights(new_metrics) > 0)
            correction = np.outer(delta_e - jacobian_base @ delta_p, delta_p) / float(np.dot(delta_p, delta_p))
            jacobian_base[valid] += correction[valid]
            if axes_before is not None:
                learn_image_gains(metrics, new_metrics, delta_p, axes_before)
                learn_distance(metrics, new_metrics, delta_p, np.cross(*axes_before))
        position, metrics = new_position, new_metrics
        new_cost = cost(new_metrics)
        if new_cost < best_cost:
            best_position, best_metrics, best_cost = new_position, new_metrics, new_cost
            step_gain = min(gain, step_gain * 1.25)
        elif new_cost > 1.15 * best_cost + 0.2:
            # Clearly worse: undo the step instead of drifting away.
            go(best_position)
            position, metrics = measured_position(), best_metrics
            step_gain *= 0.5
            if step_gain < 0.1:
                stop_reason = "Servo does not converge; keeping the best view"
                break
        if blocked_moves >= 3:
            break

    if image_axes is None:
        model.jacobian = jacobian_base.copy()
        model.reference_distance_m = estimate_reference_distance(steps, current_axis()) or model.reference_distance_m
    if float(np.linalg.norm(measured_position() - best_position)) > 0.001:
        go(best_position)
    return ServoResult(tuple(float(v) for v in measured_position()), best_metrics,
                       aligned(best_metrics), steps, stop_reason)


def estimate_reference_distance(
    steps: list[tuple[tuple[float, float, float], dict]], axis: np.ndarray,
) -> float | None:
    """Pinhole estimate: 1/scale is linear in the position along the viewing axis."""
    samples = [(float(np.dot(np.asarray(position), axis)), 1 / float(metrics["scaleRatio"]))
               for position, metrics in steps if visible(metrics) and metrics.get("scaleRatio", 0) > 0]
    if len(samples) < 2:
        return None
    along, inverse_scale = np.asarray(samples).T
    if float(np.ptp(along)) < 0.003:
        return None
    slope = float(np.polyfit(along, inverse_scale, 1)[0])
    if slope >= 0 or not 0.03 <= -1 / slope <= 0.5:
        return None
    return -1 / slope
