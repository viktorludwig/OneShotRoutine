"""Sequential, bounded TuRBO-1 search and replay of LeRobot action segments.

The caller supplies robot motion, image scoring, and action sending. This module
does not assume that a Cartesian pose is reachable or that a path is collision free.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular


MAX_TRIALS = 10
MAX_RADIUS_M = 0.3
DEFAULT_RADIUS_M = 0.03
MAX_ROLL_DEG = 90.0


@dataclass(frozen=True)
class Trial:
    position_m: tuple[float, float, float]
    distance: float  # e.g. LPIPS: smaller is more similar
    metrics: dict | None = None
    phase: str = ""
    roll_deg: float | None = None


@dataclass(frozen=True)
class SearchResult:
    matched: bool
    best: Trial
    trials: tuple[Trial, ...]
    best_joints: tuple[float, ...] | None = None
    stop_reason: str | None = None


# The search fits a local camera-response model to these five features. A
# different similarity model only needs to map its outputs into this order.
CENTER_X, CENTER_Y, LOG_SIZE, PERSPECTIVE, OVERLAP = range(5)
CENTER = slice(CENTER_X, CENTER_Y + 1)
# A trial this much worse than the best one (sum of centre distance, |log size|
# and missing overlap) is undone before the next proposal.
DRIFT_MARGIN = 0.08


def geometry_error(vector: np.ndarray) -> float:
    return float(np.linalg.norm(vector[CENTER])) + abs(float(vector[LOG_SIZE])) + 1 - float(vector[OVERLAP])


def default_visual_features(metrics: dict) -> tuple[float, float, float, float, float]:
    """Adapt the current API's metrics to the search's geometric features."""
    return (metrics["centerDx"], metrics["centerDy"],
            math.log(metrics["scaleRatio"]), metrics["lpips"], metrics["iou"])


@dataclass(frozen=True)
class VisualMatchPolicy:
    """All acceptance and scoring rules for the three kinds of search move.

    ``feature_adapter`` can map another perceptual distance, overlap measure,
    or mask-center estimator to the same feature roles. Lower perspective and
    size errors and higher overlap are better. Cartesian proposal geometry is
    independent of the model that produced those numbers.
    """

    max_perspective_distance: float
    min_overlap: float
    max_scale_error: float
    max_center_error: float
    feature_adapter: Callable[[dict], tuple[float, float, float, float, float]] = default_visual_features

    def values(self, metrics: dict) -> np.ndarray:
        try:
            vector = np.asarray(self.feature_adapter(metrics), dtype=float)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Bildvergleich benötigt Schwerpunkt, Größe, Perspektivabstand und Maskenüberlappung") from exc
        if (vector.shape != (5,) or not np.isfinite(vector).all()
                or not 0 <= vector[OVERLAP] <= 1):
            raise ValueError("Bildvergleich lieferte ungültige Messwerte")
        return vector

    def aligned(self, vector: np.ndarray) -> bool:
        return (float(np.linalg.norm(vector[CENTER])) <= self.max_center_error
                and abs(vector[LOG_SIZE]) <= self.max_scale_error
                and vector[OVERLAP] >= self.min_overlap)

    def mismatch(self, vector: np.ndarray) -> tuple[float, float, float, float]:
        """Excess over each limit, scaled so unlike units are comparable."""
        center_error = max(0.0, float(np.linalg.norm(vector[CENTER])) - self.max_center_error) / max(0.01, self.max_center_error)
        overlap_error = max(0.0, self.min_overlap - vector[OVERLAP]) / max(1e-6, 1 - self.min_overlap)
        size_error = max(0.0, abs(vector[LOG_SIZE]) - self.max_scale_error) / max(0.01, self.max_scale_error)
        perspective_error = max(0.0, vector[PERSPECTIVE] - self.max_perspective_distance) / max(0.01, self.max_perspective_distance)
        return center_error, overlap_error, size_error, perspective_error

    def phase(self, vector: np.ndarray) -> str:
        errors = self.mismatch(vector)
        if max(errors) == 0:
            return "match"
        return ("position", "position", "depth", "perspective")[int(np.argmax(errors))]

    def xyz_phase(self, vector: np.ndarray) -> str:
        center_error, overlap_error, size_error, _ = self.mismatch(vector)
        return "depth" if size_error > max(center_error, overlap_error) else "position"

    def score(self, vector: np.ndarray, motion: str) -> float:
        """Roll uses perspective only; radial adds it to the XYZ criteria."""
        if motion == "roll":
            return float(vector[PERSPECTIVE])
        xyz = abs(vector[LOG_SIZE]) + 1 - vector[OVERLAP] + float(np.linalg.norm(vector[CENTER]))
        return float(xyz + (vector[PERSPECTIVE] if motion == "radial" else 0))

    def accepts(self, vector: np.ndarray, motion: str) -> bool:
        # Motion-specific scores select the next probe. A final match always
        # requires every image criterion, including after a roll-only probe.
        return self.phase(vector) == "match"

    def candidate_cost(self, prediction: np.ndarray, travel: np.ndarray, motion: str,
                       *, xyz_phase: str = "position") -> np.ndarray:
        """Rank predicted camera views without mixing movement-specific rules."""
        center = np.linalg.norm(prediction[:, CENTER], axis=1)
        size = np.abs(prediction[:, LOG_SIZE])
        overlap = prediction[:, OVERLAP]
        if motion == "radial":
            # Keep the already aligned mask and size within tolerance while
            # seeking a lower perceptual distance around the object.
            return (prediction[:, PERSPECTIVE]
                    + 2 * np.maximum(0, size - self.max_scale_error)
                    + 2 * np.maximum(0, self.min_overlap - overlap)
                    + 2 * np.maximum(0, center - self.max_center_error)
                    + 0.05 * travel)
        if motion == "xyz":
            if xyz_phase == "depth":
                return size + 2 * (1 - overlap) + 2 * center + 0.05 * travel
            return 2 * (1 - overlap) + center + 0.5 * size + 0.05 * travel
        raise ValueError("Unbekannte Suchbewegung")


def _candidate(
    observed: np.ndarray, scores: np.ndarray, radius: float, length: float,
    rng: np.random.Generator, min_separation_m: float,
) -> np.ndarray:
    """One TuRBO-1 candidate: local trust region and GP Thompson sampling."""
    best = observed[int(np.argmin(scores))]
    pool = rng.uniform(-1, 1, (512, 3))
    pool = pool[np.linalg.norm(pool, axis=1) <= 1]
    pool = pool[np.all(np.abs(pool - best) <= length / 2, axis=1)]
    if len(pool) < 64:
        # Generate directly in the trust box when it clips the radius sphere.
        pool = best + rng.uniform(-length / 2, length / 2, (2048, 3))
        pool = pool[np.linalg.norm(pool, axis=1) <= 1]
    pool = pool[np.min(np.linalg.norm(pool[:, None] - observed[None], axis=2), axis=1)
                > min_separation_m / radius]
    if not len(pool):
        raise RuntimeError("Keine neue Pose mit ausreichendem Abstand verfügbar")
    pool = pool[:128]

    # A small Matérn-5/2 GP; standardized observations stabilize the factorization.
    y = (scores - scores.mean()) / max(float(scores.std()), 1e-6)
    def kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        d = np.linalg.norm((a[:, None] - b[None]) / 0.35, axis=2)
        return (1 + math.sqrt(5) * d + 5 * d * d / 3) * np.exp(-math.sqrt(5) * d)

    k = kernel(observed, observed) + np.eye(len(observed)) * 1e-2
    factor = cho_factor(k, lower=True, check_finite=False)
    cross = kernel(pool, observed)
    mean = cross @ cho_solve(factor, y, check_finite=False)
    solved = solve_triangular(factor[0], cross.T, lower=True, check_finite=False)
    covariance = kernel(pool, pool) - solved.T @ solved
    covariance = (covariance + covariance.T) / 2 + np.eye(len(pool)) * 1e-7
    try:
        draw = mean + np.linalg.cholesky(covariance) @ rng.standard_normal(len(pool))
    except np.linalg.LinAlgError:
        draw = mean + rng.standard_normal(len(pool)) * np.sqrt(np.maximum(np.diag(covariance), 0))
    return pool[int(np.argmin(draw))]


def search_pose_turbo(
    origin_m: tuple[float, float, float],
    move_to: Callable[[tuple[float, float, float]], None],
    measure_distance: Callable[[], float],
    threshold: float,
    *,
    max_trials: int = MAX_TRIALS,
    radius_m: float = DEFAULT_RADIUS_M,
    min_separation_m: float = 0.001,
    seed: int | None = None,
    should_stop: Callable[[], bool] | None = None,
    settle_s: float = 0.25,
    wait: Callable[[float], None] = time.sleep,
) -> SearchResult:
    """Try at most ten Cartesian positions within 3 cm of the *origin*.

    ``move_to`` must implement reachable, settled movements; collision clearance
    against the physical scene must be established separately.
    ``measure_distance`` must acquire a fresh image after each move and return a
    finite distance such as LPIPS. The origin itself counts as the first trial.
    ``matched`` means distance <= threshold. On exhaustion, the arm is returned
    to the best measured pose (without counting it as a new trial).
    """
    if not 1 <= max_trials <= MAX_TRIALS:
        raise ValueError("max_trials muss zwischen 1 und 10 liegen")
    if not 0 < radius_m <= MAX_RADIUS_M:
        raise ValueError("radius_m muss zwischen 0 und 0,03 m liegen")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold muss endlich und nichtnegativ sein")
    if not math.isfinite(settle_s) or settle_s < 0:
        raise ValueError("settle_s muss endlich und nichtnegativ sein")
    if not 0 < min_separation_m < radius_m:
        raise ValueError("min_separation_m muss kleiner als radius_m sein")
    origin = np.asarray(origin_m, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("origin_m muss eine endliche XYZ-Position sein")

    rng = np.random.default_rng(seed)
    trials: list[Trial] = []
    length = 1.0  # normalized trust-region side length, relative to radius
    successes = failures = 0
    signs = rng.choice([-1, 1], size=3)
    initial = [np.zeros(3), *(np.eye(3)[axis] * 0.4 * signs[axis] for axis in range(3))]
    for iteration in range(max_trials):
        if should_stop is not None and should_stop():
            raise RuntimeError("Posensuche gestoppt")
        if iteration < len(initial):
            offset = initial[iteration]
        else:
            x = np.asarray([(np.asarray(t.position_m) - origin) / radius_m for t in trials])
            y = np.asarray([t.distance for t in trials])
            offset = _candidate(x, y, radius_m, length, rng, min_separation_m)
        target = origin + radius_m * offset
        if np.linalg.norm(target - origin) > radius_m + 1e-10:
            raise RuntimeError("Suchradius überschritten")
        position = tuple(float(v) for v in target)
        move_to(position)
        if settle_s:
            wait(settle_s)
        distance = float(measure_distance())
        if not math.isfinite(distance) or distance < 0:
            raise ValueError("Bildvergleich lieferte keinen gültigen Abstand")
        confirmed = False
        if distance <= threshold:
            if settle_s:
                wait(settle_s)
            second = float(measure_distance())
            if not math.isfinite(second) or second < 0:
                raise ValueError("Bestätigung lieferte keinen gültigen Abstand")
            confirmed = second <= threshold
            distance = (distance + second) / 2
        previous_best = min((t.distance for t in trials), default=math.inf)
        trials.append(Trial(position, distance))
        if confirmed:
            return SearchResult(True, trials[-1], tuple(trials))
        if math.isinf(previous_best) or distance < previous_best - max(1e-4, abs(previous_best) * 0.01):
            successes += 1
            failures = 0
        else:
            failures += 1
            successes = 0
        if successes >= 3:
            length = min(2.0, length * 2)
            successes = 0
        if failures >= 3:
            length = max(0.1, length / 2)
            failures = 0

    best = min(trials, key=lambda t: t.distance)
    if trials[-1].position_m != best.position_m:
        move_to(best.position_m)
    return SearchResult(False, best, tuple(trials))


def search_pose_visual(
    origin_m: tuple[float, float, float],
    move_to: Callable[[tuple[float, float, float]], None],
    measure: Callable[[], dict],
    lpips_threshold: float,
    *,
    read_position: Callable[[], tuple[float, float, float]] | None = None,
    move_roll: Callable[[float], None] | None = None,
    read_roll: Callable[[], float] | None = None,
    min_iou: float = 0.5,
    max_scale_error: float = 0.1,
    # Frame-to-frame centroid noise reached ±0.02 at a fixed pose.
    max_center_error: float = 0.03,
    max_trials: int = MAX_TRIALS,
    radius_m: float = DEFAULT_RADIUS_M,
    max_roll_deg: float = 15.0,
    should_stop: Callable[[], bool] | None = None,
    settle_s: float = 0.25,
    wait: Callable[[float], None] = time.sleep,
    seed: int | None = None,
    feature_adapter: Callable[[dict], tuple[float, float, float, float, float]] = default_visual_features,
    view_axis: tuple[float, float, float] | None = None,
    move_depth: Callable[[tuple[float, float, float]], None] | None = None,
    prior_distance_m: float = 0.10,
) -> SearchResult:
    """Compare visual errors and choose XYZ, radial, or wrist-roll probes.

    ``view_axis`` is the camera's viewing direction in the base frame (towards
    the object). With it, a size mismatch is corrected by one computed step
    along that axis instead of being learned from random base-frame probes.
    ``move_depth`` performs such a step and may relax the camera direction
    slightly; it defaults to ``move_to``.
    """
    if not 1 <= max_trials <= MAX_TRIALS or not 0 < radius_m <= MAX_RADIUS_M:
        raise ValueError("Ungültiges Suchbudget oder Suchradius")
    if not math.isfinite(max_roll_deg) or not (max_roll_deg == 0 or 2 <= max_roll_deg <= MAX_ROLL_DEG):
        raise ValueError("Rollradius muss 0 oder zwischen 2° und 90° liegen")
    if not all(math.isfinite(v) for v in (lpips_threshold, min_iou, max_scale_error, max_center_error, settle_s)):
        raise ValueError("Suchschwellen müssen endlich sein")
    if lpips_threshold < 0 or not 0 <= min_iou <= 1 or max_scale_error < 0 or max_center_error < 0 or settle_s < 0:
        raise ValueError("Ungültige Suchschwellen")
    origin = np.asarray(origin_m, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Ungültige Ursprungspose")
    axis: np.ndarray | None = None
    if view_axis is not None:
        axis = np.asarray(view_axis, dtype=float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-6:
            raise ValueError("Ungültige Blickachse")
        axis = axis / np.linalg.norm(axis)
    if not math.isfinite(prior_distance_m) or not 0.02 <= prior_distance_m <= 1.0:
        raise ValueError("Ungültiger angenommener Objektabstand")
    move_along_axis = move_depth if move_depth is not None else move_to
    rng = np.random.default_rng(seed)
    trials: list[Trial] = []
    rejected: list[np.ndarray] = []
    rejected_roll: list[float] = []
    roll_anchor: Trial | None = None
    orbit_anchor: Trial | None = None
    orbit_depth_axis: np.ndarray | None = None
    orbit_start_iteration: int | None = None
    origin_roll = float(read_roll()) if read_roll is not None else None
    if move_roll is not None and (origin_roll is None or not math.isfinite(origin_roll)):
        raise ValueError("Roll-Suche benötigt eine gültige Gelenkmessung")
    policy = VisualMatchPolicy(lpips_threshold, min_iou, max_scale_error,
                               max_center_error, feature_adapter)
    values = policy.values
    aligned = policy.aligned
    phase = policy.phase
    xyz_phase = policy.xyz_phase

    def unreachable_move(exc: Exception) -> bool:
        return any(message in str(exc) for message in (
            "XYZ-Ziel", "Kameraausrichtung lässt sich", "Kameraausrichtung blieb",
            "Kartesisches Ziel überschreitet Gelenkgrenzen", "Gelenksprung",
            "Einzelschritt größer", "SO-101 bewegte sich trotz zwei Nachkorrekturen nicht"))

    def estimate_depth_axis() -> np.ndarray | None:
        spatial = [trial for trial in trials if trial.roll_deg is None]
        if len(spatial) < 4:
            return None
        offsets = np.asarray([(np.asarray(t.position_m) - origin) / radius_m for t in spatial])
        scales = np.asarray([values(t.metrics)[LOG_SIZE] for t in spatial])
        if float(np.ptp(scales)) < 0.01:
            return None
        centered = offsets - offsets.mean(axis=0)
        gradient = np.linalg.lstsq(centered, scales - scales.mean(), rcond=None)[0]
        magnitude = float(np.linalg.norm(gradient))
        return gradient / magnitude if magnitude > 1e-4 else None

    def propose_orbit() -> np.ndarray:
        if orbit_anchor is None or orbit_depth_axis is None:
            raise RuntimeError("Keine radiale Suchrichtung aus Größenmessungen bestimmt")
        anchor = (np.asarray(orbit_anchor.position_m) - origin) / radius_m
        basis = np.eye(3)[int(np.argmin(np.abs(orbit_depth_axis)))]
        tangent_a = np.cross(orbit_depth_axis, basis)
        tangent_a /= np.linalg.norm(tangent_a)
        tangent_b = np.cross(orbit_depth_axis, tangent_a)
        # Small steps preserve the already matched mask while accumulating
        # parallax around the object over successive accepted anchors.
        step_m = min(0.003, max(0.0015, 0.15 * radius_m))
        step = step_m / radius_m
        pool_2d = rng.uniform(-step, step, (2048, 2))
        pool = anchor + pool_2d[:, :1] * tangent_a + pool_2d[:, 1:] * tangent_b
        pool = pool[np.linalg.norm(pool - anchor, axis=1) <= step]
        pool = pool[np.linalg.norm(pool, axis=1) <= 1]
        spatial = [trial for trial in trials if trial.roll_deg is None]
        offsets = np.asarray([(np.asarray(t.position_m) - origin) / radius_m for t in spatial])
        pool = pool[np.min(np.linalg.norm(pool[:, None] - offsets[None], axis=2), axis=1)
                    > 0.001 / radius_m]
        if rejected and len(pool):
            pool = pool[np.min(np.linalg.norm(pool[:, None] - np.asarray(rejected)[None], axis=2), axis=1)
                        > 0.003 / radius_m]
        if not len(pool):
            raise RuntimeError("Keine neue radiale Pose innerhalb des Suchradius")
        observations = np.asarray([values(t.metrics) for t in spatial])
        design = np.column_stack((np.ones(len(offsets)), offsets))
        coef = np.linalg.lstsq(design, observations, rcond=None)[0]
        prediction = np.column_stack((np.ones(len(pool)), pool)) @ coef
        travel = np.linalg.norm(pool - offsets[-1], axis=1)
        if len(spatial) < 4:
            # Explore both tangential directions before trusting LPIPS slopes.
            novelty = np.min(np.linalg.norm(pool[:, None] - offsets[None], axis=2), axis=1)
            objective = -novelty + 0.1 * travel
        else:
            objective = policy.candidate_cost(prediction, travel, "radial")
        return pool[int(np.argmin(objective))]

    def propose() -> np.ndarray:
        spatial = [trial for trial in trials if trial.roll_deg is None]
        offsets = np.asarray([(np.asarray(t.position_m) - origin) / radius_m for t in spatial])
        observations = np.asarray([values(t.metrics) for t in spatial])
        anchor_index = int(np.argmin(np.abs(observations[:, LOG_SIZE]) + 1 - observations[:, OVERLAP]
                                         + np.linalg.norm(observations[:, CENTER], axis=1)))
        stage = xyz_phase(observations[anchor_index])
        anchor = offsets[anchor_index]
        # Fit a local affine response, allowing noisy/underactuated axes.
        design = np.column_stack((np.ones(len(offsets)), offsets))
        weights = np.exp(-np.sum((offsets - anchor) ** 2, axis=1) / 0.6)
        coef = np.linalg.lstsq(design * weights[:, None], observations * weights[:, None], rcond=None)[0]

        def novel(candidate: np.ndarray) -> bool:
            return (np.linalg.norm(candidate) <= 1 and
                    np.min(np.linalg.norm(offsets - candidate, axis=1)) > 0.001 / radius_m and
                    all(np.linalg.norm(blocked - candidate) > 0.003 / radius_m for blocked in rejected))

        if stage == "depth" and len(spatial) >= 4:
            gradient = coef[1:, LOG_SIZE]
            if float(np.dot(gradient, gradient)) > 1e-5:
                # Preserve room inside the radius for later perspective moves.
                target_scale_error = math.copysign(0.5 * max_scale_error, observations[anchor_index, LOG_SIZE])
                correction = -(observations[anchor_index, LOG_SIZE] - target_scale_error) * gradient / np.dot(gradient, gradient)
                candidate = anchor + correction
                if novel(candidate):
                    return candidate

        if stage == "position" and len(spatial) >= 4:
            jacobian = coef[1:, CENTER].T
            # Suppress the learned depth axis while correcting image location.
            scale_gradient = coef[1:, LOG_SIZE]
            projection = np.eye(3)
            if np.linalg.norm(scale_gradient) > 1e-5:
                projection -= np.outer(scale_gradient, scale_gradient) / np.dot(scale_gradient, scale_gradient)
            correction = -projection @ np.linalg.pinv(jacobian @ projection, rcond=0.05) @ observations[anchor_index, CENTER]
            magnitude = np.linalg.norm(correction)
            if magnitude > 0:
                correction *= min(1, 0.3 / magnitude)
                candidate = anchor + correction
                if novel(candidate):
                    return candidate
        pool = rng.uniform(-1, 1, (4096, 3))
        pool = pool[np.linalg.norm(pool, axis=1) <= 1]
        pool = pool[np.min(np.linalg.norm(pool[:, None] - offsets[None], axis=2), axis=1) > 0.001 / radius_m]
        if rejected:
            pool = pool[np.min(np.linalg.norm(pool[:, None] - np.asarray(rejected)[None], axis=2), axis=1)
                        > 0.003 / radius_m]
        pool = pool[np.linalg.norm(pool - anchor, axis=1) <= 0.5]
        if not len(pool):
            raise RuntimeError("Keine neue Pose innerhalb des Suchradius")
        prediction = np.column_stack((np.ones(len(pool)), pool)) @ coef
        travel = np.linalg.norm(pool - offsets[-1], axis=1)
        objective = policy.candidate_cost(prediction, travel, "xyz", xyz_phase=stage)
        # Do not trust long extrapolations from only a few camera measurements.
        objective += 0.03 * np.minimum(travel, 1) ** 2
        return pool[int(np.argmin(objective))]

    def visibility_measurement() -> dict | None:
        try:
            return measure()
        except ValueError as exc:
            if "Objekt im aktuellen Kamerabild nicht segmentiert" not in str(exc):
                raise
            return None

    def visible_enough(metrics: dict) -> bool:
        # A few edge pixels are tolerated, but an otherwise good score must
        # not certify a substantially cropped object as a matched view.
        return (not metrics.get("objectClipped", False)
                or float(metrics.get("borderContactFraction", 1.0)) <= 0.15)

    def reference_distance_m(known: list[tuple[tuple[float, float, float], dict | None]]) -> float:
        """Camera-object distance of the reference view, from the pinhole model.

        Apparent linear size is inversely proportional to distance, so
        ``1 / scaleRatio = (D - t) / d_ref`` is linear in the position ``t``
        along the viewing axis. Two visible views at different ``t`` give
        ``d_ref = -1 / slope``; otherwise the prior distance is used.
        """
        samples = [(float(np.dot(np.asarray(position) - origin, axis)), 1 / float(metrics["scaleRatio"]))
                   for position, metrics in known
                   if metrics and visible_enough(metrics) and float(metrics.get("scaleRatio", 0)) > 0]
        if len(samples) >= 2:
            along, inverse_scale = np.asarray(samples).T
            if float(np.ptp(along)) >= 0.002:
                slope = float(np.polyfit(along, inverse_scale, 1)[0])
                if slope < 0 and 0.03 <= -1 / slope <= 0.5:
                    return -1 / slope
        return prior_distance_m

    def depth_step_offset(position: tuple[float, float, float], metrics: dict,
                          known: list[tuple[tuple[float, float, float], dict | None]]) -> np.ndarray | None:
        """Normalized offset of one step along the viewing axis to the reference size."""
        if axis is None or not metrics or float(metrics.get("scaleRatio", 0)) <= 0:
            return None
        scale = float(metrics["scaleRatio"])
        clipped_close = not visible_enough(metrics) and scale > 1
        if abs(math.log(scale)) <= max_scale_error and not clipped_close:
            return None
        # Moving by delta towards the object changes 1/scale by -delta/d_ref.
        delta = reference_distance_m(known) * (1 / scale - 1)
        if clipped_close:
            delta = min(delta, -0.004)  # A cropped mask understates the size.
        delta = float(np.clip(delta, -0.02, 0.02))
        start = np.asarray(position, dtype=float) - origin
        for _ in range(6):
            if abs(delta) < 0.002:
                return None
            candidate = start + delta * axis
            if np.linalg.norm(candidate) <= radius_m * 0.999:
                return candidate / radius_m
            delta *= 0.6
        return None

    # A partially visible start is a poor basis for size and LPIPS. Explore
    # short Cartesian moves before the ordinary matching budget. Keep the
    # original origin/radius and count these probes against max_trials.
    start_view = visibility_measurement()
    start_position = tuple(float(v) for v in origin)
    visibility_attempts = 0
    if start_view is None or not visible_enough(start_view):
        best_view = start_view
        best_position = start_position
        def visibility_rank(metrics: dict | None) -> tuple[float, float]:
            if metrics is None:
                return (math.inf, math.inf)
            return (float(metrics.get("borderContactFraction", 1.0)),
                    float(metrics.get("centerDistance", 1.0)))

        # An enlarged, cropped object means the camera is too close. Back away
        # along the viewing axis first; base-frame probes rarely point there.
        if axis is not None and start_view is not None and float(start_view.get("scaleRatio", 0)) > 1:
            known_views = [(start_position, start_view)]
            current_position, current_view = start_position, start_view
            for _ in range(2):
                if visibility_attempts >= min(6, max_trials - 1):
                    break
                step = depth_step_offset(current_position, current_view, known_views)
                if step is None:
                    break
                if should_stop and should_stop():
                    raise RuntimeError("Posensuche gestoppt")
                target = origin + radius_m * step
                visibility_attempts += 1
                try:
                    move_along_axis(tuple(float(v) for v in target))
                except (RuntimeError, ValueError) as exc:
                    if unreachable_move(exc):
                        break
                    raise
                if settle_s:
                    wait(settle_s)
                actual = np.asarray(read_position() if read_position else target, dtype=float)
                if actual.shape != (3,) or not np.isfinite(actual).all() or np.linalg.norm(actual - origin) > radius_m + 1e-6:
                    raise RuntimeError("Tiefenschritt überschritt den Suchradius")
                candidate = visibility_measurement()
                if candidate is None:
                    break
                current_position, current_view = tuple(float(v) for v in actual), candidate
                known_views.append((current_position, candidate))
                if visibility_rank(candidate) < visibility_rank(best_view):
                    best_view, best_position = candidate, current_position
                if visible_enough(candidate):
                    break

        step_m = min(0.004, radius_m * 0.2)
        for probe_axis in range(3):
            for sign in (1, -1):
                target = origin.copy()
                target[probe_axis] += sign * step_m
                # Follow a direction while the cropped edge improves. A single
                # 4 mm probe can be too short to bring the object fully inside.
                for _ in range(3):
                    if (visibility_attempts >= min(6, max_trials - 1) or np.linalg.norm(target - origin) > radius_m
                            or (best_view is not None and visible_enough(best_view))):
                        break
                    if should_stop and should_stop():
                        raise RuntimeError("Posensuche gestoppt")
                    visibility_attempts += 1
                    try:
                        move_to(tuple(float(v) for v in target))
                    except (RuntimeError, ValueError) as exc:
                        if unreachable_move(exc):
                            break
                        raise
                    if settle_s:
                        wait(settle_s)
                    actual = np.asarray(read_position() if read_position else target, dtype=float)
                    if actual.shape != (3,) or not np.isfinite(actual).all() or np.linalg.norm(actual - origin) > radius_m + 1e-6:
                        raise RuntimeError("Sichtbarkeitsprobe überschritt den Suchradius")
                    candidate = visibility_measurement()
                    if read_position is not None and np.linalg.norm(actual - target) > 0.005:
                        # A large physical miss invalidates the probe direction.
                        # Do not learn from it or send another exploratory move.
                        view = candidate if candidate is not None else best_view
                        if view is None:
                            trial = Trial(tuple(float(v) for v in actual), 1.0, None, "visibility")
                        else:
                            trial = Trial(tuple(float(v) for v in actual),
                                          policy.score(values(view), "xyz"), view, "visibility")
                        return SearchResult(False, trial, (trial,),
                                            stop_reason="Sichtbarkeitsbewegung verfehlte ihr XYZ-Ziel um mehr als 5 mm")
                    improved = visibility_rank(candidate) < visibility_rank(best_view)
                    if improved:
                        best_view = candidate
                        best_position = tuple(float(v) for v in actual)
                    if candidate is not None and visible_enough(candidate):
                        break
                    if not improved or np.linalg.norm(actual - target) > step_m * 0.75:
                        break
                    target = actual.copy()
                    target[probe_axis] += sign * step_m
                if best_view is not None and visible_enough(best_view):
                    break
            if best_view is not None and visible_enough(best_view):
                break
        if read_position is None or math.dist(read_position(), best_position) > 0.001:
            try:
                move_to(best_position)
            except (RuntimeError, ValueError) as exc:
                if not unreachable_move(exc):
                    raise
                if best_view is None:
                    trial = Trial(start_position, 1.0, None, "visibility")
                    return SearchResult(False, trial, (trial,),
                                        stop_reason="Objekt nicht segmentiert und Ausgangspose nicht sicher erreichbar")
                trial = Trial(best_position, policy.score(values(best_view), "xyz"), best_view, "position")
                return SearchResult(False, trial, (trial,), stop_reason="Sichtbare Ausgangspose nicht sicher erreichbar")
            if read_position is not None and math.dist(read_position(), best_position) > 0.001:
                trial = Trial(best_position, policy.score(values(best_view), "xyz") if best_view else 1.0,
                              best_view, "visibility")
                return SearchResult(False, trial, (trial,),
                                    stop_reason="Beste Sichtbarkeitsprobe wurde nicht erreicht")
        if best_view is None:
            trial = Trial(start_position, 1.0, None, "visibility")
            return SearchResult(False, trial, (trial,), stop_reason="Objekt nach Sichtbarkeitsproben nicht segmentiert")
        start_view, start_position = best_view, best_position
        if not visible_enough(start_view):
            # Cropping makes apparent size and LPIPS unreliable. Do not feed
            # that view to the ordinary depth/perspective optimizer.
            trial = Trial(start_position, policy.score(values(start_view), "xyz"), start_view, "visibility")
            return SearchResult(False, trial, (trial,),
                                stop_reason="Objekt bleibt am Bildrand abgeschnitten; keine sichere Sichtbarkeitskorrektur")

    # Search order for each trial:
    # 1. Compare limit violations and choose a movement kind.
    # 2. Propose a new roll angle, radial view, or XYZ position.
    # 3. Move, acquire a fresh image, and confirm a possible match.
    # 4. Update the local depth/orbit estimate from accepted measurements.
    probes = [(np.asarray(start_position) - origin) / radius_m,
              *(np.eye(3)[i] * 0.2 for i in range(3))]
    initial_view_pending = visibility_attempts == 0
    missed_xyz_targets = 0
    stop_reason = None
    for _ in range(max_trials * 4):
        iteration = len(trials)
        if iteration >= max_trials - visibility_attempts:
            break
        if should_stop and should_stop():
            raise RuntimeError("Posensuche gestoppt")
        spatial = [trial for trial in trials if trial.roll_deg is None]
        roll_target = None
        latest_phase = phase(values(trials[-1].metrics)) if trials else "position"
        # A perspective deficit gets a joint-only roll probe first. Once XYZ
        # samples reveal the depth direction, alternate roll with radial views.
        if max_roll_deg > 0 and move_roll is not None and origin_roll is not None and spatial:
            roll_anchor = trials[-1] if latest_phase == "perspective" else None
        else:
            roll_anchor = None
        try_roll = (roll_anchor is not None and
                    (orbit_depth_axis is None or
                     (orbit_start_iteration is not None and
                      (len(trials) - orbit_start_iteration) % 2 == 0)))
        if try_roll:
            tried = [origin_roll, *rejected_roll, *(trial.roll_deg for trial in trials if trial.roll_deg is not None)]
            steps = sorted({min(max_roll_deg, value) for value in
                            (2.0, max_roll_deg / 3, 2 * max_roll_deg / 3, max_roll_deg)})
            for step in steps:
                for sign in (1, -1):
                    candidate = origin_roll + sign * step
                    if all(abs(candidate - previous) >= 1 for previous in tried):
                        roll_target = candidate
                        break
                if roll_target is not None:
                    break
            if roll_target is None:
                roll_anchor = None
        is_orbit = roll_target is None and orbit_anchor is not None and latest_phase == "perspective" and orbit_depth_axis is not None
        depth_move = False
        depth_offset = None
        if roll_target is None and not is_orbit and axis is not None and spatial:
            # A dominant size error is corrected along the viewing axis by the
            # pinhole estimate before any other XYZ proposal.
            anchor_trial = min(spatial, key=lambda t: (abs(values(t.metrics)[LOG_SIZE]) + 1 - values(t.metrics)[OVERLAP]
                                                       + float(np.linalg.norm(values(t.metrics)[CENTER]))))
            anchor_vector = values(anchor_trial.metrics)
            too_close_and_cropped = (not visible_enough(anchor_trial.metrics)
                                     and float(anchor_trial.metrics.get("scaleRatio", 0)) > 1)
            if xyz_phase(anchor_vector) == "depth" or too_close_and_cropped:
                known_views = [(start_position, start_view), *((t.position_m, t.metrics) for t in spatial)]
                depth_offset = depth_step_offset(anchor_trial.position_m, anchor_trial.metrics, known_views)
                if depth_offset is not None:
                    existing = np.asarray([(np.asarray(t.position_m) - origin) / radius_m for t in spatial])
                    if (np.min(np.linalg.norm(existing - depth_offset, axis=1)) <= 0.001 / radius_m
                            or any(np.linalg.norm(blocked - depth_offset) <= 0.003 / radius_m for blocked in rejected)):
                        depth_offset = None
        if roll_target is not None:
            offset = None
        elif depth_offset is not None:
            offset = depth_offset
            depth_move = True
        elif is_orbit:
            try:
                offset = propose_orbit()
            except RuntimeError:
                break
        else:
            spatial_iteration = len(spatial)
            probe = probes[spatial_iteration] if spatial_iteration < len(probes) else None
            if spatial_iteration == 2 and len(spatial) == 2:
                before, after = (values(trial.metrics) for trial in spatial)
                change = after[CENTER] - before[CENTER]
                if (after[OVERLAP] > before[OVERLAP] and np.linalg.norm(change) > 0.005
                        and np.linalg.norm(after[CENTER]) < 0.9 * np.linalg.norm(before[CENTER])):
                    # Continue a successful first probe before spending two more
                    # trials estimating axes that may be irrelevant to this view.
                    gain = -float(np.dot(after[CENTER], change)) / float(np.dot(change, change))
                    step = np.clip(gain, 0.5, 4.0) * (np.asarray(spatial[1].position_m) - np.asarray(spatial[0].position_m))
                    guided = np.asarray(spatial[1].position_m) + step
                    if np.linalg.norm(guided - origin) <= radius_m:
                        probe = (guided - origin) / radius_m
            offset = probe if probe is not None and all(np.linalg.norm(probe - blocked) > 0.003 / radius_m
                                                        for blocked in rejected) else propose()
        target = tuple(float(v) for v in (roll_anchor.position_m if roll_target is not None else origin + radius_m * offset))
        try:
            if roll_target is None and move_roll is not None and origin_roll is not None and abs(read_roll() - origin_roll) > 1:
                move_roll(origin_roll)
            # A roll probe is a joint-only command at the current pose. Sending
            # the same XYZ target through IK can undo the desired wrist motion.
            if roll_target is None or not trials or math.dist(trials[-1].position_m, target) > 0.001:
                (move_along_axis if depth_move else move_to)(target)
            if roll_target is not None:
                move_roll(roll_target)
        except (RuntimeError, ValueError) as exc:
            missed_target = ("SO-101 bewegte sich trotz zwei Nachkorrekturen nicht" in str(exc)
                             or "SO-101 erreichte das XYZ-Ziel" in str(exc))
            if any(message in str(exc) for message in ("XYZ-Ziel ist mit der SO-101-Kinematik nicht erreichbar",
                                                     "XYZ-Ziel mit höchstens",
                                                     "Kameraausrichtung lässt sich bei dieser Bewegung nicht halten",
                                                     "Kartesisches Ziel überschreitet Gelenkgrenzen", "Roll-Ziel")) or missed_target:
                if missed_target:
                    missed_xyz_targets += 1
                    if missed_xyz_targets >= 3:
                        stop_reason = "Drei XYZ-Ziele ohne messbare Bewegung; Suchrichtung blockiert"
                        break
                    if read_position is not None:
                        actual = np.asarray(read_position(), dtype=float)
                        if actual.shape != (3,) or not np.isfinite(actual).all() or np.linalg.norm(actual - origin) > radius_m + 1e-6:
                            raise RuntimeError("Gemessene Endeffektorpose liegt außerhalb des Suchradius") from exc
                if roll_target is None:
                    rejected.append(np.asarray(offset))
                else:
                    rejected_roll.append(roll_target)
                continue
            raise
        missed_xyz_targets = 0
        if settle_s:
            wait(settle_s)
        position = tuple(float(v) for v in (read_position() if read_position else target))
        actual = np.asarray(position)
        if actual.shape != (3,) or not np.isfinite(actual).all() or np.linalg.norm(actual - origin) > radius_m + 1e-6:
            raise RuntimeError("Gemessene Endeffektorpose ist ungültig oder außerhalb des Suchradius")
        if roll_target is None and any(np.linalg.norm(actual - np.asarray(t.position_m)) < 0.001 and t.roll_deg is None for t in trials):
            rejected.append(np.asarray(offset))
            continue
        # Scores and match criteria are centralized in VisualMatchPolicy. In
        # particular, a roll probe uses only the perceptual-distance feature.
        def view_measurement() -> dict | None:
            nonlocal initial_view_pending
            if not trials and initial_view_pending and math.dist(position, start_position) < 0.001:
                result = start_view
                initial_view_pending = False
            else:
                result = visibility_measurement()
            if result is None:
                return None
            if not trials and math.dist(position, start_position) < 0.001:
                return result  # A partial start is still a usable search signal.
            if visible_enough(result):
                return result
            return None

        def return_to_visible_view() -> bool:
            if not trials:
                raise ValueError("Objekt ist schon in der Startansicht abgeschnitten oder nicht sichtbar")
            if roll_target is None:
                rejected.append(np.asarray(offset))
            else:
                rejected_roll.append(roll_target)
            previous = trials[-1]
            if math.dist(position, previous.position_m) > 0.001:
                try:
                    move_to(previous.position_m)
                except (RuntimeError, ValueError) as exc:
                    if unreachable_move(exc):
                        return False
                    raise
                if read_position is not None and math.dist(read_position(), previous.position_m) > 0.001:
                    return False
            if move_roll is not None and origin_roll is not None:
                previous_roll = previous.roll_deg if previous.roll_deg is not None else origin_roll
                if abs(read_roll() - previous_roll) > 1:
                    move_roll(previous_roll)
            return True

        metrics = view_measurement()
        # A mask touching the image edge underestimates apparent size and
        # distorts LPIPS. Return to the last visible camera pose before trying
        # another direction; do not teach the local model from this view.
        if metrics is None:
            if not return_to_visible_view():
                stop_reason = "Sichtbare Pose nach abgeschnittenem Bild nicht sicher erreichbar"
                break
            continue
        v = values(metrics)
        stage = phase(v)
        confirmed = False
        motion = "roll" if roll_target is not None else "radial" if is_orbit else "xyz"
        candidate_match = visible_enough(metrics) and policy.accepts(v, motion)
        if candidate_match:
            if settle_s:
                wait(settle_s)
            second = view_measurement()
            if second is None:
                if not return_to_visible_view():
                    stop_reason = "Sichtbare Pose nach abgeschnittenem Bild nicht sicher erreichbar"
                    break
                continue
            v2 = values(second)
            confirmed = visible_enough(second) and policy.accepts(v2, motion)
            metrics = second
            v = v2
            stage = phase(v2)
        score = policy.score(v, motion)
        trial = Trial(position, score, metrics,
                      "perspective" if roll_target is not None or is_orbit else stage,
                      float(read_roll()) if roll_target is not None else None)
        trials.append(trial)
        if orbit_anchor is None and not confirmed:
            aligned_trials = [item for item in trials if item.roll_deg is None and aligned(values(item.metrics))]
            learned_axis = estimate_depth_axis()
            # Roll needs no depth calibration. If XYZ alignment produced enough
            # observations, the same data also support a local orbit.
            if aligned_trials:
                orbit_anchor = min(aligned_trials, key=lambda item: values(item.metrics)[PERSPECTIVE])
                orbit_depth_axis = learned_axis
                orbit_start_iteration = len(trials)
        elif orbit_anchor is not None and aligned(v) and v[PERSPECTIVE] < values(orbit_anchor.metrics)[PERSPECTIVE] - 0.005:
            orbit_anchor = trial
        if confirmed:
            return SearchResult(True, trials[-1], tuple(trials))
        if roll_target is None:
            # Do not drift away from a near match: a probe that clearly worsens
            # image position, size or overlap is measured, then undone, so the
            # next proposal starts from the best view again.
            spatial_now = [item for item in trials if item.roll_deg is None and item.metrics]
            best_spatial = min(spatial_now, key=lambda item: geometry_error(values(item.metrics)))
            if (best_spatial is not trial
                    and geometry_error(v) > geometry_error(values(best_spatial.metrics)) + DRIFT_MARGIN):
                try:
                    move_to(best_spatial.position_m)
                except (RuntimeError, ValueError) as exc:
                    if not unreachable_move(exc):
                        raise
    if not trials:
        raise RuntimeError("Keine erreichbare Suchpose gefunden")
    if orbit_anchor is not None:
        perspective_trials = [trial for trial in trials if trial.roll_deg is not None
                              or aligned(values(trial.metrics))]
        best = min(perspective_trials, key=lambda t: (values(t.metrics)[PERSPECTIVE], t.distance))
    else:
        best = min(trials, key=lambda t: (np.linalg.norm(values(t.metrics)[CENTER])
                                         + abs(values(t.metrics)[LOG_SIZE])
                                         + 1 - values(t.metrics)[OVERLAP]))
    restored_best = True
    if trials[-1].position_m != best.position_m:
        try:
            move_to(best.position_m)
        except (RuntimeError, ValueError) as exc:
            if not unreachable_move(exc):
                raise
            stop_reason = "Beste gemessene Pose konnte nicht sicher wieder angefahren werden"
            restored_best = False
    if restored_best and move_roll is not None and origin_roll is not None:
        desired_roll = best.roll_deg if best.roll_deg is not None else origin_roll
        if abs(read_roll() - desired_roll) > 1:
            move_roll(desired_roll)
    return SearchResult(False, best, tuple(trials), stop_reason=stop_reason)


@dataclass(frozen=True)
class DemoAction:
    timestamp_s: float
    joints: tuple[float, ...]
    observed_joints: tuple[float, ...]


def load_demo_actions(
    dataset_dir: Path, start_s: float, end_s: float, episode_index: int = 0
) -> tuple[DemoAction, ...]:
    """Load a selected time interval from one LeRobot episode's action parquet."""
    import polars as pl

    if not (0 <= start_s < end_s) or episode_index < 0:
        raise ValueError("Ungültiges Zeitintervall")
    files = sorted((dataset_dir / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError("Keine LeRobot-Aktionen im Datensatz gefunden")
    frames = pl.concat([pl.read_parquet(p).select("episode_index", "timestamp", "action", "observation.state") for p in files])
    frames = frames.filter(
        (pl.col("episode_index") == episode_index) & (pl.col("timestamp") >= start_s)
        & (pl.col("timestamp") <= end_s)
    ).sort("timestamp")
    actions = tuple(DemoAction(float(row["timestamp"]), tuple(float(v) for v in row["action"]),
                               tuple(float(v) for v in row["observation.state"]))
                    for row in frames.iter_rows(named=True))
    if not actions:
        raise ValueError("Keine Aktionen im gewählten Zeitintervall")
    return actions


def replay_relative_plan(
    search: SearchResult | None,
    actions: tuple[DemoAction, ...],
    plan: dict,
    send_action: Callable[[tuple[float, ...]], None],
    current_joints: Callable[[], tuple[float, ...]],
    *,
    wait: Callable[[float], None] = time.sleep,
    should_stop: Callable[[], bool] | None = None,
    settle_grip: bool = False,
) -> int:
    """Send a preflighted relative IK plan at demonstration timestamps.

    ``search`` may be None to replay from the current pose without a visual
    match; the plan is relative to the measured start joints either way.
    """
    if search is not None and not search.matched:
        raise ValueError("Keine passende Pose gefunden")
    if not actions:
        raise ValueError("Keine Demonstrationsaktionen gewählt")
    targets = plan.get("actions")
    if not isinstance(targets, list) or len(targets) != len(actions):
        raise ValueError("Relative Demo-Planung ist unvollständig")
    waypoints = plan.get("pre_action_waypoints", {})
    if not isinstance(waypoints, dict):
        raise ValueError("Relative Demo-Zwischenschritte sind ungültig")
    actual = np.asarray(current_joints(), dtype=float)
    planned_start = np.asarray(plan.get("start_joints"), dtype=float)
    if actual.shape != (6,) or planned_start.shape != (6,) or not np.isfinite(actual).all():
        raise ValueError("Ungültiger Gelenkzustand")
    if not np.isfinite(planned_start).all() or np.max(np.abs(actual - planned_start)) > 2.0:
        raise ValueError("Roboter hat die geplante Startpose verlassen")
    grip_start = None
    grip_target = None
    grip_release = None
    if settle_grip:
        openings = [float(target[5]) for target in targets]
        first_opening = float(planned_start[5])
        minimum = min(openings)
        if first_opening - minimum >= 12:
            grip_start = next(i for i, opening in enumerate(openings) if opening < first_opening - 2)
            grip_target = minimum
            for i in range(grip_start + 1, len(openings)):
                if openings[i] > minimum + 5 and openings[i] > openings[i - 1] + 1:
                    grip_release = i
                    break

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise RuntimeError("Demonstrationsbewegung gestoppt")

    def await_body(target: tuple[float, ...]) -> None:
        deadline = time.monotonic() + 3
        error = float("inf")
        while time.monotonic() < deadline:
            check_stop()
            error = max(abs(a - b) for a, b in zip(current_joints()[:5], target[:5]))
            if error <= 2:
                return
            wait(0.08)
        raise RuntimeError(f"Arm erreichte die Greifpose vor dem Schließen nicht (Abweichung {error:.1f}°; "
                           f"Ziel {tuple(round(v, 1) for v in target[:5])}; "
                           f"Ist {tuple(round(v, 1) for v in current_joints()[:5])})")

    def close_at_pose(body: tuple[float, ...]) -> None:
        assert grip_target is not None
        await_body(body)
        opening = float(current_joints()[5])
        while opening - grip_target > 0.5:
            check_stop()
            opening = max(grip_target, opening - 7)
            send_action((*body[:5], opening))
            wait(0.08)
        deadline = time.monotonic() + 4
        last_opening = float("inf")
        contact_reads = 0
        while time.monotonic() < deadline:
            check_stop()
            measured = current_joints()[5]
            if measured <= grip_target + 12:
                return
            # A grasped object can stop the fingers before the commanded
            # closed angle. The source demo itself settles around 17 degrees.
            contact_reads = contact_reads + 1 if measured <= 25 and abs(measured - last_opening) < 0.3 else 0
            if contact_reads >= 5:
                return
            last_opening = measured
            wait(0.08)
        raise RuntimeError("Greifer hat vor der Armbewegung nicht geschlossen")

    start = time.monotonic()
    first_time = actions[0].timestamp_s
    grip_done = False
    for index, (item, target) in enumerate(zip(actions, targets)):
        check_stop()
        delay = item.timestamp_s - first_time - (time.monotonic() - start)
        if delay > 0:
            wait(delay)
        check_stop()
        for waypoint in waypoints.get(str(index), []):
            if len(waypoint) != 6:
                raise ValueError("Relative Demo-Zwischenschritt ist ungültig")
            send_action(tuple(waypoint))
            wait(0.15)
            check_stop()
            start = time.monotonic() - (item.timestamp_s - first_time)
        if grip_start is not None and index == grip_start:
            held = (*tuple(target)[:5], float(current_joints()[5]))
            send_action(held)
            close_at_pose(held)
            grip_done = True
            # Keep the recorded motion timing after the gripper has closed.
            start = time.monotonic() - (item.timestamp_s - first_time)
        if grip_release is not None and index >= grip_release:
            grip_done = False
        if grip_done:
            target = (*tuple(target)[:5], grip_target)
        send_action(tuple(target))
    return len(actions)
