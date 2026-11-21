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
MAX_RADIUS_M = 0.03


@dataclass(frozen=True)
class Trial:
    position_m: tuple[float, float, float]
    distance: float  # e.g. LPIPS: smaller is more similar


@dataclass(frozen=True)
class SearchResult:
    matched: bool
    best: Trial
    trials: tuple[Trial, ...]
    best_joints: tuple[float, ...] | None = None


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
    radius_m: float = MAX_RADIUS_M,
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
    search: SearchResult,
    actions: tuple[DemoAction, ...],
    plan: dict,
    send_action: Callable[[tuple[float, ...]], None],
    current_joints: Callable[[], tuple[float, ...]],
    *,
    wait: Callable[[float], None] = time.sleep,
    should_stop: Callable[[], bool] | None = None,
) -> int:
    """Send a preflighted relative IK plan at demonstration timestamps."""
    if not search.matched:
        raise ValueError("Keine passende Pose gefunden")
    if not actions:
        raise ValueError("Keine Demonstrationsaktionen gewählt")
    targets = plan.get("actions")
    if not isinstance(targets, list) or len(targets) != len(actions):
        raise ValueError("Relative Demo-Planung ist unvollständig")
    actual = np.asarray(current_joints(), dtype=float)
    planned_start = np.asarray(plan.get("start_joints"), dtype=float)
    if actual.shape != (6,) or planned_start.shape != (6,) or not np.isfinite(actual).all():
        raise ValueError("Ungültiger Gelenkzustand")
    if not np.isfinite(planned_start).all() or np.max(np.abs(actual - planned_start)) > 2.0:
        raise ValueError("Roboter hat die geplante Startpose verlassen")
    start = time.monotonic()
    first_time = actions[0].timestamp_s
    for item, target in zip(actions, targets):
        if should_stop is not None and should_stop():
            raise RuntimeError("Demonstrationsbewegung gestoppt")
        delay = item.timestamp_s - first_time - (time.monotonic() - start)
        if delay > 0:
            wait(delay)
        if should_stop is not None and should_stop():
            raise RuntimeError("Demonstrationsbewegung gestoppt")
        send_action(tuple(target))
    return len(actions)
