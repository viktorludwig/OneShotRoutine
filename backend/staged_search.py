"""Three-stage view search: focus, perspective, depth — repeated until all match.

1. **Focus** (centroid, visibility): visual servoing moves the object to its
   location in the reference frame. While it touches the image edge, every
   step also backs away along the viewing axis.
2. **Perspective** (LPIPS, IoU): the camera orbits up/down around the object
   (elevation about the horizontal axis through it) and rolls the wrist. A
   pattern search keeps moves that improve the view and undoes the others,
   halving the step when no direction helps. A horizontal orbit is not
   possible: with five joints the viewing axis always lies in the vertical
   plane through the base, so the horizontal viewing angle follows from the
   object's position and is already set while focusing (the arm turns about
   its base to centre the object).
3. **Depth** (size, IoU): visual servoing along the viewing axis to the
   reference size, keeping the object at its image location.

After a cycle, all criteria are checked again; only violated stages run in the
next cycle. The search ends with a confirmed match, when a whole cycle brings
no improvement, or when the measurement/time budget is used up. Without a
match the arm returns to the best measured view (exact joint pose).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from backend.pose_search import SearchResult, Trial
from backend.visual_servo import (PRIOR_REFERENCE_DISTANCE_M, ServoModel, is_motion_limit, servo_to_reference,
                                  visible)


# Object not recognised at the reference pose: look from up to 10 cm further back.
RETREAT_MAX_M = 0.10
RETREAT_STEP_M = 0.02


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
    clock: Callable[[], float] = time.monotonic,
) -> SearchResult:
    model = model if model is not None else ServoModel()
    origin = np.asarray(robot.position(), dtype=float)
    started = clock()
    trials: list[Trial] = []
    trial_joints: list[tuple[float, ...]] = []
    note = log or (lambda *_args, **_kwargs: None)

    def check_stop() -> None:
        if should_stop is not None and should_stop():
            raise RuntimeError("Posensuche gestoppt")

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

    def shape_iou_ok(m: dict) -> bool:
        """IoU judged without the size error that the depth stage fixes later.

        A size ratio s caps the IoU at min(s, 1/s)²; dividing by that cap
        leaves the part of the overlap that perspective can still improve.
        """
        if m.get("iou") is None:
            return False
        cap = min(m["scaleRatio"], 1 / m["scaleRatio"]) ** 2
        return min(1.0, m["iou"] / max(cap, 1e-3)) >= min_iou

    def match(m: dict) -> bool:
        return centred(m) and size_ok(m) and perspective_ok(m) and iou_ok(m)

    def unmet_criteria(m: dict) -> str:
        """Which tolerance the best view missed, e.g. "IoU 0,89 < 0,90"."""
        parts = []
        if not visible(m):
            parts.append("Objekt am Bildrand")
        offset = math.hypot(m["centerDx"], m["centerDy"])
        if offset > center_tolerance:
            parts.append(f"Bildversatz {offset:.3f} > {center_tolerance:.3f}")
        if not size_ok(m):
            parts.append(f"Größe {m['scaleRatio']:.2f} (Toleranz ±{max_scale_error:.2f})")
        if not perspective_ok(m):
            parts.append(f"LPIPS {(m.get('lpips') or 1.0):.3f} > {lpips_threshold:.3f}")
        if not iou_ok(m):
            parts.append(f"IoU {(m.get('iou') or 0.0):.2f} < {min_iou:.2f}")
        return ", ".join(parts).replace(".", ",")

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

        The user's tolerances only decide when a view is acceptable; with loose
        settings a view with size 0.88 and IoU 0.62 counted as a match and the
        search stopped there. Polishing drives this score down instead.
        """
        if m is None:
            return math.inf
        lpips = m["lpips"] if m.get("lpips") is not None else 1.0
        return (math.hypot(m["centerDx"], m["centerDy"]) / 0.03 + abs(math.log(m["scaleRatio"])) / 0.05
                + lpips / max(lpips_threshold, 0.05) + (1 - (m.get("iou") or 0.0)) / 0.2
                + (0.0 if visible(m) else 10.0))

    def perspective_score(m: dict) -> float:
        lpips = m["lpips"] if m.get("lpips") is not None else 1.0
        cap = min(m["scaleRatio"], 1 / m["scaleRatio"]) ** 2
        shape_iou = min(1.0, (m.get("iou") or 0.0) / max(cap, 1e-3))
        return lpips + 0.3 * (1 - shape_iou) + (0.0 if visible(m) else 1.0)

    # --- measurements -----------------------------------------------------
    def measure_now(phase: str) -> dict | None:
        check_stop()
        if not budget_left():
            raise SearchBudgetExhausted()
        try:
            metrics = measure()
        except ValueError as exc:
            if "nicht segmentiert" not in str(exc):
                raise
            return None
        position = tuple(float(v) for v in robot.position())
        joints = tuple(float(v) for v in robot.joints())
        trials.append(Trial(position, overall_score(metrics), metrics, phase, joints[4]))
        trial_joints.append(joints)
        return metrics

    def best_index() -> int:
        return min(range(len(trials)), key=lambda index: trials[index].distance)

    pan_center = tuple(robot.pan_axis()) if robot.pan_axis is not None else (0.0, 0.0)
    search_start_roll = float(robot.joints()[4])
    search_start_axis = np.asarray(robot.camera_axis(), dtype=float)

    def servo(mode: str, max_steps: int, center_goal: float | None = None,
              size_goal: float | None = None) -> dict | None:
        robot.lock_orientation()
        phase_name = "focus" if mode == "focus" else "depth"

        def servo_measure() -> dict:
            metrics = measure_now(phase_name)
            if metrics is None:
                raise ValueError("Objekt im aktuellen Kamerabild nicht segmentiert")
            return metrics

        def move_inside(position: tuple[float, float, float]) -> None:
            if float(np.linalg.norm(np.asarray(position) - origin)) > limits.radius_m:
                raise RuntimeError("XYZ-Ziel außerhalb des Suchradius")
            robot.move_to(position)

        result = servo_to_reference(
            tuple(robot.position()), move_inside, servo_measure, robot.position,
            view_axis=robot.camera_axis(), model=model, mode=mode, read_axis=robot.camera_axis,
            radius_m=0.3,  # The search radius around the start is enforced in move_inside.
            # Depth aims at half the tolerance so the IoU is not capped by a
            # size error just inside the limit.
            max_steps=max_steps, center_tolerance=center_goal or center_tolerance,
            scale_tolerance=size_goal or (max_scale_error / 2 if mode != "focus" else max_scale_error),
            should_stop=should_stop, measurement_budget=budget_left, pan_axis_xy=pan_center,
        )
        note("search_phase", phase=phase_name, aligned=result.aligned, stopReason=result.stop_reason,
             steps=len(result.steps), metrics=result.metrics)
        return result.metrics

    def perspective(current: dict, strict: bool = False, improve: bool = False) -> dict:
        """Pattern search over orbit azimuth/elevation and wrist roll.

        Orbit and roll limits count from the start of the whole search.
        """
        start_roll = search_start_roll
        roll = float(robot.joints()[4]) - start_roll
        azimuth = elevation = 0.0
        # Polishing starts with small steps and keeps going while it improves.
        orbit_step, roll_step = (4.0, 5.0) if improve else (8.0, 10.0)
        # No horizontal (azimuth) orbit: unreachable for a 5-joint arm, see module doc.
        moves = (("elevation", 1), ("elevation", -1), ("roll", 1), ("roll", -1))
        # A direction in which the object left the image is not tried again
        # with smaller steps: on 29.11. eight such views (and ~40 s) were lost.
        lost: set[tuple[str, int]] = set()
        while orbit_step >= 2.0 and budget_left():
            improved = False
            for kind, sign in moves:
                if (kind, sign) in lost:
                    continue
                if not improve and perspective_ok(current) and (iou_ok(current) if strict else shape_iou_ok(current)):
                    break
                step = orbit_step if kind != "roll" else roll_step
                new_azimuth = azimuth + (sign * step if kind == "azimuth" else 0.0)
                new_elevation = elevation + (sign * step if kind == "elevation" else 0.0)
                new_roll = roll + (sign * step if kind == "roll" else 0.0)
                if abs(new_roll) > limits.roll_deg:
                    continue
                saved = tuple(robot.joints())
                position = np.asarray(robot.position(), dtype=float)
                axis = np.asarray(robot.camera_axis(), dtype=float)
                distance = (model.reference_distance_m or PRIOR_REFERENCE_DISTANCE_M) / max(current["scaleRatio"], 1e-3)
                pivot = position + distance * axis  # Estimated object centre.
                try:
                    if kind == "roll":
                        robot.set_roll(start_roll + new_roll)
                    else:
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
                    if not is_motion_limit(exc) and "Roll-Ziel" not in str(exc):
                        raise
                    continue
                candidate = measure_now("perspective")
                if candidate is None:
                    lost.add((kind, sign))
                if candidate is not None and visible(candidate) and \
                        math.hypot(candidate["centerDx"], candidate["centerDy"]) > 2 * center_tolerance:
                    # The pivot is only estimated: re-centre before judging the view.
                    candidate = servo("focus", max_steps=3) or candidate
                if candidate is not None and perspective_score(candidate) < perspective_score(current) - 0.01:
                    current = candidate
                    azimuth, elevation, roll = new_azimuth, new_elevation, new_roll
                    improved = True
                    note("search_phase", phase="perspective", accepted=kind, sign=sign, stepDeg=step,
                         metrics=candidate)
                else:
                    robot.move_to_joints(saved)
            if not improved:
                orbit_step /= 2
                roll_step /= 2
        return current

    def polish(current: dict) -> dict:
        """After the first acceptable view, keep improving towards the optimum.

        Tight internal goals for offset and size, then a small-step
        perspective refinement; rounds repeat while the optimality score
        drops noticeably.
        """
        center_goal = min(center_tolerance / 3, 0.01)
        size_goal = min(max_scale_error / 3, 0.03)
        for _round in range(3):
            before = optimality(current)
            if abs(math.log(current["scaleRatio"])) > size_goal:
                current = servo("depth", max_steps=6, center_goal=max(center_goal, 0.015),
                                size_goal=size_goal) or current
            if math.hypot(current["centerDx"], current["centerDy"]) > center_goal:
                current = servo("focus", max_steps=6, center_goal=center_goal) or current
            current = perspective(current, improve=True)
            note("search_phase", phase="polish", optimality=round(optimality(current), 3), metrics=current)
            if optimality(current) > before - 0.05:
                break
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
        directions = [("zurück", -axis), ("oben", np.array([0.0, 0.0, 1.0]))]
        if float(np.linalg.norm(towards_base)) > 1e-6:
            directions.append(("hinten", towards_base / np.linalg.norm(towards_base)))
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
                    if float(np.max(np.abs(np.asarray(robot.joints()) - np.asarray(reached[name])))) > 0.5:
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
            reason = (f"Objekt an der Referenzpose und bis {RETREAT_MAX_M * 100:.0f} cm "
                      "dahinter/darüber nicht erkannt; Objekt und Prompt prüfen")
            note("search_result", matched=False, stopReason=reason, measurements=0)
            return SearchResult(False, Trial(tuple(float(v) for v in origin), math.inf, None, "start"), (),
                                stop_reason=reason)
        stalled = 0
        for cycle in range(limits.max_cycles):
            score_before = trials[best_index()].distance
            if match(current):
                break
            if not centred(current):
                current = servo("focus", max_steps=12) or current
            # Perspective only once the object sits at its reference location
            # (with some slack); orbiting an off-centre object wasted 20+
            # measurements on 29.11. without improving anything.
            near_reference = visible(current) and \
                math.hypot(current["centerDx"], current["centerDy"]) <= 2 * center_tolerance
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
                else:
                    current = perspective(current, strict=True)
            if match(current):
                break
            if trials[best_index()].distance >= score_before - 0.02:
                stalled += 1
                if stalled >= 2:
                    stop_reason = "Zwei Suchdurchläufe ohne Verbesserung; beste Ansicht behalten"
                    break
            else:
                stalled = 0
            note("search_phase", phase="cycle", cycle=cycle + 1, metrics=current)
        else:
            stop_reason = "Maximale Anzahl an Suchdurchläufen erreicht"
        if match(current):
            current = polish(current)
    except SearchBudgetExhausted:
        stop_reason = (f"Suchbudget aufgebraucht ({len(trials)} Messungen, "
                       f"{clock() - started:.0f} s)")
    if not trials:
        raise RuntimeError("Keine gültige Messung während der Suche")
    acceptable = [index for index, trial in enumerate(trials) if trial.metrics and match(trial.metrics)]
    if acceptable:
        # Return to the most optimal acceptable view and confirm it there.
        chosen = min(acceptable, key=lambda index: optimality(trials[index].metrics))
        if float(np.max(np.abs(np.asarray(robot.joints()) - np.asarray(trial_joints[chosen])))) > 0.5:
            try:
                robot.move_to_joints(trial_joints[chosen])
            except (RuntimeError, ValueError) as exc:
                if not is_motion_limit(exc):
                    raise
        try:
            # The confirmation may exceed the budget by one measurement.
            confirm = measure()
        except ValueError:
            confirm = None
        matched = confirm is not None and match(confirm)
        if matched:
            joints_now = tuple(float(v) for v in robot.joints())
            trials.append(Trial(tuple(float(v) for v in robot.position()), overall_score(confirm), confirm,
                                "confirm", joints_now[4]))
            trial_joints.append(joints_now)
        else:
            stop_reason = "Treffer bei der Bestätigungsmessung nicht wiederholt"
    if not matched and trials[best_index()].metrics is not None:
        unmet = unmet_criteria(trials[best_index()].metrics)
        if unmet:
            stop_reason = f"{stop_reason or 'Kein Treffer'} · nicht erfüllt: {unmet}"
    if matched:
        best = trials[-1]
        best_joints = trial_joints[-1]
    else:
        index = best_index()
        best, best_joints = trials[index], trial_joints[index]
        if float(np.max(np.abs(np.asarray(robot.joints()) - np.asarray(best_joints)))) > 0.5:
            try:
                robot.move_to_joints(best_joints)
            except (RuntimeError, ValueError) as exc:
                if not is_motion_limit(exc):
                    raise
                stop_reason = (stop_reason or "") + "; beste Ansicht nicht wieder angefahren"
    note("search_result", matched=matched, stopReason=stop_reason, measurements=len(trials),
         durationS=round(clock() - started, 1), bestMetrics=best.metrics, bestPositionM=list(best.position_m))
    return SearchResult(matched, best, tuple(trials), best_joints=best_joints, stop_reason=stop_reason)
