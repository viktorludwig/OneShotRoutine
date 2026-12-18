"""Cartesian moves of the wrist camera: XYZ steps, view direction and wrist roll."""

from __future__ import annotations

import math
import time

import numpy as np

from backend.errors import JointTargetNotReached, MotionLimitError, RollLimitError
from backend.robots.motion_diagnostics import record_motion
from backend.robots.so101.constants import (
    JOINT_APPROACH_STEP,
    MAX_COMMAND_STEP,
    MAX_ORIENTATION_TOLERANCE_DEG,
    PATH_DEVIATION_LIMIT_M,
    SEARCH_ORIENTATION_TOLERANCE_DEG,
)
from backend.robots.so101.geometry import azimuth_rotation, base_azimuth
from backend.robots.so101.settling import wait_for_joint_settle, wait_for_position


class CartesianMotion:
    """Moves of ``SO101Hardware`` given as camera positions and directions."""

    def move_to_view(self, position_m: list[float], view_axis: list[float],
                     tolerance_deg: float = 4.0) -> dict:
        """Move the camera to a point and turn it to look along ``view_axis``.

        Used to orbit around the object: position and viewing direction change
        together. Only the viewing direction is constrained; wrist roll keeps
        its value (the search sets it separately).
        """
        target = np.asarray(position_m, dtype=float)
        axis_goal = np.asarray(view_axis, dtype=float)
        if target.shape != (3,) or axis_goal.shape != (3,) or not np.isfinite(target).all() \
                or not np.isfinite(axis_goal).all() or np.linalg.norm(axis_goal) < 1e-6:
            raise ValueError("Invalid target view")
        if not 1 <= tolerance_deg <= MAX_ORIENTATION_TOLERANCE_DEG:
            raise ValueError("Invalid tolerance for the camera orientation")
        axis_goal /= np.linalg.norm(axis_goal)
        local = self._optical_axis_local()
        current = np.asarray(self.current_joints(), dtype=float)
        pose = self.kinematics.forward_kinematics(current)
        origin = pose[:3, 3].copy()
        distance = float(np.linalg.norm(target - origin))
        if distance > 0.061:
            raise MotionLimitError("Single step larger than 6 cm")
        axis_start = pose[:3, :3] @ local
        # Minimal rotation that turns the current viewing axis onto the goal.
        cross = np.cross(axis_start, axis_goal)
        sin_angle = float(np.linalg.norm(cross))
        angle = math.atan2(sin_angle, float(np.dot(axis_start, axis_goal)))
        rotation_axis = cross / sin_angle if sin_angle > 1e-9 else np.array([0.0, 0.0, 1.0])

        def rotate(fraction: float) -> np.ndarray:
            k = rotation_axis
            skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            theta = angle * fraction
            return np.eye(3) + math.sin(theta) * skew + (1 - math.cos(theta)) * skew @ skew

        def axis_error(rotation: np.ndarray, wanted: np.ndarray) -> float:
            actual = rotation @ local
            return math.degrees(math.acos(float(np.clip(np.dot(actual, wanted), -1, 1))))

        steps = max(1, math.ceil(max(distance / 0.004, abs(math.degrees(angle)) / 2.0)))
        planned: list[list[float]] = []
        previous = current.copy()
        seed = current.copy()
        for index in range(1, steps + 1):
            fraction = index / steps
            waypoint = np.eye(4)
            waypoint[:3, :3] = rotate(fraction) @ pose[:3, :3]
            waypoint[:3, 3] = origin + (target - origin) * fraction
            wanted_axis = waypoint[:3, :3] @ local
            options = []
            for weight in (0.3, 0.1, 0.03, 0.01, 0.003):
                candidate = np.asarray(self.kinematics.inverse_kinematics(
                    seed, waypoint, position_weight=1.0, orientation_weight=weight, max_iters=20), dtype=float)
                if candidate.shape != (6,) or not np.isfinite(candidate).all():
                    continue
                candidate[4] = current[4]
                candidate[5] = current[5]
                if any(not lower <= value <= upper for value, (lower, upper) in zip(candidate[:5], self.body_limits)):
                    continue
                reached = self.kinematics.forward_kinematics(candidate)
                if (np.linalg.norm(reached[:3, 3] - waypoint[:3, 3]) <= 0.002
                        and axis_error(reached[:3, :3], wanted_axis) <= tolerance_deg
                        and float(np.max(np.abs(candidate - previous))) <= 7.5):
                    options.append((float(np.max(np.abs(candidate - previous))), candidate))
            if not options:
                if not planned:
                    raise MotionLimitError("XYZ target not reachable with this viewing direction (joint limits or kinematics)")
                break  # Execute the reachable prefix; the search scores the measured view.
            _, solved = min(options, key=lambda option: option[0])
            planned.append([float(v) for v in solved])
            previous = solved
            seed = solved
        direction = (target - origin) / distance if distance > 1e-9 else np.zeros(3)
        for index, command in enumerate(planned):
            if index == len(planned) - 1:
                try:
                    measured = self.settle_joints(command, tolerance_deg=0.5, settle_timeout_s=3.0)
                except JointTargetNotReached:
                    measured = self.current_joints()
            else:
                self._send(command)
                measured = wait_for_joint_settle(self.current_joints, timeout_s=1.5)
            position = self.kinematics.forward_kinematics(np.asarray(measured))[:3, 3]
            displacement = position - origin
            along = float(np.dot(displacement, direction))
            cross_track = float(np.linalg.norm(displacement - along * direction))
            if distance > 1e-9 and cross_track > PATH_DEVIATION_LIMIT_M:
                record_motion("view_path_blocked", targetPositionM=list(target), measuredPositionM=position.tolist(),
                              crossTrackErrorM=cross_track)
                try:
                    self.hold_position(command)
                except (RuntimeError, ValueError) as exc:
                    record_motion("view_hold_failed", error=str(exc))
                raise MotionLimitError(f"SO-101 left the planned XYZ path (cross-track error {cross_track * 1000:.1f} mm)")
        final = self.kinematics.forward_kinematics(np.asarray(self.current_joints(), dtype=float))
        record_motion("view_move", targetPositionM=list(target), targetAxis=axis_goal.tolist(),
                      positionM=final[:3, 3].tolist(),
                      axisErrorDeg=axis_error(final[:3, :3], axis_goal), partial=len(planned) < steps)
        return {"position_m": [float(v) for v in final[:3, 3]], "partial": len(planned) < steps}

    def move_to_roll_deg(self, roll_deg: float) -> None:
        """Change only wrist roll, in safe increments, then wait for settling."""
        if not math.isfinite(roll_deg) or not self.body_limits[4][0] <= roll_deg <= self.body_limits[4][1]:
            raise RollLimitError("Roll target exceeds joint limits")
        measured = self.current_joints()
        # Keep the other joints at their logical goals. Copying their measured
        # values would release the gravity load and lower the arm.
        base = self.commanded_joints()
        start_roll = measured[4]
        delta = roll_deg - start_roll
        if abs(delta) > 60:
            raise RollLimitError("Roll target is more than 60° away")
        steps = max(1, math.ceil(abs(delta) / JOINT_APPROACH_STEP))
        for index in range(1, steps):
            command = list(base)
            command[4] = start_roll + delta * index / steps
            self._send(command)
            time.sleep(0.12)
        final = list(base)
        final[4] = roll_deg
        try:
            self.settle_joints(final, tolerance_deg=1.0, settle_timeout_s=3.0)
        except RuntimeError as exc:
            raise RollLimitError(f"Roll target not reached: {exc}") from exc

    def move_to_position_m(self, position_m: list[float],
                           orientation_tolerance_deg: float = SEARCH_ORIENTATION_TOLERANCE_DEG) -> dict:
        """Move the tool to an XYZ point while holding the search camera direction.

        ``orientation_tolerance_deg`` bounds the camera-direction change. A
        depth step may pass up to 8° so the arm can back away with elbow and
        wrist when the shoulder is at its servo limit. A move that starts
        already tilted may keep (but not increase) that tilt.
        """
        if len(position_m) != 3 or not all(math.isfinite(v) for v in position_m):
            raise ValueError("Invalid XYZ target position")
        if not 1 <= orientation_tolerance_deg <= MAX_ORIENTATION_TOLERANCE_DEG:
            raise ValueError("Invalid tolerance for the camera orientation")
        target = np.asarray(position_m, dtype=float)
        initial = np.asarray(self.end_effector_position_m())
        # A 4 mm probe cannot be accepted as complete with the old fixed 5 mm
        # tolerance, even if the motor did not move at all.
        initial_distance = float(np.linalg.norm(target - initial))
        target_tolerance_m = min(0.005, max(0.001, initial_distance * 0.5))
        # A 5-joint arm moves sideways only by turning about the base, which
        # turns the camera too. The held orientation therefore rotates with the
        # azimuth of each point; a fixed world orientation blocked lateral moves
        # after 2-3 cm (5-8° of tolerance used up by the pan rotation).
        pan_center = self.pan_axis()
        if self.search_orientation is not None:
            base_orientation = self.search_orientation.copy()
            reference_azimuth = self.search_azimuth if self.search_azimuth is not None else base_azimuth(initial, pan_center)
        else:
            base_orientation = self.kinematics.forward_kinematics(np.asarray(self.current_joints()))[:3, :3].copy()
            reference_azimuth = base_azimuth(initial, pan_center)

        def orientation_for(point) -> np.ndarray:
            return azimuth_rotation(base_azimuth(point, pan_center) - reference_azimuth) @ base_orientation

        def arc_point(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
            """Interpolate radius, angle about the pan axis and height linearly.

            A straight chord between two points at the same radius dips
            inwards; at the shoulder stop even 0.4 mm inwards was refused.
            """
            center = np.array([pan_center[0], pan_center[1]])
            r0, r1 = (float(np.linalg.norm(p[:2] - center)) for p in (start, end))
            if min(r0, r1) < 0.02:
                return start + (end - start) * fraction
            a0, a1 = base_azimuth(start, pan_center), base_azimuth(end, pan_center)
            turn = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
            radius = r0 + (r1 - r0) * fraction
            angle = a0 + turn * fraction
            return np.array([center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle),
                             start[2] + (end[2] - start[2]) * fraction])

        start_tilt = self.camera_orientation_error(
            self.kinematics.forward_kinematics(np.asarray(self.current_joints(), dtype=float))[:3, :3],
            orientation_for(initial))
        tol = max(float(orientation_tolerance_deg), min(start_tilt + 0.5, MAX_ORIENTATION_TOLERANCE_DEG))
        if np.linalg.norm(target - initial) > 0.061:
            raise MotionLimitError("Single step larger than 6 cm")
        deadline = time.monotonic() + 45
        best_error = math.inf
        for attempt in range(3):
            current = np.asarray(self.current_joints(), dtype=float)
            pose = self.kinematics.forward_kinematics(current)
            origin = pose[:3, 3].copy()
            distance = float(np.linalg.norm(target - origin))
            if distance > 0.061:
                raise MotionLimitError("Measured pose is more than 6 cm from the XYZ target")
            if distance < 0.001 and self.camera_orientation_error(pose[:3, :3], orientation_for(origin)) <= tol:
                return {"position_m": [float(v) for v in origin]}
            planned: list[list[float]] = []
            partial_path = False
            locked_roll = self.search_roll if self.search_roll is not None else float(current[4])
            locked_opening = float(current[5])
            # Try smaller Cartesian waypoints only if the very first one is
            # blocked. Once a safe prefix exists, let the visual search score
            # that measured view instead of discarding the entire move.
            for waypoint_m in (0.004, 0.002, 0.001):
                steps = max(1, math.ceil(distance / waypoint_m))
                planned = []
                # Interpolate from the measured pose, not a goal the motors
                # have not yet reached. The requested XYZ target stays fixed.
                previous = current.copy()
                seed = current.copy()
                blocked = False
                for index in range(1, steps + 1):
                    intermediate = pose.copy()
                    intermediate[:3, 3] = arc_point(origin, target, index / steps)
                    intermediate[:3, :3] = orientation_for(intermediate[:3, 3])
                    options = []
                    # Very small orientation weights let a joint at its servo
                    # limit be bypassed: at the SO-101 shoulder stop, 1 cm back
                    # needs only ~2-3° camera tilt, but weights >= 0.01 left the
                    # IK 2-6 mm short of the point.
                    for weight in (0.2, 0.1, 0.05, 0.03, 0.01, 0.003, 0.001):
                        candidate = np.asarray(self.kinematics.inverse_kinematics(
                            seed, intermediate, position_weight=1.0,
                            orientation_weight=weight, max_iters=20,
                        ), dtype=float)
                        if candidate.shape != (6,) or not np.isfinite(candidate).all():
                            continue
                        candidate[4] = locked_roll
                        candidate[5] = locked_opening
                        if any(not lower <= value <= upper for value, (lower, upper) in zip(candidate[:5], self.body_limits)) or not 0 <= candidate[5] <= 100:
                            continue
                        projected = self.kinematics.forward_kinematics(candidate)
                        if (np.linalg.norm(projected[:3, 3] - intermediate[:3, 3]) <= 0.002
                                and self.camera_orientation_error(projected[:3, :3], intermediate[:3, :3]) <= tol):
                            # Verify the whole joint interpolation, including
                            # the midpoint of each controller command.
                            segments = max(1, math.ceil(float(np.max(np.abs(candidate - previous))) / 7.5))
                            if segments > 40:
                                continue
                            start_pose = self.kinematics.forward_kinematics(previous)
                            safe = True
                            for part in range(1, 2 * segments):
                                fraction = part / (2 * segments)
                                joints = previous + (candidate - previous) * fraction
                                through = self.kinematics.forward_kinematics(joints)
                                expected = start_pose[:3, 3] * (1 - fraction) + projected[:3, 3] * fraction
                                if (np.linalg.norm(through[:3, 3] - expected) > 0.002
                                        or self.camera_orientation_error(through[:3, :3], orientation_for(expected)) > tol):
                                    safe = False
                                    break
                            if safe:
                                options.append((segments, float(np.max(np.abs(candidate - previous))), candidate))
                    if not options:
                        blocked = True
                        break
                    segments, _, solved = min(options, key=lambda option: (option[0], option[1]))
                    for part in range(1, segments + 1):
                        joints = previous + (solved - previous) * part / segments
                        planned.append([float(v) for v in joints])
                    previous = solved
                    seed = solved
                if planned or not blocked:
                    partial_path = blocked
                    break
            if not planned:
                raise MotionLimitError(f"XYZ target not reachable with at most {tol:.0f}° camera deviation and a safe joint path")
            # Preflight each complete correction before sending any part of it.
            needs_replan = False
            orientation_missed = False
            for command_index, command in enumerate(planned):
                final_waypoint = command_index == len(planned) - 1
                if time.monotonic() >= deadline:
                    raise RuntimeError("XYZ move took longer than 45 seconds")
                measured_joints = self.current_joints()
                if max(abs(a - b) for a, b in zip(command, measured_joints)) > MAX_COMMAND_STEP:
                    needs_replan = True
                    break
                try:
                    if final_waypoint:
                        # Correct the steady-state error fully at the target.
                        settled_joints = self.settle_joints(command, tolerance_deg=0.5, settle_timeout_s=3.0)
                    else:
                        # Intermediate points only need quiet encoders; the
                        # learned offset already carries the load. Settling
                        # every 4 mm made one 2.5 cm search step take ~9 s.
                        self._send(command)
                        settled_joints = wait_for_joint_settle(self.current_joints, timeout_s=1.5)
                except RuntimeError as exc:
                    if not isinstance(exc, JointTargetNotReached):
                        # Encoders never became quiet: stop at the last verified goal.
                        try:
                            self.hold_position(command)
                        except (RuntimeError, ValueError) as hold_exc:
                            record_motion("xyz_hold_failed", error=str(hold_exc))
                        raise
                    # The joint stayed short despite compensation. Judge the
                    # quiet measured pose with the Cartesian path checks below.
                    settled_joints = self.current_joints()
                measured_step = self.kinematics.forward_kinematics(np.asarray(settled_joints))
                commanded_step = self.kinematics.forward_kinematics(np.asarray(command))
                measured_position = measured_step[:3, 3]
                direction = (target - origin) / distance if distance > 1e-9 else np.zeros(3)
                displacement = measured_position - origin
                along_path = float(np.dot(displacement, direction))
                cross_track = float(np.linalg.norm(displacement - along_path * direction))
                record_motion("xyz_waypoint", targetPositionM=position_m,
                              commandedJoints=command, measuredJoints=settled_joints,
                              commandedToolPose=commanded_step.tolist(),
                              toolPose=measured_step.tolist(),
                              jointErrorMaxDeg=max(abs(a - b) for a, b in zip(command, settled_joints)),
                              crossTrackErrorM=cross_track,
                              cameraDirectionErrorDeg=self.camera_orientation_error(
                                  measured_step[:3, :3], orientation_for(measured_step[:3, 3])))
                # Encoder quietness alone does not mean that the commanded
                # Cartesian path was followed. A stalled joint can push the
                # camera sideways/downward while the IK still targets the line.
                if cross_track > PATH_DEVIATION_LIMIT_M or along_path < -PATH_DEVIATION_LIMIT_M:
                    # Keep the same target active briefly; do not issue another
                    # IK waypoint while the motors may still be catching up.
                    recovery_deadline = min(deadline, time.monotonic() + 0.8)
                    while time.monotonic() < recovery_deadline:
                        time.sleep(0.1)
                        settled_joints = self.current_joints()
                        measured_step = self.kinematics.forward_kinematics(np.asarray(settled_joints))
                        measured_position = measured_step[:3, 3]
                        displacement = measured_position - origin
                        along_path = float(np.dot(displacement, direction))
                        cross_track = float(np.linalg.norm(displacement - along_path * direction))
                        if cross_track <= PATH_DEVIATION_LIMIT_M and along_path >= -PATH_DEVIATION_LIMIT_M:
                            record_motion("xyz_path_recovered", targetPositionM=position_m,
                                          measuredJoints=settled_joints,
                                          measuredPositionM=measured_position.tolist())
                            break
                if cross_track > PATH_DEVIATION_LIMIT_M or along_path < -PATH_DEVIATION_LIMIT_M:
                    record_motion("xyz_path_blocked", targetPositionM=position_m,
                                  commandedJoints=command,
                                  measuredJoints=settled_joints,
                                  measuredPositionM=measured_position.tolist(),
                                  crossTrackErrorM=cross_track)
                    # A rejected path needs a safe stop at the measured pose.
                    # The rejected goal remains visible in diagnostics.
                    try:
                        self.hold_position(command)
                    except (RuntimeError, ValueError) as exc:
                        record_motion("xyz_hold_failed", error=str(exc))
                    raise MotionLimitError(
                        "SO-101 left the planned XYZ path "
                        f"(cross-track error {cross_track * 1000:.1f} mm); motion stopped"
                    )
                if self.camera_orientation_error(measured_step[:3, :3], orientation_for(measured_step[:3, 3])) > tol:
                    needs_replan = True
                    orientation_missed = True
                    break
            if needs_replan:
                if attempt < 2:
                    self.sync_command_state()
                    continue
                if orientation_missed:
                    measured_error = self.camera_orientation_error(measured_step[:3, :3], orientation_for(measured_step[:3, 3]))
                    raise MotionLimitError(
                        f"Camera orientation stayed more than {tol:.0f}° from the search start despite corrections "
                        f"({measured_error:.1f}°)"
                    )
                actual = self.end_effector_position_m()
                if math.dist(actual, initial) >= 0.001:
                    try:
                        self.hold_position()
                    except (RuntimeError, ValueError) as exc:
                        record_motion("xyz_hold_failed", error=str(exc))
                    raise MotionLimitError("SO-101 did not reach the XYZ target after two corrections")
                raise MotionLimitError("SO-101 did not move towards the XYZ target despite two corrections")
            actual = wait_for_position(self.end_effector_position_m, position_m, require_target=False)
            measured = self.kinematics.forward_kinematics(np.asarray(self.current_joints(), dtype=float))
            measured_error = self.camera_orientation_error(measured[:3, :3], orientation_for(measured[:3, 3]))
            if measured_error > tol:
                raise MotionLimitError(f"Camera orientation deviates {measured_error:.1f}° from the search start")
            error = math.dist(actual, position_m)
            best_error = min(best_error, error)
            if partial_path and math.dist(actual, initial) >= 0.001:
                self.sync_command_state()
                return {"position_m": actual}
            if error <= target_tolerance_m:
                self.sync_command_state()
                return {"position_m": actual}
            if attempt < 2:
                # Replan from encoders, not from the last commanded joint pose.
                self.sync_command_state()
        # A large miss is not a completed XYZ probe. Returning the measured
        # position here made the next search start lower without reporting that
        # the fixed absolute target was never reached.
        if math.dist(actual, initial) >= 0.001:
            try:
                self.hold_position()
            except (RuntimeError, ValueError) as exc:
                record_motion("xyz_hold_failed", error=str(exc))
            raise MotionLimitError(
                "SO-101 did not reach the XYZ target after two corrections "
                f"(best distance {best_error * 1000:.1f} mm, last {error * 1000:.1f} mm)"
            )
        raise MotionLimitError(
            "SO-101 did not move towards the XYZ target despite two corrections "
            f"(best distance {best_error * 1000:.1f} mm, last {error * 1000:.1f} mm)"
        )
