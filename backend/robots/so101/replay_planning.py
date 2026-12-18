"""Plan a recorded demo segment relative to the found object pose.

The planner keeps the camera-to-object relation of the demo while grasping and
fades back to the absolute demo trajectory for the put-down (``ABSOLUTE_PLACE``).

Path and command are planned apart. The path is what the follower did in the
recording (``observation.state``): those poses it reached, so they are the ones
moved to the found object and checked for reach, limits and collisions. The
command sent at every step is that path plus the leader's lead at the same
moment (leader command − follower position): it holds the gravity sag, the lag
in fast moves and the press against an object or a switch. The follower then
sags, lags and presses as in the recording and so follows the recorded path.
Transforming the leader's commands as if they were poses asked for poses up to
4 cm away from where the follower ever was.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from backend.robots.motion_diagnostics import record_motion
from backend.robots.so101.constants import (
    ABSOLUTE_PLACE,
    REPLAY_SOURCE,
    COLLISION_COARSE_DEG,
    COLLISION_FINE_DEG,
    DEMO_COLLISION_WINDOW_ACTIONS,
    GRIP_CLOSED_FRACTION,
    GRIP_OPEN_FRACTION,
    GRIP_SETTLED_ACTIONS,
    GRIP_SETTLED_FRACTION,
    JOINT_NAMES,
    LINK_NAMES,
    MAX_COMMAND_STEP,
    MIDPOINT_COLLISION_STEP_DEG,
    PLACE_BLEND_END,
    REPLAY_LIMIT_SNAP_DEG,
)
from backend.robots.so101.gazebo import GazeboRobot
from backend.robots.so101.geometry import rotation_distance_deg


def grasps(gripper: np.ndarray) -> list[tuple[int, int | None]]:
    """Rows [start, end) of every time the gripper closes after it was open; end is
    None if it stays closed until the demo ends.

    A gripper that is already closed at the start is no grasp: many demos approach
    with the empty gripper closed. Taking that for a held object sent the arm back
    to the demo path 0.7 s after the start, long before the grasp.
    """
    low, high = float(np.min(gripper)), float(np.max(gripper))
    if high - low < 10:
        return []
    found: list[tuple[int, int | None]] = []
    opened, start = False, None
    for index, value in enumerate((np.asarray(gripper, dtype=float) - low) / (high - low)):
        if value > GRIP_OPEN_FRACTION:
            if start is not None:
                found.append((start, index))
                start = None
            opened = True
        elif value <= GRIP_CLOSED_FRACTION and opened and start is None:
            start = index
    if start is not None:
        found.append((start, None))
    return found


def held_phase(gripper: np.ndarray) -> tuple[int, int] | None:
    """Rows [start, end) in which the demo holds an object: the longest grasp that
    opens again before the end (a gripper closed at the end of the demo after the
    release holds nothing)."""
    released = [(start, end) for start, end in grasps(gripper) if end is not None]
    return max(released, key=lambda phase: phase[1] - phase[0]) if released else None


def grip_settled(gripper: np.ndarray, start: int, end: int | None = None) -> int:
    """Row from which the gripper that closes at ``start`` rests, i.e. holds the object."""
    grip = np.asarray(gripper, dtype=float)
    last = (len(grip) if end is None else end) - 1
    tolerance = GRIP_SETTLED_FRACTION * float(np.ptp(grip))
    for index in range(start, last):
        if float(np.ptp(grip[index:min(index + GRIP_SETTLED_ACTIONS, last + 1)])) <= tolerance:
            return index
    return last


def automatic_marks(gripper: np.ndarray) -> tuple[int | None, int | None]:
    """Rows (object held, at the fixed place) as far as the gripper shows them. The
    second is None if the demo never puts the object down: then the arm follows the
    object to the end, unless the export says where the fixed place begins."""
    phase = held_phase(gripper)
    if phase is None:
        found = grasps(gripper)
        return (grip_settled(gripper, *found[0]) if found else None), None
    start, end = phase
    held = grip_settled(gripper, start, end)
    return held, max(held + 1, round(start + PLACE_BLEND_END * (end - start)))


def place_weights(gripper: np.ndarray, blend: tuple[float, float] | None = None) -> np.ndarray:
    """Per action 0 (relative to the found object) … 1 (absolute demo pose).

    ``blend``: rows of the two marks from the export, object held and at the fixed
    place; otherwise ``automatic_marks``. The offset fades out over the whole way
    between them."""
    if blend is None:
        blend = automatic_marks(gripper)
        if blend[1] is None:
            return np.zeros(len(gripper))
    first, last = blend
    fraction = np.clip((np.arange(len(gripper)) - first) / max(last - first, 1.0), 0.0, 1.0)
    return fraction * fraction * (3 - 2 * fraction)  # smoothstep


def fade_transform(transform: np.ndarray, weight: float) -> np.ndarray:
    """``transform`` for weight 0, identity for weight 1 (rotation via its axis angle)."""
    if weight <= 0:
        return transform
    result = np.eye(4)
    if weight >= 1:
        return result
    from scipy.spatial.transform import Rotation

    rotvec = Rotation.from_matrix(transform[:3, :3]).as_rotvec()
    result[:3, :3] = Rotation.from_rotvec(rotvec * (1 - weight)).as_matrix()
    result[:3, 3] = transform[:3, 3] * (1 - weight)
    return result


def earlier_blend(gripper: np.ndarray, blend: tuple[float, float] | None, failed_action: int) -> tuple[int, int] | None:
    """Marks that leave the found object sooner, for a plan that failed on the way
    between grasp and fixed place: start once the grip has settled and be on the
    demo's path (which the arm did reach) where the plan failed.

    None if the grasp itself is out of reach or the arm follows to the end.
    In one run a cup stood 5 cm further out and 4 cm higher than in the demo; lifting
    it left the arm's reach 2.4 s after the grasp."""
    if blend is None:
        blend = automatic_marks(gripper)
        if blend[1] is None:
            return None  # Follows the object to the end on purpose.
    held = int(blend[0])
    before = [grasp for grasp in grasps(gripper) if grasp[0] < held]
    if before:
        held = min(held, grip_settled(gripper, *before[-1]))
    fixed = min(int(blend[1]), failed_action - 1)
    if fixed <= held or (held, fixed) == (int(blend[0]), int(blend[1])):
        return None
    return held, fixed


class PlanFailed(RuntimeError):
    """No path; ``action`` is the first action (from 1) that cannot be reached."""

    def __init__(self, message: str, action: int) -> None:
        super().__init__(message)
        self.action = action


@dataclass
class TrajectoryNode:
    joints: np.ndarray
    cost: float
    parent: int
    waypoints: list[list[float]]


class ReplayPlanning:
    """Demo replay planning of ``SO101Hardware``."""

    def plan_relative_actions(self, actions: list[list[float]], observations: list,
                              check_collisions: bool = True, absolute_place: bool | None = None,
                              place_blend: list[float] | None = None) -> dict:
        """Plan the relative demo with the IK solver opened to the command range.

        ``actions``: the leader's commands; ``observations``: the follower's positions
        at the same rows. A single row (the start only) plans the commands as the path.

        ``check_collisions=False`` (UI switch) only logs self-collisions of the
        coarse URDF bodies instead of rejecting the plan.
        """
        model = getattr(self.kinematics, "robot", None)
        names = getattr(self.kinematics, "joint_names", None)
        widen = model is not None and names is not None and hasattr(model, "set_joint_limits")

        def set_solver_limits(limits) -> None:
            for name, (lower, upper) in zip(names, limits):
                model.set_joint_limits(name, math.radians(lower), math.radians(upper))

        if widen:
            set_solver_limits(self.command_limits)
        try:
            absolute = ABSOLUTE_PLACE if absolute_place is None else absolute_place
            grip = np.asarray(actions, dtype=float)[:, 5] if all(len(row) == 6 for row in actions) else None
            blend, first_failure = place_blend, None
            while True:
                try:
                    plan = self._plan_relative_actions(actions, observations, check_collisions, absolute, blend)
                    return {**plan, "earlier_change_over_action": int(blend[1]) + 1} if first_failure else plan
                except PlanFailed as failure:
                    first_failure = first_failure or failure
                    # Every round ends the change-over earlier, so this comes to an end.
                    blend = earlier_blend(grip, blend, failure.action) if absolute else None
                    if blend is None:
                        # Enough to rerun the plan offline: the failure alone did not say from where.
                        record_motion("plan_failed", reason=str(first_failure), action=first_failure.action,
                                      commandedJoints=self.commanded_joints(), measuredJoints=self.current_joints(),
                                      jointOffset=list(self.joint_offset), absolutePlace=bool(absolute),
                                      placeBlend=list(place_blend) if place_blend is not None else None,
                                      commandLimits=[list(pair) for pair in self.command_limits])
                        raise first_failure from None  # The requested path explains more.
                    record_motion("earlier_change_over", reason=str(failure), heldRow=blend[0], fixedRow=blend[1])
        finally:
            if widen:
                set_solver_limits(self.body_limits)

    def _plan_relative_actions(self, actions: list[list[float]], observations: list,
                               check_collisions: bool = True, absolute_place: bool = True,
                               place_blend: list[float] | None = None) -> dict:
        """Plan the complete relative task-space demo before sending any command.

        A small beam retains alternative IK branches across frames. Every
        transition is sampled in joint space and checked against its Cartesian
        chord; large transitions receive extra commands and extra replay time.
        """
        if not actions or len(actions) > 1800 or any(len(row) != 6 for row in actions):
            raise ValueError("Invalid demonstration segment")
        values = np.asarray(actions, dtype=float)
        observed = np.asarray(observations, dtype=float)
        commands_as_path = observed.shape == (6,)  # Start only: the commands are the path.
        if commands_as_path:
            observed = values.copy()
        if observed.shape != values.shape:
            raise ValueError("Invalid demonstration observations")
        # SO101_REPLAY_SOURCE=leader: the leader's poses, aligned from the follower's
        # start, sent with the learned correction (see constants.REPLAY_SOURCE).
        leader_poses = REPLAY_SOURCE == "leader" and not commands_as_path
        if not np.isfinite(values).all() or not np.isfinite(observed).all():
            raise ValueError("Demonstration contains invalid joint values")
        measured = np.asarray(self.current_joints(), dtype=float)
        if measured.shape != (6,) or not np.isfinite(measured).all():
            raise ValueError("Invalid current joint state")
        # The path starts where the follower stands now; the commands start from the
        # goal it holds there (see the module docstring).
        current = measured.copy()
        held_goal = np.asarray(self._physical_goal(self.commanded_joints()), dtype=float)
        if leader_poses:
            current = np.asarray(self.commanded_joints(), dtype=float)
            held_goal = current.copy()

        # The demo was recorded up to the servo stops, so the replay may use
        # the command range (0.5° from the stop) instead of the 2.5° planning
        # margin of the search. In one run a spray placed closer to the base
        # needed the shoulder 0.1° beyond the planning limit while grasping.
        replay_limits = [tuple(pair) for pair in self.command_limits]
        limit_hits: dict[int, float] = {}
        # The leader can be pushed past a servo stop that holds the follower
        # (shoulder -110° vs. -96° in one run); the pose the demo reached comes
        # from the clipped command. That holds for the start as for every row:
        # an unclipped start shifted the whole path by the clipping (leader at
        # -102.6°, follower stop at -99.5°) and later ran it into a joint limit.
        command_lower = np.array([pair[0] for pair in replay_limits])
        command_upper = np.array([pair[1] for pair in replay_limits])
        commands = values.copy()
        commands[:, :5] = np.clip(values[:, :5], command_lower, command_upper)
        path_start = observed[0].copy()
        if commands_as_path or leader_poses:
            observed = commands.copy()
        # The lead beyond a stop only pressed against that stop; elsewhere it would move the arm.
        lead = commands - observed
        start_lead = held_goal - current
        if commands_as_path:
            path_start = observed[0].copy()

        def valid_limits(joints: np.ndarray) -> bool:
            return (all(lower <= value <= upper for value, (lower, upper)
                        in zip(joints[:5], replay_limits)) and 0 <= joints[5] <= 100)

        def snap_to_limits(body: np.ndarray) -> np.ndarray:
            lower = np.array([pair[0] for pair in replay_limits])
            upper = np.array([pair[1] for pair in replay_limits])
            near = (body >= lower - REPLAY_LIMIT_SNAP_DEG) & (body <= upper + REPLAY_LIMIT_SNAP_DEG)
            return np.where(near, np.clip(body, lower, upper), body)

        def note_limit_hit(joints: np.ndarray) -> None:
            for index, (value, (lower, upper)) in enumerate(zip(joints[:5], replay_limits)):
                excess = max(lower - value, value - upper, 0.0)
                if excess > 0 and excess > abs(limit_hits.get(index, 0.0)):
                    limit_hits[index] = value

        model = getattr(self.kinematics, "robot", None)
        coarse_cache: dict[tuple[int, ...], frozenset] = {}
        fine_cache: dict[tuple[int, ...], frozenset] = {}

        def exact_pairs(joints: np.ndarray) -> frozenset:
            """Non-adjacent link pairs whose collision meshes overlap (~5 ms each)."""
            self.kinematics.forward_kinematics(joints)
            # Adjacent links of the SO-101 URDF touch even in its neutral pose.
            return frozenset((min(contact.parentA, contact.parentB), max(contact.parentA, contact.parentB))
                             for contact in model.self_collisions(False)
                             if abs(contact.parentA - contact.parentB) > 1)

        def collision_pairs(joints) -> frozenset:
            """Self-collision check with two-level caching (96 % of the planning
            time was spent here: 7311 mesh checks for a 1462-action demo).

            Coarse level: one exact check per 1° cell. If that check found any
            overlap, a collision is plausible nearby, so the configuration is
            checked again on a 0.25° grid. A configuration that only differs
            from a collision-free one by < 1° per joint reuses that result.
            """
            if model is None or not hasattr(model, "self_collisions"):
                return frozenset()
            joints = np.asarray(joints, dtype=float)
            coarse_key = tuple(np.floor(joints / COLLISION_COARSE_DEG).astype(int))
            coarse = coarse_cache.get(coarse_key)
            if coarse is None:
                coarse = coarse_cache[coarse_key] = exact_pairs(joints)
            if not coarse:
                return coarse
            fine_key = tuple(np.round(joints / COLLISION_FINE_DEG).astype(int))
            fine = fine_cache.get(fine_key)
            if fine is None:
                fine = fine_cache[fine_key] = exact_pairs(joints)
            return fine

        def demo_pairs(joints: np.ndarray) -> set[tuple[int, int]]:
            return set(collision_pairs(joints))

        # The URDF collision bodies are coarse: with the elbow folded (~95°) the
        # upper-arm and wrist bodies overlap although the real arm moved there
        # during the recording. An overlap that the demonstration itself shows
        # is therefore allowed; only overlaps that the demo never had count.
        start_allowed = demo_pairs(path_start)
        allowed_pairs = start_allowed

        ignored_collisions: dict[tuple[int, int], int] = {}  # Pair -> first action, when the check is off.
        current_action = [0]

        def collision_free(joints) -> bool:
            new_pairs = collision_pairs(joints) - allowed_pairs
            if not new_pairs:
                return True
            if check_collisions:
                return False
            for pair in new_pairs:
                ignored_collisions.setdefault(pair, current_action[0])
            return True

        def transition(previous: np.ndarray, candidate: np.ndarray,
                       start_pose: np.ndarray, end_pose: np.ndarray,
                       lead_change: np.ndarray) -> list[list[float]] | None:
            delta = candidate - previous
            # Each step must stay small both for the path and for the command sent.
            step = max(float(np.max(np.abs(delta))), float(np.max(np.abs(delta + lead_change))))
            command_segments = max(1, math.ceil(step / MAX_COMMAND_STEP))
            if command_segments > 40:
                return None
            # Check even a single controller command at its midpoint.
            checks = 2 * command_segments
            total_angle = rotation_distance_deg(start_pose[:3, :3], end_pose[:3, :3])
            for part in range(1, checks):
                fraction = part / checks
                intermediate = previous + delta * fraction
                if not valid_limits(intermediate):
                    return None
                pose = self.kinematics.forward_kinematics(intermediate)
                expected_position = (start_pose[:3, 3] * (1 - fraction)
                                     + end_pose[:3, 3] * fraction)
                if np.linalg.norm(pose[:3, 3] - expected_position) > 0.01:
                    return None
                from_start = rotation_distance_deg(start_pose[:3, :3], pose[:3, :3])
                to_end = rotation_distance_deg(pose[:3, :3], end_pose[:3, :3])
                if abs(from_start - fraction * total_angle) > 12 or from_start + to_end > total_angle + 12:
                    return None
                # Both ends are checked as candidates; for steps below 2° the
                # midpoint adds nothing (it was 38 % of the planning time).
                if float(np.max(np.abs(delta[:5]))) > MIDPOINT_COLLISION_STEP_DEG and not collision_free(intermediate):
                    return None
            return [[float(v) for v in previous + delta * part / command_segments]
                    for part in range(1, command_segments)]

        demo_start_pose = self.kinematics.forward_kinematics(path_start)
        found_pose = self.kinematics.forward_kinematics(current)
        alignment = found_pose @ np.linalg.inv(demo_start_pose)
        weights = place_weights(values[:, 5], place_blend) if absolute_place else np.zeros(len(values))
        if weights.any():
            record_motion("absolute_place", blendFromAction=int(np.argmax(weights > 0)) + 1,
                          absoluteFromAction=int(np.argmax(weights >= 1)) + 1)
        layers: list[list[TrajectoryNode]] = []
        approximated: dict = {}  # Actions at a joint stop, planned as close as the limits allow.
        previous_layer = [TrajectoryNode(current, 0.0, -1, [])]
        # The relative trajectory may lead or lag the demo slightly (a few
        # degrees more elbow fold). In one run it reached the upper-arm/wrist
        # overlap one action before the demo did (elbow > 92° in the URDF; the
        # real arm went to 94°). Allow overlaps the demo shows within ±0.5 s.
        row_pairs_all = [demo_pairs(row) for row in observed]
        window = DEMO_COLLISION_WINDOW_ACTIONS
        for action_index, row in enumerate(observed, start=1):
            current_action[0] = action_index
            nearby = row_pairs_all[max(0, action_index - 1 - window):action_index + window]
            allowed_pairs = start_allowed.union(*nearby)
            weight = float(weights[action_index - 1])
            reached = row.copy()
            reached[:5] = np.clip(row[:5], command_lower, command_upper)
            desired = fade_transform(alignment, weight) @ self.kinematics.forward_kinematics(reached)
            expected_seed = reached + (1 - weight) * (current - path_start)
            expected_seed[5] = np.clip(current[5] + row[5] - path_start[5], 0.0, 100.0)
            previous_lead = lead[action_index - 2] if action_index > 1 else start_lead
            lead_change = lead[action_index - 1] - previous_lead
            candidates: list[TrajectoryNode] = []
            # The leader pushed a joint past the follower's stop: the demo itself only
            # got as far as the stop there. Then the closest pose within the limits
            # will do. In one run the arm rested folded at the shoulder stop for the
            # last 22 s of a demo; 7 mm lower that pose was 6 mm out of reach.
            command_row = values[action_index - 1]
            at_stop = bool(np.any(reached[:5] != row[:5]) or np.any(commands[action_index - 1, :5] != command_row[:5]))
            nearest: list[tuple[float, TrajectoryNode, float, float]] = []
            failure = "no valid IK solution"
            best_pose_error: tuple[float, float, float] | None = None
            for parent_index, parent in enumerate(previous_layer):
                start_pose = self.kinematics.forward_kinematics(parent.joints)
                for seed in (parent.joints, expected_seed):
                    # Prefer orientation fidelity, but give Cartesian accuracy
                    # priority when the default soft IK misses by a few mm.
                    for orientation_weight in (0.2, 0.1, 0.05, 0.02, 0.005, 0.001):
                        try:
                            candidate = np.asarray(self.kinematics.inverse_kinematics(
                                seed, desired, position_weight=1.0,
                                orientation_weight=orientation_weight, max_iters=20,
                            ), dtype=float)
                        except (RuntimeError, ValueError):
                            continue
                        if candidate.shape != (6,) or not np.isfinite(candidate).all():
                            continue
                        # The gripper follows its change in the demo. Closing further than
                        # its stop only means "fully closed": from a start 0.7 units more
                        # closed than the demo's, a close to 0.6 asked for -0.06 and
                        # failed the whole plan as a joint limit.
                        desired_grip = float(np.clip(current[5] + row[5] - path_start[5], 0.0, 100.0))
                        candidate[5] = float(np.clip(desired_grip, parent.joints[5] - MAX_COMMAND_STEP,
                                                     parent.joints[5] + MAX_COMMAND_STEP))
                        if isinstance(self.robot, GazeboRobot) and self.robot.gripper_degrees:
                            candidate[5] = max(0.0, candidate[5])
                        candidate[:5] = snap_to_limits(candidate[:5])
                        if not valid_limits(candidate):
                            failure = "joint limits exceeded"
                            note_limit_hit(candidate)
                            continue
                        end_pose = self.kinematics.forward_kinematics(candidate)
                        position_error = float(np.linalg.norm(end_pose[:3, 3] - desired[:3, 3]))
                        angle_error = rotation_distance_deg(end_pose[:3, :3], desired[:3, :3])
                        error = (position_error / 0.005 + angle_error / 20,
                                 position_error, angle_error)
                        if best_pose_error is None or error[0] < best_pose_error[0]:
                            best_pose_error = error
                        out_of_reach = position_error > 0.005 or angle_error > 20
                        if out_of_reach and not at_stop:
                            failure = "target pose not reachable"
                            continue
                        if not collision_free(candidate):
                            new_pairs = sorted(collision_pairs(candidate) - allowed_pairs)
                            failure = ("self-collision between " + ", ".join(
                                f"{LINK_NAMES.get(a, a)}–{LINK_NAMES.get(b, b)}" for a, b in new_pairs)
                                + " (not present at this point in the demo)")
                            continue
                        waypoints = transition(parent.joints, candidate, start_pose, end_pose, lead_change)
                        if waypoints is None:
                            failure = "no valid intermediate path"
                            continue
                        delta = candidate - parent.joints
                        deviation = candidate[:5] - expected_seed[:5]
                        cost = (parent.cost + float(np.dot(delta[:5], delta[:5]))
                                + 0.05 * float(delta[5] ** 2)
                                + 0.02 * float(np.dot(deviation, deviation)))
                        node = TrajectoryNode(candidate, cost, parent_index, waypoints)
                        if out_of_reach:
                            failure = "target pose not reachable"
                            nearest.append((error[0], node, position_error, angle_error))
                            continue
                        candidates.append(node)
                        break
            if not candidates and nearest:
                nearest.sort(key=lambda item: item[0])
                candidates = [node for _score, node, _position, _angle in nearest]
                _score, _node, position_error, angle_error = nearest[0]
                worst = approximated.get("worst", (0.0, 0.0))
                approximated["count"] = approximated.get("count", 0) + 1
                approximated.setdefault("firstAction", action_index)
                approximated["worst"] = max(worst, (position_error, angle_error))
            if not candidates:
                if failure == "joint limits exceeded" and limit_hits:
                    index, value = max(limit_hits.items(), key=lambda item: max(
                        replay_limits[item[0]][0] - item[1], item[1] - replay_limits[item[0]][1]))
                    lower, upper = replay_limits[index]
                    bound = lower if value < lower else upper
                    failure += (f" ({JOINT_NAMES[index]} would need "
                                f"{value:.1f}°, limit {bound:.1f}°; for this demo the object is probably "
                                "too close to or too far from the base)")
                if failure == "target pose not reachable" and best_pose_error is not None:
                    failure += (f" (position error {best_pose_error[1] * 1000:.1f} mm / 5 mm, "
                                f"angle error {best_pose_error[2]:.1f}° / 20°)")
                hint = ""
                held, _place = automatic_marks(values[:, 5])
                if held is not None and action_index > held and not weights.any():
                    hint = (". The arm follows the found object to the end here; if the demo carries it to a "
                            "fixed place, set 'At the fixed place from' in the export and load that package")
                raise PlanFailed(f"Relative demo: action {action_index}, {failure}; "
                                   f"no continuous valid path{hint}", action_index)
            candidates.sort(key=lambda node: node.cost)
            layer: list[TrajectoryNode] = []
            for node in candidates:
                if all(np.max(np.abs(node.joints - other.joints)) > 0.25 for other in layer):
                    layer.append(node)
                if len(layer) == 4:
                    break
            layers.append(layer)
            previous_layer = layer

        index = min(range(len(previous_layer)), key=lambda i: previous_layer[i].cost)
        lower = np.array([*command_lower, 0.0])
        upper = np.array([*command_upper, 100.0])

        def command(path_joints, lead_now: np.ndarray) -> list[float]:
            return [float(v) for v in np.clip(np.asarray(path_joints, dtype=float) + lead_now, lower, upper)]

        path: list[list[float]] = [None] * len(layers)
        planned: list[list[float]] = [None] * len(layers)
        pre_action_waypoints: dict[str, list[list[float]]] = {}
        for action_index in range(len(layers) - 1, -1, -1):
            node = layers[action_index][index]
            path[action_index] = [float(v) for v in node.joints]
            planned[action_index] = command(node.joints, lead[action_index])
            if node.waypoints:
                before = lead[action_index - 1] if action_index > 0 else start_lead
                count = len(node.waypoints) + 1
                pre_action_waypoints[str(action_index)] = [
                    command(waypoint, before + (lead[action_index] - before) * (number / count))
                    for number, waypoint in enumerate(node.waypoints, start=1)]
            index = node.parent
        ignored = [{"pair": f"{LINK_NAMES.get(a, a)}–{LINK_NAMES.get(b, b)}", "firstAction": first}
                   for (a, b), first in sorted(ignored_collisions.items(), key=lambda item: item[1])]
        if ignored:
            record_motion("collision_check_disabled", ignoredCollisions=ignored)
        if approximated:
            approximated = {"count": approximated["count"], "firstAction": approximated["firstAction"],
                            "maxPositionErrorMm": round(approximated["worst"][0] * 1000, 1),
                            "maxAngleErrorDeg": round(approximated["worst"][1], 1)}
            record_motion("approximated_at_joint_stop", **approximated)
        # ``physical``: send as they are, without the learned correction.
        return {"approximated_at_stop": approximated or None, "start_joints": [float(v) for v in measured],
                "start_command": [float(v) for v in held_goal], "physical": not leader_poses, "actions": planned,
                "path": path,
                "pre_action_waypoints": pre_action_waypoints, "ignored_collisions": ignored}
