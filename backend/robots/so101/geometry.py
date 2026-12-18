"""Small rotation helpers and URDF collision-pair setup."""

from __future__ import annotations

import math

import numpy as np


def base_azimuth(point, center=(0.0, 0.0)) -> float:
    """Angle of a point about the shoulder-pan axis (vertical through ``center``).

    On the SO-101 URDF the pan axis lies ~3.9 cm in front of the world origin;
    angles about the origin made "sideways" moves drift inwards, which the
    shoulder stop then refused.
    """
    return math.atan2(float(point[1]) - center[1], float(point[0]) - center[0])


def azimuth_rotation(angle: float) -> np.ndarray:
    """Rotation about the base's vertical (z) axis."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_distance_deg(a: np.ndarray, b: np.ndarray) -> float:
    relative = a.T @ b
    return math.degrees(math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1))))


def drop_adjacent_collision_pairs(kinematics) -> int:
    """Stop the collision model from testing neighbouring links; returns how many pairs it dropped.

    Neighbours of the SO-101 URDF overlap in every pose, so the planner ignores
    them anyway, but their mesh tests took 17 of 17.5 ms per check (24 of 27 s
    of planning on the Raspberry Pi). Purely a speed-up: if
    the model does not support it, the planner still filters the contacts.
    """
    try:
        import pinocchio

        model = kinematics.robot.collision_model
        parents = [geometry.parentJoint for geometry in model.geometryObjects]
        adjacent = [(pair.first, pair.second) for pair in model.collisionPairs
                    if abs(parents[pair.first] - parents[pair.second]) <= 1]
        for first, second in adjacent:
            model.removeCollisionPair(pinocchio.CollisionPair(first, second))
        return len(adjacent)
    except (ImportError, AttributeError, TypeError):
        return 0
