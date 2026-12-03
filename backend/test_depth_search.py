"""Depth correction along the camera axis and calibrated joint limits."""

import math
import unittest
from unittest.mock import patch

import numpy as np

from backend.pose_search import search_pose_visual
from backend.robot_workflow import DEPTH_ORIENTATION_TOLERANCE_DEG, find_matching_pose
from backend.so101_worker import SO101Hardware, calibrated_body_limits

# The follower calibration recorded on the real SO-101 (raw servo steps).
FOLLOWER_CALIBRATION = {
    "shoulder_pan": {"range_min": 1431, "range_max": 3471},
    "shoulder_lift": {"range_min": 1668, "range_max": 3701},
    "elbow_flex": {"range_min": 553, "range_max": 2692},
    "wrist_flex": {"range_min": 486, "range_max": 2657},
    "wrist_roll": {"range_min": 0, "range_max": 4095},
}
AXIS = np.array([0.86, 0.22, -0.46]) / np.linalg.norm([0.86, 0.22, -0.46])  # Forward and down.


class PinholeScene:
    """Camera on a line towards an object; apparent size is d_ref / distance."""

    def __init__(self, start_distance_m, reference_distance_m, clip_above_scale=math.inf):
        self.origin = np.array([0.22, 0.05, 0.10])
        self.object = self.origin + start_distance_m * AXIS
        self.reference_distance_m = reference_distance_m
        self.clip_above_scale = clip_above_scale
        self.position = self.origin.copy()
        self.moves = []

    def move_to(self, position):
        self.moves.append(np.asarray(position, dtype=float))
        self.position = np.asarray(position, dtype=float)

    def read_position(self):
        return tuple(self.position)

    def measure(self):
        distance = float(np.dot(self.object - self.position, AXIS))
        scale = self.reference_distance_m / distance
        clipped = scale > self.clip_above_scale
        return {"scaleRatio": scale, "iou": min(scale, 1 / scale) ** 2, "centerDx": 0.0, "centerDy": 0.0,
                "centerDistance": 0.0, "lpips": 0.05, "objectClipped": clipped,
                "borderContactFraction": 0.35 if clipped else 0.0}


class CalibratedLimitTests(unittest.TestCase):
    def test_follower_calibration_narrows_urdf_limits(self):
        limits = calibrated_body_limits(FOLLOWER_CALIBRATION)
        self.assertAlmostEqual(limits[1][0], -86.9, places=1)  # Servo stop -89.4° minus planning margin.
        self.assertAlmostEqual(limits[1][1], 86.9, places=1)
        self.assertAlmostEqual(limits[0][1], 87.2, places=1)
        command = calibrated_body_limits(FOLLOWER_CALIBRATION, margin_deg=0.5)
        self.assertAlmostEqual(command[1][0], -88.9, places=1)  # Offsets may go closer to the stop.
        self.assertEqual(limits[4], (-157.2, 162.8))  # Full-turn roll keeps the URDF range.

    def test_limits_reach_ik_solver(self):
        class Model:
            def __init__(self):
                self.limits = {}

            def set_joint_limits(self, name, lower, upper):
                self.limits[name] = (lower, upper)

        class Kinematics:
            joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
            robot = Model()

        worker = SO101Hardware()
        worker.kinematics = Kinematics()
        with patch("backend.so101_worker.record_motion"):
            worker._apply_body_limits(calibrated_body_limits(FOLLOWER_CALIBRATION))
        lower, _upper = worker.kinematics.robot.limits["shoulder_lift"]
        self.assertAlmostEqual(math.degrees(lower), -86.9, places=1)
        self.assertAlmostEqual(worker.joint_limits()[1][0], -86.9, places=1)

    def test_orientation_tolerance_is_bounded(self):
        worker = SO101Hardware()
        with patch.object(worker, "end_effector_position_m", return_value=[0.2, 0.0, 0.1]):
            with self.assertRaisesRegex(ValueError, "Toleranz"):
                worker.move_to_position_m([0.2, 0.0, 0.1], orientation_tolerance_deg=12)


class DepthStepTests(unittest.TestCase):
    def search(self, scene, **options):
        depth_moves = []

        def move_depth(position):
            depth_moves.append(np.asarray(position, dtype=float))
            scene.move_to(position)

        options.setdefault("radius_m", 0.05)
        result = search_pose_visual(
            tuple(scene.origin), scene.move_to, scene.measure, 0.12,
            read_position=scene.read_position, settle_s=0, wait=lambda _s: None, seed=1,
            view_axis=tuple(AXIS), move_depth=move_depth, **options)
        return result, depth_moves

    def test_cropped_close_view_backs_away_along_camera_axis(self):
        scene = PinholeScene(start_distance_m=0.077, reference_distance_m=0.10, clip_above_scale=1.15)
        result, depth_moves = self.search(scene)
        self.assertTrue(result.matched)
        self.assertTrue(depth_moves)
        first = depth_moves[0] - scene.origin
        self.assertLess(float(np.dot(first, AXIS)), -0.01)  # Away from the object.
        self.assertLess(np.linalg.norm(first - np.dot(first, AXIS) * AXIS), 1e-9)  # Only along the axis.
        self.assertLessEqual(abs(math.log(result.best.metrics["scaleRatio"])), 0.1)

    def test_two_views_replace_the_prior_distance(self):
        # The real reference distance (15 cm) differs from the 10 cm prior.
        scene = PinholeScene(start_distance_m=0.12, reference_distance_m=0.15)
        result, depth_moves = self.search(scene, max_scale_error=0.02)
        self.assertTrue(result.matched)
        self.assertLessEqual(len(depth_moves), 2)  # The second step uses the measured slope.
        self.assertLessEqual(abs(math.log(result.best.metrics["scaleRatio"])), 0.02)

    def test_workflow_passes_camera_axis_and_depth_tolerance(self):
        scene = PinholeScene(start_distance_m=0.077, reference_distance_m=0.10, clip_above_scale=1.15)
        calls = []

        class Robot:
            def end_effector_position_m(self):
                return scene.read_position()

            def move_to_position_m(self, position, orientation_tolerance_deg=5.0):
                calls.append(orientation_tolerance_deg)
                scene.move_to(position)

            def camera_axis(self):
                return tuple(AXIS)

            def current_joints(self):
                return (0.0,) * 6

            def send_action(self, joints):
                pass

        result = find_matching_pose(Robot(), scene.measure, 0.12, radius_m=0.05, max_roll_deg=0, seed=1)
        self.assertTrue(result.matched)
        self.assertIn(DEPTH_ORIENTATION_TOLERANCE_DEG, calls)


if __name__ == "__main__":
    unittest.main()
