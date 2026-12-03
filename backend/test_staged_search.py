"""Staged search: focus -> perspective -> depth on a simulated wrist camera."""

import math
import unittest

import numpy as np

from backend.staged_search import SearchLimits, SearchRobot, staged_search
from backend.visual_servo import ServoModel

Z = np.array([0.0, 0.0, 1.0])


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def axis_from(azimuth_deg, elevation_deg):
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


class SimulatedArm:
    """Camera pose (position, viewing axis, roll) looking at one object.

    The reference view looks at the object from another direction (azimuth,
    elevation, roll) than the start pose; LPIPS grows with that difference.
    Joints encode the pose so that move_to_joints restores it exactly.
    """

    def __init__(self, *, view_offset=(0.0, -12.0), roll_offset=10.0, distance_ratio=0.85,
                 image_offset=(0.05, -0.03), visible_object=True, hfov_deg=60.0, visible_from_m=0.0):
        self.object = np.array([0.33, 0.10, 0.02])
        self.reference_distance = 0.11
        self.reference_axis = axis_from(25.0, -30.0)
        self.reference_roll = 0.0
        self.half_width = math.tan(math.radians(hfov_deg / 2))
        self.half_height = self.half_width * 0.75
        # The reference shows the object slightly off-centre.
        self.reference_image = np.asarray(image_offset, dtype=float)
        start_azimuth, start_elevation = 25.0 + view_offset[0], -30.0 + view_offset[1]
        self.axis = axis_from(start_azimuth, start_elevation)
        self.roll = self.reference_roll + roll_offset
        distance = self.reference_distance / distance_ratio
        # Start: object also shifted in the image (not on the optical axis).
        frame_x, frame_y = self.image_axes()
        self.position = (self.object - distance * self.axis
                         - 0.03 * frame_x + 0.02 * frame_y)
        self.visible_object = visible_object
        self.visible_from_m = visible_from_m  # Closer than this: not segmented.
        self.measurements = 0

    def image_axes(self, axis=None, roll=None):
        axis = self.axis if axis is None else axis
        roll = self.roll if roll is None else roll
        base_x = unit(np.cross(axis, Z))
        base_y = np.cross(axis, base_x)
        r = math.radians(roll)
        return (math.cos(r) * base_x + math.sin(r) * base_y,
                -math.sin(r) * base_x + math.cos(r) * base_y)

    def project(self, position, axis, roll):
        ray = self.object - position
        depth = float(np.dot(ray, axis))
        frame_x, frame_y = self.image_axes(axis, roll)
        return (np.array([float(np.dot(ray, frame_x)) / depth / (2 * self.half_width),
                          float(np.dot(ray, frame_y)) / depth / (2 * self.half_height)]), depth)

    # --- SearchRobot primitives -------------------------------------------
    def pose_joints(self):
        az = math.degrees(math.atan2(self.axis[1], self.axis[0]))
        el = math.degrees(math.asin(np.clip(self.axis[2], -1, 1)))
        return (*(self.position * 1000), az, self.roll, el)

    def move_to_joints(self, joints):
        self.position = np.asarray(joints[:3], dtype=float) / 1000
        self.axis = axis_from(joints[3], joints[5])
        self.roll = float(joints[4])

    def move_to(self, position):
        # Like the worker: the held orientation turns with the azimuth about the base.
        new = np.asarray(position, dtype=float)
        turn = math.atan2(new[1], new[0]) - math.atan2(self.position[1], self.position[0])
        c, s = math.cos(turn), math.sin(turn)
        self.axis = unit(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ self.axis)
        self.position = new

    def move_to_view(self, position, axis):
        self.position = np.asarray(position, dtype=float)
        self.axis = unit(axis)

    def set_roll(self, roll):
        self.roll = float(roll)

    def robot(self):
        return SearchRobot(
            position=lambda: tuple(self.position), joints=self.pose_joints, move_to=self.move_to,
            move_to_view=self.move_to_view, move_to_joints=self.move_to_joints, set_roll=self.set_roll,
            camera_axis=lambda: tuple(self.axis), lock_orientation=lambda: None)

    def measure(self):
        self.measurements += 1
        if not self.visible_object:
            raise ValueError("Objekt im aktuellen Kamerabild nicht segmentiert")
        image, depth = self.project(self.position, self.axis, self.roll)
        if float(np.linalg.norm(self.object - self.position)) < self.visible_from_m:
            raise ValueError("Objekt im aktuellen Kamerabild nicht segmentiert")
        center = image - self.reference_image
        scale = self.reference_distance / depth
        view_angle = math.acos(float(np.clip(np.dot(self.axis, self.reference_axis), -1, 1)))
        roll_error = abs(math.radians(self.roll - self.reference_roll))
        clipped = float(np.max(np.abs(image))) > 0.4
        lpips = 0.04 + 0.5 * view_angle + 0.3 * roll_error
        distance = math.hypot(*center)
        iou = max(0.0, 1 - distance / 0.15) * min(scale, 1 / scale) ** 2 * max(0.0, 1 - 1.2 * view_angle - roll_error)
        return {"centerDx": float(center[0]), "centerDy": float(center[1]), "centerDistance": distance,
                "scaleRatio": scale, "iou": iou, "lpips": lpips, "objectClipped": clipped,
                "borderContactFraction": 0.3 if clipped else 0.0}


class StagedSearchTests(unittest.TestCase):
    def run_search(self, arm, **limits):
        events = []
        result = staged_search(arm.robot(), arm.measure, lpips_threshold=0.1, min_iou=0.8, max_scale_error=0.1,
                               limits=SearchLimits(**limits), model=ServoModel(),
                               log=lambda event, **details: events.append((event, details)))
        return result, events

    def test_focus_perspective_and_depth_reach_a_confirmed_match(self):
        arm = SimulatedArm()
        start = arm.measure()
        self.assertGreater(start["lpips"], 0.15)
        self.assertGreater(math.hypot(start["centerDx"], start["centerDy"]), 0.05)
        result, events = self.run_search(arm)
        self.assertTrue(result.matched, result.stop_reason)
        self.assertLessEqual(len(result.trials), 60)
        phases = [details.get("phase") for event, details in events if event == "search_phase"]
        self.assertLess(phases.index("focus"), phases.index("perspective"))
        self.assertEqual(events[-1][0], "search_result")
        self.assertTrue(events[-1][1]["matched"])

    def test_loose_tolerances_do_not_stop_short_of_the_optimum(self):
        # 29.11., 13:43: with loose browser settings a view with size 0.88 and
        # IoU 0.62 was accepted and the search stopped there.
        arm = SimulatedArm(distance_ratio=0.85)
        result = staged_search(arm.robot(), arm.measure, lpips_threshold=0.12, min_iou=0.6, max_scale_error=0.15,
                               limits=SearchLimits(), model=ServoModel())
        self.assertTrue(result.matched, result.stop_reason)
        self.assertLessEqual(abs(math.log(result.best.metrics["scaleRatio"])), 0.04)
        self.assertLessEqual(math.hypot(result.best.metrics["centerDx"], result.best.metrics["centerDy"]), 0.015)
        self.assertGreater(result.best.metrics["iou"], 0.8)
        self.assertTrue(np.allclose(arm.pose_joints(), result.best_joints))

    def test_missing_object_retreats_up_to_10_cm_then_returns(self):
        arm = SimulatedArm(visible_object=False)
        start_position = arm.position.copy()
        visited = []
        original = arm.move_to

        def record(position):
            visited.append(np.asarray(position, dtype=float))
            original(position)

        arm.move_to = record
        result, events = self.run_search(arm)
        self.assertFalse(result.matched)
        self.assertIn("nicht erkannt", result.stop_reason)
        self.assertTrue(visited)
        self.assertLessEqual(max(np.linalg.norm(p - start_position) for p in visited), 0.10 + 1e-9)
        self.assertAlmostEqual(max(np.linalg.norm(p - start_position) for p in visited), 0.10, places=6)
        self.assertTrue(np.allclose(arm.position, start_position))  # Back at the reference pose.

    def test_object_not_seen_at_reference_is_found_from_nearest_retreat(self):
        # Too close at the reference pose (13 cm away): visible from 16 cm on.
        arm = SimulatedArm(visible_from_m=0.16)
        start_position = arm.position.copy()
        self.assertRaises(ValueError, arm.measure)
        result, events = self.run_search(arm)
        retreats = [details for event, details in events if details.get("phase") == "retreat"]
        found = [details for details in retreats if details["found"]]
        self.assertEqual(len(found), 1)
        self.assertTrue(all(not details["found"] for details in retreats[:-1]))
        # Nearest distance with a hit; no farther point was tried before it.
        self.assertTrue(all(details["distanceM"] <= found[0]["distanceM"] for details in retreats))
        self.assertLessEqual(found[0]["distanceM"], 0.10)
        self.assertGreater(len(result.trials), 1)  # The search continued from there.

    def test_budget_end_returns_to_best_view(self):
        arm = SimulatedArm(view_offset=(0.0, -20.0), roll_offset=30.0)
        result, _events = self.run_search(arm, max_measurements=8)
        self.assertFalse(result.matched)
        self.assertIn("Suchbudget", result.stop_reason)
        self.assertTrue(np.allclose(arm.pose_joints(), result.best_joints))

    def test_orbit_and_roll_respect_their_limits(self):
        arm = SimulatedArm(view_offset=(0.0, 15.0), roll_offset=25.0)
        start_roll = arm.roll
        rolls = []
        original = arm.set_roll

        def record_roll(value):
            rolls.append(value)
            original(value)

        arm.set_roll = record_roll
        self.run_search(arm, orbit_deg=10.0, roll_deg=10.0, max_measurements=40)
        self.assertTrue(all(abs(value - start_roll) <= 10.0 + 1e-9 for value in rolls))


if __name__ == "__main__":
    unittest.main()
