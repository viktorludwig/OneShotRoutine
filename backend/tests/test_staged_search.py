"""Staged search: focus -> perspective -> depth on a simulated wrist camera."""

import math
import unittest

import numpy as np

from backend.errors import NotSegmentedError
from backend.search.staged_search import SearchLimits, SearchRobot, staged_search
from backend.search.visual_servo import ServoModel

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
                 image_offset=(0.05, -0.03), visible_object=True, hfov_deg=60.0, visible_from_m=0.0,
                 image_turn=1.0, round_object=False, reference_distance=0.11):
        self.object = np.array([0.33, 0.10, 0.02])
        self.reference_distance = reference_distance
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
        # Image rotation per degree of roll (the camera mounting decides the sign).
        self.image_turn = image_turn
        self.round_object = round_object  # Its outline looks the same turned.
        # Like the worker: camera_axis() reports the orientation locked at the last
        # lock_orientation(), not the one a later view move or joint return left.
        self.locked_axis = None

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
            camera_axis=lambda: tuple(self.axis if self.locked_axis is None else self.locked_axis),
            lock_orientation=self.lock_orientation)

    def lock_orientation(self):
        self.locked_axis = self.axis.copy()

    def measure(self):
        self.measurements += 1
        if not self.visible_object:
            raise NotSegmentedError("Object not segmented in the current camera image")
        image, depth = self.project(self.position, self.axis, self.roll)
        if float(np.linalg.norm(self.object - self.position)) < self.visible_from_m:
            raise NotSegmentedError("Object not segmented in the current camera image")
        center = image - self.reference_image
        scale = self.reference_distance / depth
        view_angle = math.acos(float(np.clip(np.dot(self.axis, self.reference_axis), -1, 1)))
        roll_error = abs(math.radians(self.roll - self.reference_roll))
        clipped = float(np.max(np.abs(image))) > 0.4
        lpips = 0.04 + 0.5 * view_angle + 0.3 * roll_error
        distance = math.hypot(*center)
        turn_error = 0.0 if self.round_object else roll_error
        iou = max(0.0, 1 - distance / 0.15) * min(scale, 1 / scale) ** 2 * max(0.0, 1 - 1.2 * view_angle - turn_error)
        shape = max(0.0, 1 - 1.2 * view_angle)
        return {"imageX": float(image[0]), "imageY": float(image[1]), "shapeIou": shape, "uprightShapeIou": max(0.0, shape - turn_error),
                "imageRotationDeg": 0.0 if self.round_object else self.image_turn * (self.roll - self.reference_roll),"centerDx": float(center[0]), "centerDy": float(center[1]), "centerDistance": distance,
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

    def test_loose_tolerances_still_reach_a_good_view(self):
        # 29.11., 13:43: with loose browser settings a view with size 0.88 and
        # IoU 0.62 was accepted and the search stopped there.
        arm = SimulatedArm(distance_ratio=0.85)
        result = staged_search(arm.robot(), arm.measure, lpips_threshold=0.12, min_iou=0.6, max_scale_error=0.15,
                               limits=SearchLimits(), model=ServoModel())
        self.assertTrue(result.matched, result.stop_reason)
        self.assertLessEqual(abs(math.log(result.best.metrics["scaleRatio"])), 0.05)
        self.assertLessEqual(math.hypot(result.best.metrics["centerDx"], result.best.metrics["centerDy"]), 0.03)
        self.assertGreater(result.best.metrics["iou"], 0.8)
        self.assertTrue(np.allclose(arm.pose_joints(), result.best_joints))

    def test_quick_measurements_never_confirm_a_match(self):
        arm = SimulatedArm()
        calls = []

        def measured(kind):
            def run():
                calls.append(kind)
                return arm.measure()
            return run

        result = staged_search(arm.robot(), measured("full"), lpips_threshold=0.1, min_iou=0.8, max_scale_error=0.1,
                               model=ServoModel(), measure_quick=measured("quick"))
        self.assertTrue(result.matched, result.stop_reason)
        self.assertEqual(calls[0], "quick")
        self.assertEqual(calls[-1], "full")  # The confirmation.

    def test_match_is_confirmed_at_once(self):
        arm = SimulatedArm(distance_ratio=1.0, roll_offset=0.0, view_offset=(0.0, 0.0))
        result, _events = self.run_search(arm)
        self.assertTrue(result.matched, result.stop_reason)

        def ok(m):
            return (math.hypot(m["centerDx"], m["centerDy"]) <= 0.03 and abs(math.log(m["scaleRatio"])) <= 0.1
                    and m["lpips"] <= 0.1 and m["iou"] >= 0.8)

        first = next(index for index, trial in enumerate(result.trials) if ok(trial.metrics))
        self.assertEqual(len(result.trials), first + 2)  # The match and its confirmation.

    def test_known_image_directions_centre_and_approach_together(self):
        for view, roll, ratio in ((-2.0, 2.0, 0.7), (-4.0, 3.0, 0.85), (0.0, 0.0, 1.3)):
            with self.subTest(view=view, ratio=ratio):
                counts = []
                for known in (False, True):
                    arm = SimulatedArm(view_offset=(0.0, view), roll_offset=roll, distance_ratio=ratio)
                    robot = arm.robot()
                    if known:
                        robot.image_axes = arm.image_axes
                    events = []
                    result = staged_search(robot, arm.measure, lpips_threshold=0.3, min_iou=0.6,
                                           max_scale_error=0.1,
                                           # What this simulated camera's image shift would teach.
                                           model=ServoModel(image_gains=(7.9, 10.5)),
                                           log=lambda event, **details: events.append(details.get("phase")))
                    self.assertTrue(result.matched, result.stop_reason)
                    # Measurements until the object is centred at its reference size.
                    counts.append(next(index for index, trial in enumerate(result.trials, start=1)
                                       if math.hypot(trial.metrics["centerDx"], trial.metrics["centerDy"]) <= 0.03
                                       and abs(math.log(trial.metrics["scaleRatio"])) <= 0.05))
                    self.assertEqual("approach" in events, known)
                self.assertLess(counts[1], counts[0])

    def test_unmoved_arm_is_not_measured_twice(self):
        arm = SimulatedArm()
        poses = []
        original = arm.measure

        def measure():
            poses.append(tuple(round(value, 6) for value in arm.pose_joints()))
            return original()

        arm.measure = measure
        result, _events = self.run_search(arm)
        self.assertTrue(result.matched, result.stop_reason)
        # Only the final confirmation may look at the same pose again.
        repeats = sum(a == b for a, b in zip(poses[:-1], poses[1:-1]))
        self.assertEqual(repeats, 0)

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
        self.assertIn("not detected", result.stop_reason)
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

    def test_match_found_by_a_perspective_move_ends_the_search(self):
        """17.12.: a view within all limits after 74 s; the search went on for 248 s."""
        arm = SimulatedArm()
        result, events = self.run_search(arm)
        self.assertTrue(result.matched, result.stop_reason)
        confirms = [details for _event, details in events if details.get("phase") == "confirm"]
        self.assertEqual([details["confirmed"] for details in confirms], [True])

    def test_confirmation_allows_for_the_measured_noise_only(self):
        for repeats, matched in (((0.79, 0.80), True), ((0.70, 0.72), False)):
            with self.subTest(repeats=repeats):
                arm = SimulatedArm(distance_ratio=1.0, roll_offset=0.0, view_offset=(0.0, 0.0), image_offset=(0.0, 0.0))
                arm.position = arm.object - arm.reference_distance * arm.axis
                ious = iter((0.82, *repeats))

                def measure(original=arm.measure, ious=ious):
                    return {**original(), "iou": next(ious, 0.7)}

                arm.measure = measure
                result, _events = self.run_search(arm)
                self.assertEqual(result.matched, matched, result.stop_reason)
                if matched:
                    self.assertEqual(arm.measurements, 3)

    def test_search_gives_up_when_nothing_improves(self):
        arm = SimulatedArm()
        original = arm.measure
        arm.measure = lambda: {**original(), "lpips": 0.5}  # E.g. another object than in the reference.
        result, _events = self.run_search(arm)
        self.assertFalse(result.matched)
        self.assertLess(len(result.trials), 45)
        self.assertRegex(result.stop_reason, "No better view|without improvement")
        self.assertTrue(np.allclose(arm.pose_joints(), result.best_joints))

    def test_orbits_turn_about_the_kept_view_and_are_not_repeated(self):
        """18.12.: after a rejected view the next orbits turned about that one,
        and the next two cycles measured the same rejected views again."""
        arm = SimulatedArm()
        original = arm.measure
        seen = []

        def measure():
            seen.append(tuple(np.round(arm.pose_joints(), 1)))
            return {**original(), "lpips": 0.5}  # Never good enough: perspective runs every cycle.

        arm.measure = measure
        self.run_search(arm)
        repeats = [pose for index, pose in enumerate(seen) if pose in seen[:index]]
        self.assertLessEqual(len(repeats), 2, repeats)  # At most re-measurements at the best view.

    def test_orbit_teaches_the_object_distance(self):
        """An orbit about a point short of or beyond the object moves it in the image;
        that shift corrects the distance the next orbit turns about."""
        for distance in (0.11, 0.2):  # The prior with known image directions is 0.15 m.
            with self.subTest(distance=distance):
                arm = SimulatedArm(roll_offset=0.0, view_offset=(0.0, -12.0), image_offset=(0.2, -0.15),
                                   reference_distance=distance)
                robot = arm.robot()
                robot.image_axes = arm.image_axes
                model = ServoModel(image_gains=(7.9, 10.5))
                staged_search(robot, arm.measure, lpips_threshold=0.1, min_iou=0.8, max_scale_error=0.1, model=model)
                self.assertLess(abs(model.reference_distance_m - distance), abs(0.15 - distance))

    def test_each_cycle_goes_on_from_the_best_view(self):
        arm = SimulatedArm(view_offset=(0.0, 8.0))
        original = arm.measure
        rng = np.random.default_rng(3)
        poses, returns = [], []

        def measure():
            poses.append(tuple(np.round(arm.pose_joints(), 3)))
            metrics = original()
            lpips = 0.3 + rng.normal(0, 0.03)  # Never good enough.
            return {**metrics, "lpips": lpips, "iou": metrics["iou"] + rng.normal(0, 0.04)}

        def log(event, **details):
            if details.get("phase") == "back_to_best":
                returns.append((details["trial"], tuple(np.round(arm.pose_joints(), 3))))

        arm.measure = measure
        staged_search(arm.robot(), arm.measure, lpips_threshold=0.1, min_iou=0.8, max_scale_error=0.1,
                      model=ServoModel(), log=log)
        self.assertTrue(returns)
        for trial, pose in returns:
            self.assertEqual(pose, poses[trial - 1])

    def test_budget_end_returns_to_best_view(self):
        arm = SimulatedArm(view_offset=(0.0, -20.0), roll_offset=30.0)
        result, _events = self.run_search(arm, max_measurements=8)
        self.assertFalse(result.matched)
        self.assertIn("Search budget", result.stop_reason)
        self.assertTrue(np.allclose(arm.pose_joints(), result.best_joints))

    def test_wrist_turns_by_the_measured_image_rotation(self):
        for image_turn in (1.0, -1.0):  # Both ways the camera may be mounted.
            with self.subTest(image_turn=image_turn):
                arm = SimulatedArm(roll_offset=20.0, image_turn=image_turn)
                rolls = []
                original = arm.set_roll
                arm.set_roll = lambda value: (rolls.append(value), original(value))
                result, events = self.run_search(arm)
                self.assertTrue(result.matched, result.stop_reason)
                self.assertAlmostEqual(arm.roll, arm.reference_roll, delta=1.0)
                self.assertLessEqual(len(rolls), 2)  # A wrong first guess costs one turn.
                turns = [details for _event, details in events if details.get("phase") == "turn"]
                self.assertTrue(turns[-1]["kept"])

    def test_no_turn_for_lpips_or_a_round_outline(self):
        # 18.12.: rolls of 5-10° were kept for LPIPS gains below the noise.
        for options in ({"roll_offset": 0.0}, {"roll_offset": 20.0, "round_object": True}):
            with self.subTest(**options):
                arm = SimulatedArm(**options)
                rolls = []
                arm.set_roll = rolls.append
                self.run_search(arm, max_measurements=40)
                self.assertEqual(rolls, [])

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
