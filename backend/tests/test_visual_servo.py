"""Visual servoing, median measurements and the fine search's drift guard."""

import math
import unittest

import numpy as np

from backend.errors import MotionLimitError
from backend.search.visual_servo import ServoModel, is_motion_limit, servo_to_reference

AXIS = np.array([0.88, 0.24, -0.40]) / np.linalg.norm([0.88, 0.24, -0.40])


class PinholeCamera:
    """Wrist camera with fixed orientation looking at one object.

    The image axes are rotated by 35° and mirrored relative to any basis the
    servo could guess, so it must learn the lateral mapping from its probes.
    """

    def __init__(self, object_offset_m, reference_distance_m=0.11, hfov_deg=60.0, blocked=None):
        helper = np.cross(AXIS, [0.0, 0.0, 1.0])
        helper /= np.linalg.norm(helper)
        other = np.cross(AXIS, helper)
        angle = math.radians(35)
        self.image_x = math.cos(angle) * helper + math.sin(angle) * other
        self.image_y = -(-math.sin(angle) * helper + math.cos(angle) * other)  # Mirrored.
        self.half_width = math.tan(math.radians(hfov_deg / 2))
        self.half_height = self.half_width * 0.75
        self.origin = np.array([0.224, 0.052, 0.118])
        self.reference_distance_m = reference_distance_m
        # The reference view: object straight ahead at the reference distance.
        self.object = self.origin + reference_distance_m * AXIS + np.asarray(object_offset_m, dtype=float)
        self.position = self.origin.copy()
        self.blocked = blocked
        self.moves = []
        self.measurements = 0

    def move_to(self, position):
        target = np.asarray(position, dtype=float)
        if self.blocked is not None and self.blocked(target):
            raise MotionLimitError("XYZ target not reachable with at most 8° camera deviation and a safe joint path")
        self.moves.append(target)
        self.position = target

    def read_position(self):
        return tuple(self.position)

    def measure(self):
        self.measurements += 1
        ray = self.object - self.position
        depth = float(np.dot(ray, AXIS))
        image_x = float(np.dot(ray, self.image_x)) / depth / (2 * self.half_width)
        image_y = float(np.dot(ray, self.image_y)) / depth / (2 * self.half_height)
        scale = self.reference_distance_m / depth
        clipped = max(abs(image_x), abs(image_y)) > 0.12
        if clipped:  # A cropped mask's centroid lies closer to the image centre.
            image_x, image_y = 0.8 * image_x, 0.8 * image_y
        center = math.hypot(image_x, image_y)
        iou = max(0.0, 1 - center / 0.12) * min(scale, 1 / scale) ** 2
        return {"centerDx": image_x, "centerDy": image_y, "centerDistance": center,
                "scaleRatio": scale, "iou": iou, "lpips": 0.05, "objectClipped": clipped,
                "borderContactFraction": 0.3 if clipped else 0.0}


def run_servo(camera, model, **options):
    return servo_to_reference(tuple(camera.origin), camera.move_to, camera.measure, camera.read_position,
                              view_axis=tuple(AXIS), model=model, **options)


class VisualServoTests(unittest.TestCase):
    def test_cropped_off_centre_object_is_centred_and_scaled(self):
        # Object 16 % left / 12 % up and too small, touching the image edge: the
        # situation in which the old search was stuck for nine minutes.
        camera = PinholeCamera(object_offset_m=(0.0, 0.035, 0.03))
        start = camera.measure()
        self.assertTrue(start["objectClipped"])
        self.assertGreater(math.hypot(start["centerDx"], start["centerDy"]), 0.12)
        model = ServoModel()
        result = run_servo(camera, model)
        self.assertTrue(result.aligned, result.stop_reason)
        self.assertLessEqual(math.hypot(result.metrics["centerDx"], result.metrics["centerDy"]), 0.03)
        self.assertLessEqual(abs(math.log(result.metrics["scaleRatio"])), 0.1)
        self.assertLessEqual(len(result.steps), 11)  # Start, two probes and at most eight steps.
        self.assertIsNotNone(model.jacobian)

    def test_logged_start_situation_is_reached_within_a_few_measurements(self):
        # Start of every real run on 29.11.: centre (-0.16, -0.12), size 0.80,
        # cropped at the edge; the target lay about 4-5 cm away.
        probe = PinholeCamera(object_offset_m=(0.0, 0.0, 0.0))
        offset = (0.0275 * AXIS
                  + (-0.16 * 0.138 * 2 * probe.half_width) * probe.image_x / 0.8
                  + (-0.12 * 0.138 * 2 * probe.half_height) * probe.image_y / 0.8)
        camera = PinholeCamera(object_offset_m=offset)
        start = camera.measure()
        self.assertAlmostEqual(start["centerDx"], -0.16, delta=0.01)
        self.assertAlmostEqual(start["scaleRatio"], 0.80, delta=0.02)
        result = run_servo(camera, ServoModel())
        self.assertTrue(result.aligned, result.stop_reason)
        self.assertLessEqual(len(result.steps), 8)
        self.assertGreater(np.linalg.norm(camera.position - camera.origin), 0.035)

    def test_focus_centres_sideways_instead_of_backing_away(self):
        # Backing away shrinks image offsets too; focus must not use that.
        camera = PinholeCamera(object_offset_m=(0.0, 0.007, 0.005))
        start = camera.measure()
        self.assertFalse(start["objectClipped"])
        self.assertGreater(math.hypot(start["centerDx"], start["centerDy"]), 0.05)
        result = servo_to_reference(tuple(camera.origin), camera.move_to, camera.measure, camera.read_position,
                                    view_axis=tuple(AXIS), model=ServoModel(), mode="focus")
        self.assertTrue(result.aligned, result.stop_reason)
        # Only views touching the image edge add a deliberate 6 mm retreat.
        # Steps start from the last probe on (steps[0] is the start, steps[1] a probe).
        cropped_steps = sum(1 for _position, metrics in result.steps[2:-1] if metrics["objectClipped"])
        along_axis = float(np.dot(camera.position - camera.origin, AXIS))
        self.assertLess(abs(along_axis + 0.006 * cropped_steps), 0.002)
        if cropped_steps == 0:
            self.assertAlmostEqual(result.metrics["scaleRatio"], start["scaleRatio"], delta=0.02)

    def test_second_search_reuses_learned_jacobian_without_probes(self):
        model = ServoModel()
        run_servo(PinholeCamera(object_offset_m=(0.0, 0.035, 0.03)), model)
        camera = PinholeCamera(object_offset_m=(0.01, -0.02, 0.02))
        result = run_servo(camera, model)
        self.assertTrue(result.aligned, result.stop_reason)
        first_move = camera.moves[0] - camera.origin
        self.assertGreater(np.linalg.norm(first_move), 0.009)  # A computed step, not an 8 mm probe.

    def test_blocked_direction_keeps_best_view_without_error(self):
        camera = PinholeCamera(object_offset_m=(0.0, 0.035, 0.03),
                               blocked=lambda target: target[1] > camera.origin[1] + 0.015)
        result = run_servo(camera, ServoModel())
        self.assertIsNotNone(result.metrics)
        self.assertTrue(np.allclose(camera.position, result.position_m))
        self.assertTrue(is_motion_limit(MotionLimitError("Joint jump over 8 units")))
        # The type decides, not the wording.
        self.assertFalse(is_motion_limit(RuntimeError("Joint jump over 8 units")))

    def test_shoulder_stop_still_allows_turning_about_the_base(self):
        # 29.11., 17:59: reference pose at the shoulder stop, object 35 % off
        # to the side. Every servo step also asked for "down and inwards" and
        # was refused, so the arm did not move at all.
        probe = PinholeCamera(object_offset_m=(0.0, 0.0, 0.0))
        origin = probe.origin.copy()
        radius0 = math.hypot(origin[0], origin[1])

        def at_shoulder_stop(target):
            return (target[2] < origin[2] - 0.0005
                    or math.hypot(target[0], target[1]) < radius0 - 0.0005)

        model = ServoModel()
        run_servo(PinholeCamera(object_offset_m=(0.0, 0.035, 0.03)), model)  # Learned Jacobian, like the app.
        sideways = np.cross([0.0, 0.0, 1.0], [origin[0], origin[1], 0.0])
        sideways /= np.linalg.norm(sideways)
        camera = PinholeCamera(object_offset_m=0.045 * sideways - 0.01 * AXIS, blocked=at_shoulder_stop)
        start = camera.measure()
        self.assertGreater(abs(start["centerDx"]) + abs(start["centerDy"]), 0.15)
        result = servo_to_reference(tuple(origin), camera.move_to, camera.measure, camera.read_position,
                                    view_axis=tuple(AXIS), model=model, mode="focus", max_steps=12)
        self.assertTrue(camera.moves)
        offset = math.hypot(result.metrics["centerDx"], result.metrics["centerDy"])
        self.assertLess(offset, 0.5 * math.hypot(start["centerDx"], start["centerDy"]), result.stop_reason)

    def test_broken_learned_jacobian_is_learned_again(self):
        # 30.11.: a Jacobian learned while the mask jumped between two blobs
        # turned a 13 % offset into a sub-millimetre step; every search stopped.
        model = ServoModel(jacobian=np.full((3, 3), 500.0))
        camera = PinholeCamera(object_offset_m=(0.0, 0.007, 0.005))
        result = servo_to_reference(tuple(camera.origin), camera.move_to, camera.measure, camera.read_position,
                                    view_axis=tuple(AXIS), model=model, mode="focus")
        self.assertTrue(result.aligned, result.stop_reason)
        self.assertLess(float(np.abs(model.jacobian).max()), 100.0)

    def test_servo_stays_within_its_radius(self):
        camera = PinholeCamera(object_offset_m=(0.0, 0.09, 0.0))  # Too far off for a 5 cm radius.
        run_servo(camera, ServoModel(), radius_m=0.05)
        for position in camera.moves:
            self.assertLessEqual(np.linalg.norm(position - camera.origin), 0.05 + 1e-9)


class CentroidDirectionTests(unittest.TestCase):
    """The gripper moves to the side on which the live centroid lies."""

    def camera_with_offset(self, dx, dy):
        probe = PinholeCamera(object_offset_m=(0.0, 0.0, 0.0))
        return PinholeCamera(object_offset_m=0.11 * (dx * 2 * probe.half_width * probe.image_x
                                                     + dy * 2 * probe.half_height * probe.image_y))

    def test_first_move_heads_for_the_object_in_every_direction(self):
        for dx, dy in ((-0.3, 0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, -0.3), (0.3, 0.0), (-0.3, 0.0),
                       (0.0, 0.3), (0.0, -0.3)):
            with self.subTest(dx=dx, dy=dy):  # dx < 0: left of the reference; dy > 0: below it.
                camera = self.camera_with_offset(dx, dy)
                start = camera.measure()
                self.assertGreater(start["centerDx"] * dx + start["centerDy"] * dy, 0)
                camera.measurements = 0
                result = servo_to_reference(
                    tuple(camera.origin), camera.move_to, camera.measure, camera.read_position,
                    view_axis=tuple(AXIS), model=ServoModel(), mode="focus", max_steps=12, radius_m=0.2,
                    image_axes=lambda: (camera.image_x, camera.image_y))
                first = camera.moves[0] - camera.origin
                for direction, wanted in ((camera.image_x, dx), (camera.image_y, dy)):
                    along = float(np.dot(first, direction))
                    if wanted:
                        self.assertGreater(along * wanted, 0)
                    else:
                        self.assertLess(abs(along), 1e-6)
                # No step may lead away from the object, not even the first.
                offsets = [math.hypot(m["centerDx"], m["centerDy"]) for _position, m in result.steps]
                self.assertLess(offsets[1], offsets[0])
                self.assertTrue(result.aligned, result.stop_reason)

    def test_misleading_measurement_cannot_turn_the_direction_around(self):
        # 11.12.: the bottle was cropped at the image edge, the learned mapping
        # became wrong and the arm rose 13 cm.
        camera = self.camera_with_offset(-0.3, 0.0)
        original, calls = camera.measure, []

        def measure():
            calls.append(1)
            metrics = original()
            if len(calls) == 2:  # One view with a wrong centroid.
                metrics.update(centerDx=-0.45, centerDy=0.3)
            return metrics

        model = ServoModel()
        result = servo_to_reference(tuple(camera.origin), camera.move_to, measure, camera.read_position,
                                    view_axis=tuple(AXIS), model=model, mode="focus", max_steps=12, radius_m=0.2,
                                    image_axes=lambda: (camera.image_x, camera.image_y))
        self.assertTrue(result.aligned, result.stop_reason)
        if model.image_gains is not None:
            self.assertTrue(all(gain > 0 for gain in model.image_gains))

    def test_depth_servo_works_without_probes(self):
        camera = PinholeCamera(object_offset_m=0.03 * AXIS + 0.006 * PinholeCamera((0, 0, 0)).image_x)
        if float(np.dot(np.cross(camera.image_x, camera.image_y), AXIS)) < 0:
            camera.image_y = -camera.image_y  # A real image is not mirrored.
        result = run_servo(camera, ServoModel(), mode="depth", max_steps=12,
                           image_axes=lambda: (camera.image_x, camera.image_y))
        self.assertTrue(result.aligned, result.stop_reason)

    def test_approach_centres_before_it_closes_in(self):
        # Object far to the side and too small: no forward motion until it is roughly centred.
        probe = PinholeCamera(object_offset_m=(0.0, 0.0, 0.0))
        camera = PinholeCamera(object_offset_m=0.04 * AXIS + 0.05 * probe.image_x)
        seen = []
        original = camera.move_to

        def move_to(position):
            offset = math.hypot(*(camera.measure()[key] for key in ("centerDx", "centerDy")))
            cropped = camera.measure()["objectClipped"]
            forward = float(np.dot(np.asarray(position) - camera.position, AXIS))
            seen.append((offset, cropped, forward))
            original(position)

        # Right, down and the viewing axis must form a right-handed frame (the test image is mirrored).
        sign = 1.0 if float(np.dot(np.cross(camera.image_x, camera.image_y), AXIS)) > 0 else -1.0
        camera.image_y = sign * camera.image_y
        camera.move_to = move_to
        result = servo_to_reference(tuple(camera.origin), camera.move_to, camera.measure, camera.read_position,
                                    view_axis=tuple(AXIS), model=ServoModel(), mode="approach", gain=0.8,
                                    max_steps=14, radius_m=0.2, scale_tolerance=0.05,
                                    image_axes=lambda: (camera.image_x, camera.image_y))
        self.assertTrue(result.aligned, result.stop_reason)
        for offset, cropped, forward in seen:
            self.assertLessEqual(forward, 0.04 + 1e-9)  # Never more than 4 cm closer per step.
            if offset > 0.15 or cropped:
                self.assertLess(forward, 1e-6)
        self.assertLessEqual(abs(math.log(result.metrics["scaleRatio"])), 0.05)

    def test_wrist_camera_directions_follow_from_the_gripper_pose(self):
        from backend.workflow import wrist_image_axes

        # 11.12.: gripper turned about 51° to its left, camera looking forward and down.
        pose = [[-0.784, 0.117, 0.610, 0.140], [0.620, 0.196, 0.760, 0.139], [-0.031, 0.974, -0.226, 0.217],
                [0, 0, 0, 1]]
        right, down = wrist_image_axes({"toolPose": pose, "cameraPose": None})
        self.assertLess(down[2], -0.9)  # Image down is down in the room.
        forward = np.array([0.610, 0.760, 0.0])
        self.assertLess(np.cross(forward, right)[2], -0.9)  # Image right lies clockwise of forward.


class MedianMeasurementTests(unittest.TestCase):
    def test_median_suppresses_single_frame_outlier(self):
        from backend.search.measurement import median_metrics

        base = {"scaleRatio": 1.0, "iou": 0.84, "centerDx": 0.01, "centerDy": 0.0, "centerDistance": 0.01,
                "lpips": 0.11, "distance": 0.11, "borderContactFraction": 0.0, "objectClipped": False}
        outlier = {**base, "lpips": 0.19, "scaleRatio": 1.06, "iou": 0.73, "objectClipped": True,
                   "borderContactFraction": 0.2}
        combined = median_metrics([base, outlier, {**base, "lpips": 0.115}])
        self.assertAlmostEqual(combined["lpips"], 0.115)
        self.assertAlmostEqual(combined["scaleRatio"], 1.0)
        self.assertFalse(combined["objectClipped"])
        self.assertEqual(combined["samples"], 3)


class FlickeringDetectionTests(unittest.TestCase):
    def test_measurement_takes_more_frames_when_the_detector_flickers(self):
        from unittest.mock import patch

        from backend import state
        from backend.search import measurement

        base = {"scaleRatio": 1.0, "iou": 0.8, "centerDx": 0.0, "centerDy": 0.0, "centerDistance": 0.0,
                "lpips": 0.1, "distance": 0.1, "borderContactFraction": 0.0, "objectClipped": False,
                "resolutionMismatch": False}
        # Detected only in frames 2 and 5 (1.12.: the spray flickered in and out).
        frames = iter([None, {"confidence": 0.12}, None, None, {"confidence": 0.1}, None])

        import numpy as np

        mask = np.full((4, 4), 255, dtype=np.uint8)

        def analyze(_frame, _enabled, _prompt, _reference=None):
            detected = next(frames)
            return {"_mask_array": None if detected is None else mask, "object": detected}

        reference = {"prompt": "spray bottle", "_mask_array": mask}
        with patch.object(state, "reference", reference), \
                patch.object(state.camera, "frame", lambda: np.zeros((4, 4, 3), dtype=np.uint8)), \
                patch.object(measurement, "track_search_mask", lambda _frame, _prompt: None), \
                patch.object(measurement, "analyze_camera_frame", analyze), \
                patch.object(measurement, "comparison_metrics", lambda _ref, _live: dict(base)), \
                patch.object(measurement, "record_motion"), patch.object(state.robot, "_process", None, create=True):
            metrics = measurement.measure_current_visual("spray bottle")
        self.assertEqual(metrics["segmentedFrames"], "2/5")
        self.assertAlmostEqual(metrics["detectionConfidence"], 0.11)


class QuickMeasurementTests(unittest.TestCase):
    def frames_used(self, *, offset=0.3, confidence=0.9, quick=True):
        from unittest.mock import patch

        import numpy as np

        from backend import state
        from backend.search import measurement

        mask = np.zeros((4, 4), dtype=np.uint8)
        base = {"scaleRatio": 1.0, "iou": 0.0, "centerDx": offset, "centerDy": 0.0, "centerDistance": offset,
                "lpips": 0.2, "distance": 0.2, "borderContactFraction": 0.0, "objectClipped": False,
                "resolutionMismatch": False}
        with patch.object(state, "reference", {"prompt": "spray bottle", "_mask_array": mask}), \
                patch.object(state.camera, "frame", lambda: np.zeros((4, 4, 3), dtype=np.uint8)), \
                patch.object(measurement, "analyze_camera_frame",
                             lambda *_args: {"_mask_array": mask, "object": {"confidence": confidence}}), \
                patch.object(measurement, "comparison_metrics", lambda _ref, _live: dict(base)), \
                patch.object(measurement, "remember_search_mask", lambda *_args: None), \
                patch.object(measurement, "record_motion"):
            return measurement.measure_current_visual("spray bottle", quick=quick)["segmentedFrames"]

    def test_one_frame_is_enough_only_far_from_the_reference(self):
        self.assertEqual(self.frames_used(), "1/1")
        self.assertEqual(self.frames_used(offset=0.05), "3/3")  # Close: the median counts.
        self.assertEqual(self.frames_used(confidence=0.2), "3/3")  # Uncertain detection.
        self.assertEqual(self.frames_used(quick=False), "3/3")


class Sam2FallbackSwitchTests(unittest.TestCase):
    def tearDown(self):
        from backend.search import measurement
        measurement.sam2_fallback_enabled.cache_clear()

    def test_fallback_is_off_without_gpu_in_auto_mode(self):
        from unittest.mock import patch

        from backend.search import measurement
        measurement.sam2_fallback_enabled.cache_clear()
        with patch.object(measurement, "SAM2_FALLBACK", "auto"), \
                patch("torch.backends.mps.is_available", return_value=False), \
                patch("torch.cuda.is_available", return_value=False):
            self.assertFalse(measurement.sam2_fallback_enabled())
            self.assertIsNone(measurement.track_search_mask(np.zeros((4, 4, 3), np.uint8), "cup"))
        measurement.sam2_fallback_enabled.cache_clear()
        with patch.object(measurement, "SAM2_FALLBACK", "on"):
            self.assertTrue(measurement.sam2_fallback_enabled())


class SearchStopTests(unittest.TestCase):
    def test_stop_is_checked_before_every_frame(self):
        from unittest.mock import patch

        import numpy as np

        from backend import state
        from backend.search import measurement

        mask = np.zeros((4, 4), dtype=np.uint8)
        analyzed = []
        stop_after = {"frames": 1}

        def analyze(_frame, _enabled, _prompt, _reference=None):
            analyzed.append(1)
            return {"_mask_array": mask, "object": {"confidence": 0.9}}

        with patch.object(state, "reference", {"prompt": "spray bottle", "_mask_array": mask}), \
                patch.object(state.camera, "frame", lambda: np.zeros((4, 4, 3), dtype=np.uint8)), \
                patch.object(measurement, "analyze_camera_frame", analyze), \
                patch.object(measurement, "comparison_metrics", lambda _ref, _live: {"iou": 0.9, "resolutionMismatch": False}), \
                patch.object(measurement, "remember_search_mask", lambda *_args: None), \
                patch.object(measurement, "record_motion"):
            with self.assertRaises(measurement.SearchStopped):
                measurement.measure_current_visual("spray bottle", samples=3,
                                           should_stop=lambda: len(analyzed) >= stop_after["frames"])
        self.assertEqual(len(analyzed), 1)  # The second frame was never taken.


class Sam2FallbackTests(unittest.TestCase):
    def test_sam2_follows_the_last_yoloe_mask_when_yoloe_misses(self):
        from unittest.mock import patch

        import numpy as np

        from backend import state
        from backend.search import measurement

        base = {"scaleRatio": 1.0, "iou": 0.8, "centerDx": 0.0, "centerDy": 0.0, "centerDistance": 0.0,
                "lpips": 0.1, "distance": 0.1, "borderContactFraction": 0.0, "objectClipped": False,
                "resolutionMismatch": False}
        mask = np.zeros((48, 64), dtype=np.uint8)
        mask[10:30, 20:40] = 255
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        yoloe = iter([True] + [False] * 10)  # One YOLOE hit, then only misses.

        def analyze_camera(_frame, _enabled, _prompt, _reference=None):
            hit = next(yoloe)
            return {"_mask_array": mask if hit else None, "object": {"confidence": 0.06} if hit else None}

        class Tracker:
            predictor = object()
            device = "cpu"
            state = None
            seeds = 0

            def seed(self, _frame, _mask):
                Tracker.seeds += 1
                self.state = {"num_frames": 1}

            def track(self, _frame):
                return mask

            def reset(self):
                self.state = None

        reference = {"prompt": "spray bottle", "_mask_array": mask}
        with patch.object(state, "reference", reference), patch.object(state.camera, "frame", lambda: frame), \
                patch.object(state.camera, "source", "usb"), \
                patch.object(measurement, "analyze_camera_frame", analyze_camera), \
                patch.object(measurement, "comparison_metrics", lambda _ref, _live: dict(base)), \
                patch.object(measurement, "search_tracker", Tracker()), patch.object(measurement, "record_motion"), \
                patch.object(measurement, "sam2_fallback_enabled", lambda: True):
            measurement.search_memory.clear()
            first = measurement.measure_current_visual("spray bottle")
            second = measurement.measure_current_visual("spray bottle")  # YOLOE misses every frame now.
        # First measurement: one YOLOE frame, the two misses tracked by SAM 2.
        self.assertEqual(first["sam2TrackedFrames"], 2)
        self.assertEqual(first["segmentedFrames"], "3/3")
        # Second: YOLOE misses all frames, SAM 2 keeps following (at most 2 frames).
        self.assertEqual(second["sam2TrackedFrames"], 2)
        self.assertEqual(Tracker.seeds, 1)


class YoloeMissWarningTests(unittest.TestCase):
    def test_consecutive_misses_are_counted_and_reset_by_a_detection(self):
        from backend.search import measurement

        measurement.yoloe_misses.update(streak=0, max=0, confidence=None)
        for detected in (True, False, False, False, True, False, False):
            measurement.note_yoloe_frame(detected, 0.08 if detected else None)
        warning = measurement.yoloe_warning()
        self.assertEqual(warning["yoloeMissStreak"], 2)
        self.assertEqual(warning["yoloeMissStreakMax"], 3)
        self.assertEqual(warning["yoloeConfidence"], 0.08)


if __name__ == "__main__":
    unittest.main()
