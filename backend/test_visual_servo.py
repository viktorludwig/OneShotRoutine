"""Visual servoing, median measurements and the fine search's drift guard."""

import math
import unittest

import numpy as np

from backend.pose_search import search_pose_visual
from backend.visual_servo import ServoModel, is_motion_limit, servo_to_reference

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
            raise RuntimeError("XYZ-Ziel mit höchstens 8° Kameraabweichung und sicherem Gelenkpfad nicht erreichbar")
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
        self.assertTrue(is_motion_limit(RuntimeError("Gelenksprung über 8 Einheiten")))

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


class MedianMeasurementTests(unittest.TestCase):
    def test_median_suppresses_single_frame_outlier(self):
        from backend.app import median_metrics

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

        from backend import app

        base = {"scaleRatio": 1.0, "iou": 0.8, "centerDx": 0.0, "centerDy": 0.0, "centerDistance": 0.0,
                "lpips": 0.1, "distance": 0.1, "borderContactFraction": 0.0, "objectClipped": False,
                "resolutionMismatch": False}
        # Detected only in frames 2 and 5 (1.12.: the spray flickered in and out).
        frames = iter([None, {"confidence": 0.12}, None, None, {"confidence": 0.1}, None])

        import numpy as np

        mask = np.full((4, 4), 255, dtype=np.uint8)

        def analyze(_frame, _enabled, _prompt):
            detected = next(frames)
            return {"_mask_array": None if detected is None else mask, "object": detected}

        reference = {"prompt": "spray bottle", "_mask_array": mask}
        with patch.object(app, "reference", reference), \
                patch.object(app.camera, "frame", lambda: np.zeros((4, 4, 3), dtype=np.uint8)), \
                patch.object(app, "track_search_mask", lambda _frame, _prompt: None), \
                patch.object(app, "analyze_camera_frame", analyze), \
                patch.object(app, "comparison_metrics", lambda _ref, _live: dict(base)), \
                patch.object(app, "record_motion"), patch.object(app.robot, "_process", None, create=True):
            metrics = app.measure_current_visual("spray bottle")
        self.assertEqual(metrics["segmentedFrames"], "2/5")
        self.assertAlmostEqual(metrics["detectionConfidence"], 0.11)


class Sam2FallbackTests(unittest.TestCase):
    def test_sam2_follows_the_last_yoloe_mask_when_yoloe_misses(self):
        from unittest.mock import patch

        import numpy as np

        from backend import app

        base = {"scaleRatio": 1.0, "iou": 0.8, "centerDx": 0.0, "centerDy": 0.0, "centerDistance": 0.0,
                "lpips": 0.1, "distance": 0.1, "borderContactFraction": 0.0, "objectClipped": False,
                "resolutionMismatch": False}
        mask = np.zeros((48, 64), dtype=np.uint8)
        mask[10:30, 20:40] = 255
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        yoloe = iter([True] + [False] * 10)  # One YOLOE hit, then only misses.

        def analyze_camera(_frame, _enabled, _prompt):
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
        with patch.object(app, "reference", reference), patch.object(app.camera, "frame", lambda: frame), \
                patch.object(app.camera, "source", "usb"), \
                patch.object(app, "analyze_camera_frame", analyze_camera), \
                patch.object(app, "comparison_metrics", lambda _ref, _live: dict(base)), \
                patch.object(app, "search_tracker", Tracker()), patch.object(app, "record_motion"):
            app.search_memory.clear()
            first = app.measure_current_visual("spray bottle")
            second = app.measure_current_visual("spray bottle")  # YOLOE misses every frame now.
        # First measurement: one YOLOE frame, the two misses tracked by SAM 2.
        self.assertEqual(first["sam2TrackedFrames"], 2)
        self.assertEqual(first["segmentedFrames"], "3/3")
        # Second: YOLOE misses all frames, SAM 2 keeps following (at most 2 frames).
        self.assertEqual(second["sam2TrackedFrames"], 2)
        self.assertEqual(Tracker.seeds, 1)


class YoloeMissWarningTests(unittest.TestCase):
    def test_consecutive_misses_are_counted_and_reset_by_a_detection(self):
        from backend import app

        app.yoloe_misses.update(streak=0, max=0, confidence=None)
        for detected in (True, False, False, False, True, False, False):
            app.note_yoloe_frame(detected, 0.08 if detected else None)
        warning = app.yoloe_warning()
        self.assertEqual(warning["yoloeMissStreak"], 2)
        self.assertEqual(warning["yoloeMissStreakMax"], 3)
        self.assertEqual(warning["yoloeConfidence"], 0.08)


class DriftGuardTests(unittest.TestCase):
    def test_clearly_worse_probe_is_undone_before_next_proposal(self):
        position = np.zeros(3)
        moves = []

        def move_to(target):
            moves.append(np.asarray(target, dtype=float))
            position[:] = target

        def measure():
            # Best view at the origin; any offset worsens position and overlap.
            offset = float(np.linalg.norm(position)) * 10
            return {"centerDx": 0.02 + offset, "centerDy": 0.0, "centerDistance": 0.02 + offset,
                    "scaleRatio": 1.0, "iou": max(0.0, 0.7 - offset), "lpips": 0.3,
                    "objectClipped": False, "borderContactFraction": 0.0}

        search_pose_visual((0.0, 0.0, 0.0), move_to, measure, 0.1, read_position=lambda: tuple(position),
                           max_trials=3, settle_s=0, seed=1, max_roll_deg=0)
        returns = [index for index, target in enumerate(moves) if np.linalg.norm(target) < 1e-9]
        self.assertTrue(returns)  # After a worse probe the arm went back to the best (origin) view.


if __name__ == "__main__":
    unittest.main()
