"""Live camera frames must share the training frames' aspect ratio."""

import unittest
from unittest.mock import patch

import numpy as np

from backend import state
from backend.search import measurement
from backend.vision import analysis
from backend.vision import camera as vision_camera
from backend.vision.visual_matching import aspect_mismatch, compare_images


def image(width, height):
    return {"width": width, "height": height,
            "object": {"areaPx": 1000, "centerX": width / 2, "centerY": height / 2}}


class ResolutionTests(unittest.TestCase):
    def test_720p_live_frame_does_not_match_480p_training_frame(self):
        self.assertTrue(aspect_mismatch(image(640, 480), image(1280, 720)))
        self.assertFalse(aspect_mismatch(image(640, 480), image(1280, 960)))  # Same 4:3 view.
        metrics = compare_images(image(640, 480), image(1280, 720), lambda a, b: 0.0)
        self.assertTrue(metrics["resolutionMismatch"])
        self.assertEqual(metrics["liveSize"], "1280×720")

    def test_camera_defaults_to_lerobot_recording_mode(self):
        with patch.dict("os.environ", {}, clear=False):
            camera = vision_camera.Camera()
        self.assertEqual((camera.width, camera.height), (640, 480))
        self.assertFalse(camera.set_resolution(640, 480))
        self.assertTrue(camera.set_resolution(1280, 960))
        self.assertEqual((camera.width, camera.height), (1280, 960))

    def test_search_measurement_refuses_mismatched_aspect_ratio(self):
        ref = {"prompt": "spray bottle", "_mask_array": np.ones((480, 640), np.uint8), **image(640, 480)}
        live = {"_mask_array": np.ones((720, 1280), np.uint8), **image(1280, 720)}

        class Camera:
            source = "usb"

            def frame(self):
                return np.zeros((720, 1280, 3), np.uint8)

        with patch.object(state, "reference", ref), patch.object(state, "camera", Camera()), \
             patch.object(measurement, "analyze_camera_frame", return_value=live), \
             patch.object(analysis, "lpips_distance", return_value=0.0):
            with self.assertRaisesRegex(RuntimeError, "aspect ratios"):
                measurement.measure_current_visual("spray bottle")


if __name__ == "__main__":
    unittest.main()


class LargestBlobTests(unittest.TestCase):
    def test_only_the_larger_of_two_blobs_counts_as_the_object(self):
        import numpy as np

        from backend.vision.analysis import analyze

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mask = np.zeros((480, 640), dtype=np.uint8)
        mask[200:300, 100:160] = 255   # The object.
        mask[220:250, 500:520] = 255   # A smaller second blob.
        result = analyze(frame, True, "bottle", mask, 0.9, "Test")
        self.assertEqual(result["object"]["areaPx"], 100 * 60)
        self.assertAlmostEqual(result["object"]["centerX"], 129.5, places=1)
