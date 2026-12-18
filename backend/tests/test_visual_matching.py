import unittest

import numpy as np

from backend.vision.visual_matching import MetricProviders, compare_images


class VisualMatchingTests(unittest.TestCase):
    def test_metric_providers_can_be_replaced_independently(self):
        normalized = np.zeros((2, 2, 3), np.uint8)
        image = {"_normalized_array": normalized}
        calls = []

        def scale(_ref, _live):
            calls.append("scale")
            return 1.25

        def center(_ref, _live):
            calls.append("center")
            return 0.03, -0.04

        def overlap(_ref, _live):
            calls.append("overlap")
            return 0.75

        def perspective(_ref, _live):
            calls.append("perspective")
            return 0.2

        providers = MetricProviders(scale, center, overlap, perspective)
        result = compare_images(image, image, lambda *_: self.fail("default perspective used"),
                                providers=providers)
        self.assertEqual(calls, ["scale", "center", "overlap", "perspective"])
        self.assertEqual(result["scaleRatio"], 1.25)
        self.assertEqual(result["centerDistance"], 0.05)
        self.assertEqual(result["iou"], 0.75)
        self.assertEqual(result["lpips"], 0.2)

    def test_clipped_object_is_reported_to_search(self):
        normalized = np.zeros((2, 2, 3), np.uint8)
        image = {"_normalized_array": normalized, "object": {"touchesBorder": True}}
        providers = MetricProviders(lambda *_: 1, lambda *_: (0, 0),
                                    lambda *_: 1, lambda *_: 0)
        result = compare_images(image, image, lambda *_: 0, providers=providers)
        self.assertTrue(result["objectClipped"])

    def test_shape_is_judged_apart_from_position_size_and_turn(self):
        import cv2

        from backend.vision.visual_matching import shape_alignment

        def pear(cx, cy, size, angle):
            mask = np.zeros((480, 640), np.uint8)
            cv2.circle(mask, (cx, cy), int(40 * size), 255, -1)
            cv2.circle(mask, (cx, cy - int(50 * size)), int(22 * size), 255, -1)
            return cv2.warpAffine(mask, cv2.getRotationMatrix2D((cx, cy), angle, 1), (640, 480))

        ref = {"_mask_array": pear(300, 250, 1, 0)}
        moved = shape_alignment(ref, {"_mask_array": pear(200, 300, 1.4, 0)})
        self.assertGreater(moved["shapeIou"], 0.95)
        self.assertAlmostEqual(moved["imageRotationDeg"], 0, delta=1)
        turned = shape_alignment(ref, {"_mask_array": pear(320, 240, 0.8, -35)})
        self.assertGreater(turned["shapeIou"], 0.95)
        self.assertLess(turned["uprightShapeIou"], 0.75)
        self.assertAlmostEqual(turned["imageRotationDeg"], 35, delta=1)
        sphere = np.zeros((480, 640), np.uint8)
        cv2.circle(sphere, (300, 250), 45, 255, -1)
        round_outline = shape_alignment(ref, {"_mask_array": sphere})
        self.assertLess(round_outline["shapeIou"], 0.8)  # A sphere is no pear, turned or not.

    def test_edge_the_reference_touches_too_is_no_clipping(self):
        from backend.vision.visual_matching import clipped_beyond_reference

        mask = np.zeros((48, 64), np.uint8)
        mask[0:20, 0:30] = 255  # Cut off at the top left in the reference.
        live = mask.copy()
        live[30:40, 40:64] = 255  # And now also at the right edge.
        self.assertEqual(clipped_beyond_reference({"_mask_array": mask}, {"_mask_array": mask}), (False, 0.0))
        clipped, fraction = clipped_beyond_reference({"_mask_array": mask}, {"_mask_array": live})
        self.assertTrue(clipped)
        self.assertAlmostEqual(fraction, 0.25)
        live[0:40, 0:30] = 255  # More of it cut off at the edges the reference touches.
        live[30:40, 40:64] = 0
        self.assertEqual(clipped_beyond_reference({"_mask_array": mask}, {"_mask_array": live}), (False, 0.0))


if __name__ == "__main__":
    unittest.main()
