import unittest

import numpy as np

from backend.visual_matching import MetricProviders, compare_images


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


if __name__ == "__main__":
    unittest.main()
