"""YOLOE inference on the server behind YOLOE_URL."""

import unittest

import httpx
import numpy as np

from backend.vision.yoloe_remote import RemoteSegmentation, YoloeServerError, predict_endpoint


def square(x0, y0, size):
    return {"x": [x0, x0 + size, x0 + size, x0], "y": [y0, y0, y0 + size, y0 + size]}


class RemoteSegmentationTests(unittest.TestCase):
    def client(self, handler):
        return RemoteSegmentation("http://yoloe.test:8000/predict", client=httpx.Client(
            transport=httpx.MockTransport(handler)))

    def test_largest_plausible_detection_becomes_the_mask(self):
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["body"] = request.content
            return httpx.Response(200, json={"prompts": ["spray bottle"], "detections": [
                {"confidence": 0.6, "segments": square(10, 10, 20)},    # Small, most confident.
                {"confidence": 0.4, "segments": square(50, 20, 40)},    # Larger, plausible: chosen.
                {"confidence": 0.1, "segments": square(0, 0, 90)},      # Large but implausible.
            ]})

        mask, confidence = self.client(handler).mask(np.zeros((120, 160, 3), dtype=np.uint8), "spray bottle")
        self.assertEqual(seen["url"], "http://yoloe.test:8000/predict")
        self.assertIn(b'name="prompts"', seen["body"])
        self.assertIn(b"spray bottle", seen["body"])
        self.assertEqual(confidence, 0.4)
        self.assertEqual(mask.shape, (120, 160))
        ys, xs = np.nonzero(mask)
        self.assertEqual((xs.min(), ys.min(), xs.max(), ys.max()), (50, 20, 90, 60))

    def test_no_detection_gives_no_mask(self):
        mask, confidence = self.client(lambda _request: httpx.Response(
            200, json={"prompts": ["spray"], "detections": []})).mask(np.zeros((10, 10, 3), np.uint8), "spray")
        self.assertIsNone(mask)
        self.assertIsNone(confidence)

    def test_unreachable_server_raises_a_clear_error(self):
        def handler(request):
            raise httpx.ConnectError("refused", request=request)

        with self.assertRaisesRegex(YoloeServerError, "not reachable"):
            self.client(handler).mask(np.zeros((10, 10, 3), np.uint8), "spray")

    def test_url_with_or_without_predict_path(self):
        self.assertEqual(predict_endpoint("http://192.168.178.30:8000"), "http://192.168.178.30:8000/predict")
        self.assertEqual(predict_endpoint("http://192.168.178.30:8000/predict/"),
                         "http://192.168.178.30:8000/predict")
        with self.assertRaises(ValueError):
            predict_endpoint("192.168.178.30:8000")


if __name__ == "__main__":
    unittest.main()
