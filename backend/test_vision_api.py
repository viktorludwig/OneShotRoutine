import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend import app as api


class VisionApiTests(unittest.TestCase):
    def test_analysis_uses_mask_area_and_normalizes_object(self):
        frame = np.full((80, 100, 3), 255, np.uint8)
        mask = np.zeros((80, 100), np.uint8)
        mask[20:60, 30:50] = 255
        result = api.analyze(frame, True, "spray bottle", mask, None, "Testmaske")
        self.assertEqual(result["object"]["areaPx"], 800)
        self.assertEqual(result["object"]["areaPercent"], 10)
        self.assertEqual(result["object"]["width"], 20)
        self.assertEqual(result["_normalized_array"].shape, (192, 192, 3))

    def test_display_and_search_use_same_distance(self):
        normalized = np.zeros((192, 192, 3), np.uint8)
        ref = {"prompt": "spray bottle", "object": {"areaPx": 100}, "_normalized_array": normalized}
        live = {"object": {"areaPx": 400}, "_normalized_array": normalized}
        with patch.object(api, "reference", ref), patch.object(api, "analyze_camera_frame", return_value=live), \
             patch.object(api.camera, "frame", return_value=np.zeros((2, 2, 3), np.uint8)), \
             patch.object(api, "lpips_distance", return_value=0.2):
            api.add_comparison(live, "spray bottle")
            searched = api.measure_current_distance("spray bottle")
        self.assertEqual(live["comparison"]["distance"], round(searched, 4))

    def test_live_tracking_resolution_change_is_reported(self):
        frame = np.zeros((8, 8, 3), np.uint8)
        with patch.object(api.camera, "frame", return_value=frame), \
             patch.object(api.sam2_tracker, "state", {"num_frames": 1}), \
             patch.object(api.sam2_tracker, "track", side_effect=RuntimeError("Kameraauflösung geändert; Tracking neu starten")), \
             patch.object(api, "tracking_result", None), patch.object(api, "tracking_prompt", "spray bottle"):
            response = TestClient(api.app).get("/api/live-frame", params={
                "segment": "true", "sam2": "true", "prompt": "spray bottle",
            })
        self.assertEqual(response.status_code, 409)
        self.assertIn("Kameraauflösung", response.json()["detail"])


if __name__ == "__main__":
    unittest.main()
