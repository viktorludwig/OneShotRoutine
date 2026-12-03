import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend import app as api


class VisionApiTests(unittest.TestCase):
    def test_live_stream_ends_so_reload_can_complete(self):
        frame = np.zeros((16, 16, 3), np.uint8)
        with patch.object(api.camera, "frame", return_value=frame), \
             patch.object(api.time, "monotonic", side_effect=[0, 0, 0, 0, 11]), \
             patch.object(api.time, "sleep"):
            frames = api.camera_mjpeg_frames()
            self.assertIn(b"Content-Type: image/jpeg", next(frames))
            with self.assertRaises(StopIteration):
                next(frames)

    def test_live_stream_sends_fresh_frames_without_segmentation(self):
        first = np.zeros((16, 16, 3), np.uint8)
        second = np.full((16, 16, 3), 255, np.uint8)
        with patch.object(api.camera, "frame", side_effect=[first, second]) as capture, \
             patch.object(api.segmenter, "mask", side_effect=AssertionError("segmentation must not run")), \
             patch.object(api.time, "sleep"):
            frames = api.camera_mjpeg_frames()
            a, b = next(frames), next(frames)
            frames.close()
        self.assertEqual(capture.call_count, 2)
        self.assertTrue(a.startswith(b"--frame\r\nContent-Type: image/jpeg"))
        self.assertNotEqual(a, b)

    def test_ros_pai_stream_and_segmented_snapshot_share_image_size(self):
        frame = np.full((480, 640, 3), (85, 75, 65), np.uint8)
        frame[160:300, 250:380] = (60, 75, 130)
        with patch.object(api, "reference", {"datasetKey": "ros-pai-cube"}), \
             patch.object(api.camera, "source", "gazebo"), \
             patch.object(api.camera, "frame", return_value=frame), \
             patch.object(api.time, "sleep"):
            snapshot = api.analyze_camera_frame(frame, True, "orange cube")
            stream = api.camera_mjpeg_frames()
            payload = next(stream)
            stream.close()
        start = payload.index(b"\xff\xd8")
        end = payload.index(b"\xff\xd9", start) + 2
        streamed = cv2.imdecode(np.frombuffer(payload[start:end], np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(streamed.shape, (480, 480, 3))
        self.assertEqual(snapshot["_mask_array"].shape, streamed.shape[:2])
        self.assertEqual((snapshot["width"], snapshot["height"]), (480, 480))

    def test_gazebo_demo_reference_uses_simulated_spray_mask(self):
        frame = np.full((80, 100, 3), (180, 180, 180), np.uint8)
        frame[20:60, 30:50] = (0, 0, 220)
        ok, data = cv2.imencode(".png", frame)
        self.assertTrue(ok)
        with patch.object(api.segmenter, "mask", side_effect=AssertionError("YOLOE should not run")), \
             patch.object(api, "reference", None):
            response = TestClient(api.app).post("/api/reference", data={
                "segment": "true", "prompt": "red cylinder", "datasetKey": "gazebo-demo",
                "demoStartS": "1", "episodeIndex": "0",
            }, files={"file": ("frame.png", data.tobytes(), "image/png")})
        self.assertEqual(response.status_code, 200)
        self.assertGreater(response.json()["object"]["areaPx"], 700)

    def test_analysis_uses_mask_area_and_normalizes_object(self):
        frame = np.full((80, 100, 3), 255, np.uint8)
        mask = np.zeros((80, 100), np.uint8)
        mask[20:60, 30:50] = 255
        result = api.analyze(frame, True, "spray bottle", mask, None, "Testmaske")
        self.assertEqual(result["object"]["areaPx"], 800)
        self.assertEqual(result["object"]["areaPercent"], 10)
        self.assertEqual(result["object"]["width"], 20)
        self.assertEqual(result["_normalized_array"].shape, (192, 192, 3))
        self.assertEqual(int(result["_mask_array"].sum()), 800 * 255)

    def test_analysis_distinguishes_short_border_contact(self):
        frame = np.full((80, 100, 3), 255, np.uint8)
        mask = np.zeros((80, 100), np.uint8)
        mask[20:60, 3:22] = 255
        mask[39:41, :3] = 255
        result = api.analyze(frame, True, "spray bottle", mask, None, "Testmaske")
        self.assertTrue(result["object"]["touchesBorder"])
        self.assertLessEqual(result["object"]["borderContactFraction"], 0.15)

    def test_display_and_search_use_same_distance(self):
        normalized = np.zeros((192, 192, 3), np.uint8)
        ref_mask = np.zeros((10, 10), np.uint8)
        ref_mask[2:6, 2:6] = 255
        live_mask = np.zeros((10, 10), np.uint8)
        live_mask[2:6, 4:8] = 255
        ref = {"prompt": "spray bottle", "object": {"areaPx": 100, "centerX": 4, "centerY": 4},
               "width": 10, "height": 10, "_normalized_array": normalized, "_mask_array": ref_mask}
        live = {"object": {"areaPx": 400, "centerX": 6, "centerY": 4},
                "width": 10, "height": 10, "_normalized_array": normalized, "_mask_array": live_mask}
        with patch.object(api, "reference", ref), patch.object(api, "analyze_camera_frame", return_value=live), \
             patch.object(api.camera, "frame", return_value=np.zeros((2, 2, 3), np.uint8)), \
             patch.object(api, "lpips_distance", return_value=0.2):
            api.add_comparison(live, "spray bottle")
            searched = api.measure_current_distance("spray bottle")
        self.assertEqual(live["comparison"]["distance"], round(searched, 4))
        self.assertAlmostEqual(live["comparison"]["iou"], 1 / 3, places=3)
        self.assertEqual(live["comparison"]["centerDx"], 0.2)
        self.assertEqual(live["comparison"]["centerDistance"], 0.2)

    def test_search_progress_exposes_each_measured_frame(self):
        mask = np.zeros((10, 10), np.uint8)
        mask[2:6, 2:6] = 255
        normalized = np.zeros((192, 192, 3), np.uint8)
        obj = {"areaPx": 16, "centerX": 4, "centerY": 4}
        ref = {"prompt": "spray bottle", "object": obj, "width": 10, "height": 10,
               "_normalized_array": normalized, "_mask_array": mask}
        live = {"image": "data:image/png;base64,test", "object": obj, "width": 10, "height": 10,
                "_normalized_array": normalized, "_mask_array": mask}
        with patch.object(api, "reference", ref), patch.object(api, "search_progress",
                                                        {"active": True, "sequence": 0, "analysis": None}) as progress, \
             patch.object(api, "analyze_camera_frame", return_value=live), \
             patch.object(api.camera, "frame", return_value=np.zeros((10, 10, 3), np.uint8)), \
             patch.object(api, "lpips_distance", return_value=0.05):
            measured = api.measure_current_visual("spray bottle")
            first = TestClient(api.app).get("/api/robot/search/progress?since=0").json()
            duplicate = TestClient(api.app).get("/api/robot/search/progress?since=1").json()
            self.assertEqual(progress["sequence"], 1)
        self.assertEqual(first["analysis"]["comparison"], measured)
        self.assertEqual(first["analysis"]["image"], live["image"])
        self.assertIsNone(duplicate["analysis"])

    def test_size_ratio_uses_image_fraction_across_camera_resolutions(self):
        ref = {"object": {"areaPx": 100, "centerX": 10, "centerY": 10},
               "width": 100, "height": 100}
        live = {"object": {"areaPx": 400, "centerX": 20, "centerY": 20},
                "width": 200, "height": 200}
        metrics = api.comparison_metrics(ref, live)
        self.assertEqual(metrics["scaleRatio"], 1.0)
        self.assertEqual(metrics["centerDistance"], 0.0)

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
