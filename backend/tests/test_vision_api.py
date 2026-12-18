import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend import app as api
from backend import state
from backend.api import camera as camera_api
from backend.search import measurement
from backend.vision import analysis


class VisionApiTests(unittest.TestCase):
    def test_live_stream_ends_so_reload_can_complete(self):
        frame = np.zeros((16, 16, 3), np.uint8)
        with patch.object(state.camera, "frame", return_value=frame), \
             patch.object(time, "monotonic", side_effect=[0, 0, 0, 0, 11]), \
             patch.object(time, "sleep"):
            frames = camera_api.camera_mjpeg_frames()
            self.assertIn(b"Content-Type: image/jpeg", next(frames))
            with self.assertRaises(StopIteration):
                next(frames)

    def test_live_stream_sends_fresh_frames_without_segmentation(self):
        first = np.zeros((16, 16, 3), np.uint8)
        second = np.full((16, 16, 3), 255, np.uint8)
        with patch.object(state.camera, "frame", side_effect=[first, second]) as capture, \
             patch.object(state.segmenter, "mask", side_effect=AssertionError("segmentation must not run")), \
             patch.object(time, "sleep"):
            frames = camera_api.camera_mjpeg_frames()
            a, b = next(frames), next(frames)
            frames.close()
        self.assertEqual(capture.call_count, 2)
        self.assertTrue(a.startswith(b"--frame\r\nContent-Type: image/jpeg"))
        self.assertNotEqual(a, b)

    def test_ros_pai_stream_and_segmented_snapshot_share_image_size(self):
        frame = np.full((480, 640, 3), (85, 75, 65), np.uint8)
        frame[160:300, 250:380] = (60, 75, 130)
        with patch.object(state, "reference", {"datasetKey": "ros-pai-cube"}), \
             patch.object(state.camera, "source", "gazebo"), \
             patch.object(state.camera, "frame", return_value=frame), \
             patch.object(time, "sleep"):
            snapshot = measurement.analyze_camera_frame(frame, True, "orange cube")
            stream = camera_api.camera_mjpeg_frames()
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
        with patch.object(state.segmenter, "mask", side_effect=AssertionError("YOLOE should not run")), \
             patch.object(state, "reference", None):
            response = TestClient(api.app).post("/api/reference", data={
                "segment": "true", "prompt": "red cylinder", "datasetKey": "gazebo-demo",
                "demoStartS": "1", "episodeIndex": "0",
            }, files={"file": ("frame.png", data.tobytes(), "image/png")})
        self.assertEqual(response.status_code, 200)
        self.assertGreater(response.json()["object"]["areaPx"], 700)

    def test_dataset_reference_errors_name_their_cause(self):
        frame = np.full((80, 100, 3), 180, np.uint8)
        ok, data = cv2.imencode(".png", frame)
        self.assertTrue(ok)

        def post(**fields):
            form = {"segment": "true", "prompt": "glass jar", "datasetKey": "niche:right",
                    "demoStartS": "1", "episodeIndex": "0", **fields}
            return TestClient(api.app).post("/api/reference", data=form,
                                            files={"file": ("frame.png", data.tobytes(), "image/png")})

        no_object = dict(analysis.analyze(frame, False, "glass jar"), object=None)
        with patch("backend.api.reference.analyze_reference", return_value=no_object), \
             patch("backend.api.reference.is_demo_dataset", side_effect=lambda key: key == "niche:right"), \
             patch.object(state, "reference", None):
            missed = post()
            unknown = post(datasetKey="gone")
            unsegmented = post(segment="false")
        self.assertEqual(missed.status_code, 422)
        self.assertIn('YOLOE found no "glass jar"', missed.json()["detail"])
        self.assertIn("Unknown dataset 'gone'", unknown.json()["detail"])
        self.assertIn("Segmentation is switched off", unsegmented.json()["detail"])

    def test_new_prompt_changes_only_the_reference_mask(self):
        frame = np.full((80, 100, 3), 180, np.uint8)
        old_mask = np.zeros((80, 100), np.uint8); old_mask[10:30, 10:30] = 255
        new_mask = np.zeros((80, 100), np.uint8); new_mask[40:70, 50:90] = 255
        ref = dict(analysis.analyze(frame, True, "jar", old_mask, 0.4, "YOLOE local"),
                   datasetKey="niche:right", demoStartS=3.0, episodeIndex=2, _frame_array=frame)
        client = TestClient(api.app)
        with patch.object(state, "reference", ref), \
             patch.object(state.segmenter, "mask", return_value=(None, None)):
            missed = client.post("/api/reference/prompt", json={"prompt": "glass jar"})
            self.assertIs(state.reference, ref)  # YOLOE found nothing: reference unchanged
        self.assertEqual(missed.status_code, 422)
        self.assertIn('YOLOE found no "glass jar"', missed.json()["detail"])
        with patch.object(state, "reference", ref), \
             patch.object(state.segmenter, "mask", return_value=(new_mask, 0.7)):
            changed = client.post("/api/reference/prompt", json={"prompt": "bowl"})
            stored = state.reference
        self.assertEqual(changed.status_code, 200)
        body = changed.json()
        self.assertEqual((body["prompt"], body["datasetKey"], body["demoStartS"], body["episodeIndex"]),
                         ("bowl", "niche:right", 3.0, 2))
        self.assertEqual(body["object"]["areaPx"], 30 * 40)
        self.assertIs(stored["_frame_array"], frame)

    def test_several_yoloe_objects_take_the_one_most_like_the_reference(self):
        from backend.vision.yoloe_remote import select_detection
        confidences = np.array([0.38, 0.23, 0.08])  # the third is too weak (< a quarter of the best)
        areas = np.array([22000, 19000, 30000])
        masks = {0: "funnel", 1: "lid", 2: "table"}
        distance = {"funnel": 0.37, "lid": 0.13, "table": 0.01}
        self.assertEqual(select_detection(confidences, areas), 0)  # no reference: largest plausible
        self.assertEqual(select_detection(confidences, areas, masks.get, distance.get), 1)

    def test_reference_compares_a_weak_detection_behind_a_strong_other_object(self):
        """A glass lid (0.25) next to an opaque object (0.48): the reference decides."""
        from unittest.mock import patch
        from backend.vision.yoloe_remote import select_detection
        confidences = np.array([0.48, 0.25, 0.04])
        areas = np.array([900, 400, 100])
        masks = {0: "other", 1: "lid", 2: "noise"}
        distance = {"other": 0.4, "lid": 0.1, "noise": 0.0}
        with patch("backend.robots.motion_diagnostics.record_motion"):
            self.assertEqual(select_detection(confidences, areas, masks.get, distance.get), 1)
        self.assertEqual(select_detection(confidences, areas), 0)  # Without a reference: unchanged.

    def test_live_frame_passes_reference_preference_to_yoloe(self):
        frame = np.full((80, 100, 3), 180, np.uint8)
        frame[10:40, 10:40] = (0, 0, 200)
        frame[45:75, 55:95] = (0, 200, 0)
        red = np.zeros((80, 100), np.uint8); red[10:40, 10:40] = 255
        green = np.zeros((80, 100), np.uint8); green[45:75, 55:95] = 255
        ref = analysis.analyze(frame, True, "box", red, 0.3, "test")
        seen = {}

        def fake_mask(bgr, prompt, prefer=None):
            seen["prefer"] = prefer
            candidates = [green, red]
            if prefer is None:
                return green, 0.4
            return min(candidates, key=prefer), 0.3

        with patch.object(state.segmenter, "mask", side_effect=fake_mask), \
             patch.object(analysis, "lpips_distance", side_effect=lambda a, b: float(np.abs(a.astype(int) - b.astype(int)).mean())):
            chosen = analysis.analyze_camera_frame(frame, True, "box", ref)
            self.assertIsNotNone(seen["prefer"])
            plain = analysis.analyze_camera_frame(frame, True, "box")
            self.assertIsNone(seen["prefer"])
            other_prompt = analysis.analyze_camera_frame(frame, True, "bottle", ref)
            self.assertIsNone(seen["prefer"])  # the reference belongs to another prompt
        self.assertEqual((chosen["object"]["x"], chosen["object"]["y"]), (10, 10))
        self.assertEqual((plain["object"]["x"], plain["object"]["y"]), (55, 45))
        self.assertEqual(other_prompt["object"]["x"], 55)

    def test_analysis_uses_mask_area_and_normalizes_object(self):
        frame = np.full((80, 100, 3), 255, np.uint8)
        mask = np.zeros((80, 100), np.uint8)
        mask[20:60, 30:50] = 255
        result = analysis.analyze(frame, True, "spray bottle", mask, None, "Testmaske")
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
        result = analysis.analyze(frame, True, "spray bottle", mask, None, "Testmaske")
        self.assertTrue(result["object"]["touchesBorder"])
        self.assertLessEqual(result["object"]["borderContactFraction"], 0.15)

    def test_comparison_reports_iou_and_center_offset(self):
        normalized = np.zeros((192, 192, 3), np.uint8)
        ref_mask = np.zeros((10, 10), np.uint8)
        ref_mask[2:6, 2:6] = 255
        live_mask = np.zeros((10, 10), np.uint8)
        live_mask[2:6, 4:8] = 255
        ref = {"prompt": "spray bottle", "object": {"areaPx": 100, "centerX": 4, "centerY": 4},
               "width": 10, "height": 10, "_normalized_array": normalized, "_mask_array": ref_mask}
        live = {"object": {"areaPx": 400, "centerX": 6, "centerY": 4},
                "width": 10, "height": 10, "_normalized_array": normalized, "_mask_array": live_mask}
        with patch.object(state, "reference", ref), patch.object(analysis, "lpips_distance", return_value=0.2):
            analysis.add_comparison(live, "spray bottle")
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
        with patch.object(state, "reference", ref), patch.object(state, "search_progress",
                                                        {"active": True, "sequence": 0, "analysis": None}) as progress, \
             patch.object(measurement, "analyze_camera_frame", return_value=live), \
             patch.object(state.camera, "frame", return_value=np.zeros((10, 10, 3), np.uint8)), \
             patch.object(analysis, "lpips_distance", return_value=0.05):
            measured = measurement.measure_current_visual("spray bottle")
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
        metrics = analysis.comparison_metrics(ref, live)
        self.assertEqual(metrics["scaleRatio"], 1.0)
        self.assertEqual(metrics["centerDistance"], 0.0)

    def test_live_frame_is_measured_like_the_pose_search(self):
        """The live view must show the median measurement the search would take, not its own model."""
        mask = np.zeros((48, 64), np.uint8)
        mask[10:30, 20:40] = 255
        frame = np.zeros((48, 64, 3), np.uint8)
        scales = iter([0.9, 1.2, 1.0])
        shown = []

        def analyze_camera(_frame, enabled, prompt, _reference=None):
            self.assertTrue(enabled)
            result = {"_mask_array": mask, "object": {"confidence": 0.8}, "image": f"frame{len(shown)}",
                      "prompt": prompt, "maskKind": "yoloe"}
            shown.append(result)
            return result

        def metrics(_ref, _live):
            return {"scaleRatio": next(scales), "iou": 0.8, "centerDx": 0.0, "centerDy": 0.0, "centerDistance": 0.0,
                    "lpips": 0.1, "distance": 0.1, "borderContactFraction": 0.0, "objectClipped": False,
                    "resolutionMismatch": False}

        reference = {"prompt": "spray bottle", "_mask_array": mask, "object": {}}
        with patch.object(state, "reference", reference), patch.object(state.camera, "frame", return_value=frame), \
             patch.object(measurement, "analyze_camera_frame", analyze_camera), \
             patch.object(measurement, "comparison_metrics", metrics), \
             patch.object(measurement, "remember_search_mask"):
            response = TestClient(api.app).get("/api/live-frame", params={"prompt": "spray bottle"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(len(shown), measurement.SEARCH_MEASUREMENT_SAMPLES)
        self.assertEqual(data["comparison"]["scaleRatio"], 1.0)  # Median of 0.9, 1.2, 1.0.
        self.assertEqual(data["image"], "frame2")  # The frame closest to the median is shown.
        self.assertEqual(data["segmentedFrames"], "3/3")
        self.assertEqual(data["maskKinds"], {"yoloe": 3})

    def test_live_frame_shows_the_running_search_measurement(self):
        """A search started by RoboCrew must be visible in the app instead of a separate live measurement."""
        analysis_shown = {"image": "search-frame", "comparison": {"iou": 0.5}}
        with patch.dict(state.search_progress, {"active": True, "sequence": 4, "analysis": analysis_shown}), \
             patch.object(camera_api, "measure_view", side_effect=AssertionError("live view must not measure")):
            response = TestClient(api.app).get("/api/live-frame", params={"prompt": "spray bottle"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["image"], "search-frame")
        self.assertTrue(response.json()["searchActive"])
        self.assertEqual(response.json()["searchSequence"], 4)


    def test_mask_colour_shows_whether_yoloe_or_sam2_segmented(self):
        frame = np.zeros((40, 40, 3), np.uint8)
        mask = np.zeros((40, 40), np.uint8)
        mask[10:30, 10:30] = 255
        with patch.object(state.segmenter, "mask", return_value=(mask, 0.9)):
            yoloe = analysis.analyze(frame, True, "spray bottle")
        sam2 = analysis.analyze(frame, True, "spray bottle", mask, None, "SAM 2.1 (YOLOE miss)")
        self.assertEqual((yoloe["maskKind"], sam2["maskKind"]), ("yoloe", "sam2"))
        self.assertNotEqual(yoloe["maskOverlay"], sam2["maskOverlay"])
        self.assertNotEqual(yoloe["image"], sam2["image"])


if __name__ == "__main__":
    unittest.main()
