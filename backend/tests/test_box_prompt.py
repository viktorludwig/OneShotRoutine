"""Objects selected with a drawn box instead of a text."""

import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend import app as api
from backend import state
from backend.demos import action_package
from backend.vision import analysis, segmentation
from backend.vision.yoloe_remote import RemoteSegmentation, YoloeServerError

FRAME = np.full((80, 100, 3), 180, np.uint8)
BOX = [20, 10, 60, 50]


def mask_at(x0, y0, x1, y1):
    mask = np.zeros((80, 100), np.uint8)
    mask[y0:y1, x0:x1] = 255
    return mask


class BoxGeometryTests(unittest.TestCase):
    def test_box_is_ordered_and_clipped_to_the_image(self):
        self.assertEqual(segmentation.visual_prompt(FRAME, [60, 50, -5, 10]).box, (0.0, 10.0, 60.0, 50.0))

    def test_unusable_boxes_are_rejected(self):
        for box in ([1, 2, 3], [10, 10, 12, 40], [0, 0, float("nan"), 50]):
            with self.assertRaises(ValueError):
                segmentation.visual_prompt(FRAME, box)

    def test_outline_is_the_same_for_a_patchy_mask_and_ignores_specks(self):
        full = mask_at(20, 10, 60, 50)
        patchy = full.copy()
        patchy[20:40, 25:55] = 0  # the see-through middle
        patchy[70:72, 90:92] = 255  # far speck
        np.testing.assert_array_equal(segmentation.filled_outline(patchy) > 0, full > 0)

    def test_server_refuses_a_box_instead_of_searching_the_text(self):
        with self.assertRaises(YoloeServerError):
            RemoteSegmentation("http://localhost:9").mask(FRAME, "lid", visual=segmentation.visual_prompt(FRAME, BOX))


class BoxReferenceTests(unittest.TestCase):
    def setUp(self):
        self.reference = dict(analysis.analyze(FRAME, True, "lid", mask_at(0, 60, 99, 79), 0.4, "test"),
                              demoStartS=3.0, episodeIndex=2, _frame_array=FRAME)
        self.client = TestClient(api.app)

    def test_box_changes_the_mask_and_is_used_for_live_frames(self):
        seen = []

        def fake(_frame, _prompt, prefer=None, visual=None):
            seen.append(visual)
            return mask_at(22, 12, 58, 50), 0.8

        with patch.object(state, "reference", self.reference), patch.object(state.segmenter, "mask", side_effect=fake):
            body = self.client.post("/api/reference/prompt", json={"prompt": "lid", "box": BOX}).json()
            self.assertEqual(body["promptBox"], BOX)
            self.assertEqual((body["demoStartS"], body["episodeIndex"]), (3.0, 2))
            analysis.analyze_camera_frame(FRAME, True, "lid", state.reference)
            self.assertIs(seen[1], seen[0])  # same embedding, not computed again
            # A text afterwards replaces the box.
            body = self.client.post("/api/reference/prompt", json={"prompt": "lid"}).json()
            self.assertIsNone(body["promptBox"])
            self.assertTrue(body["embedding"])
            analysis.analyze_camera_frame(FRAME, True, "lid", state.reference)
            # Searched by the look of what the text found, with its mask as it is.
            self.assertEqual((seen[-1].box, seen[-1].drawn), ((22, 12, 58, 50), False))

    def test_image_shows_the_box_as_it_was_drawn(self):
        frame = np.full((80, 100, 3), 60, np.uint8)
        image = analysis.drawn_box_image(frame, mask_at(30, 30, 50, 40), [20, 10, 60, 70])
        changed = np.argwhere(np.any(image != frame, axis=2))
        # Box edges plus the 2 px line; the mask's own extent gets no rectangle.
        self.assertTrue(np.all(np.abs(changed.min(0) - (10, 20)) <= 1) and np.all(np.abs(changed.max(0) - (70, 60)) <= 1))
        self.assertTrue(np.array_equal(image[20:28, 25:55], frame[20:28, 25:55]))

    def test_text_stays_if_the_object_is_not_recognised_by_its_look(self):
        def fake(_frame, _prompt, prefer=None, visual=None):
            return (None, None) if visual is not None else (mask_at(22, 12, 58, 50), 0.4)

        with patch.object(state.segmenter, "mask", side_effect=fake):
            result = analysis.analyze_reference(FRAME, "lid")
        self.assertEqual((result["embedding"], result["_visual"], result["object"]["confidence"]), (False, None, 0.4))

    def test_text_stays_with_a_server_that_only_knows_text(self):
        server = RemoteSegmentation("http://localhost:9")
        with patch.object(state, "segmenter", server), \
                patch.object(server, "mask", return_value=(mask_at(22, 12, 58, 50), 0.4)) as mask:
            self.assertFalse(analysis.analyze_reference(FRAME, "lid")["embedding"])
        mask.assert_called_once()

    def test_mask_outside_the_box_is_rejected_and_keeps_the_reference(self):
        with patch.object(state, "reference", self.reference), \
                patch.object(state.segmenter, "mask", return_value=(mask_at(70, 55, 95, 79), 0.8)):
            response = self.client.post("/api/reference/prompt", json={"prompt": "lid", "box": BOX})
            self.assertIs(state.reference, self.reference)
        self.assertEqual(response.status_code, 422)
        self.assertIn("other than the object in the box", response.json()["detail"])

    def test_new_frame_with_box_and_raw_frame_for_drawing(self):
        png = cv2.imencode(".png", FRAME)[1].tobytes()
        with patch.object(state, "reference", None), \
                patch.object(state.segmenter, "mask", return_value=(mask_at(22, 12, 58, 50), 0.8)):
            body = self.client.post("/api/reference", data={"prompt": "lid", "box": json.dumps(BOX)},
                                    files={"file": ("f.png", png, "image/png")}).json()
            raw = self.client.get("/api/reference/frame")
            bad = self.client.post("/api/reference", data={"prompt": "lid", "box": "[1]"},
                                   files={"file": ("f.png", png, "image/png")})
        self.assertEqual(body["promptBox"], BOX)
        np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(raw.content, np.uint8), 1), FRAME)
        self.assertEqual(bad.status_code, 422)


class BoxPackageTests(unittest.TestCase):
    def test_package_restores_the_box_and_requires_its_image(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lid"
            (path / "reference").mkdir(parents=True)
            for name, image in (("mask.png", mask_at(*BOX)), ("object.png", FRAME), ("frame.jpg", FRAME)):
                cv2.imwrite(str(path / "reference" / name), image)
            files = {"mask": "reference/mask.png", "object": "reference/object.png", "frame": "reference/frame.jpg"}
            manifest = {"format": "oneshot-action/1", "prompt": "lid", "referenceS": 1, "endS": 2,
                        "source": {"episodeIndex": 0},
                        "reference": {"width": 100, "height": 80, "object": {}, "box": BOX, "files": files}}
            (path / "manifest.json").write_text(json.dumps(manifest))
            reference = action_package.load_reference(path)
            self.assertEqual(reference["promptBox"], BOX)
            self.assertEqual(analysis.reference_visual(reference, "lid").box, tuple(BOX))
            manifest["reference"]["boxFrom"] = "text"
            (path / "manifest.json").write_text(json.dumps(manifest))
            reference = action_package.load_reference(path)
            self.assertIsNone(reference["promptBox"])
            self.assertFalse(reference["_visual"].drawn)
            del files["frame"]
            (path / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                action_package.load_reference(path)


if __name__ == "__main__":
    unittest.main()
