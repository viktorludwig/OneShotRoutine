"""Action packages replace the LeRobot dataset for search and replay."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from backend import app, state
from backend.api import execute as execute_api
from backend.demos import action_package, datasets


def write_package(root: Path, name: str = "bottle_lift", **extra) -> Path:
    path = root / name
    (path / "reference").mkdir(parents=True)
    mask = np.zeros((48, 64), np.uint8)
    mask[10:30, 20:40] = 255
    cv2.imwrite(str(path / "reference/mask.png"), mask)
    cv2.imwrite(str(path / "reference/object.png"), np.full((192, 192, 3), 255, np.uint8))
    pl.DataFrame([{"timestamp": 7.0 + i / 30, "frame_index": 210 + i, "action": [float(i)] * 6,
                   "observation.state": [float(i) + 0.5] * 6} for i in range(60)]).write_parquet(path / "actions.parquet")
    manifest = {
        "format": "oneshot-action/1", "source": {"dataset": "bottle1", "episodeIndex": 0},
        "robot": {"type": "so_follower"}, "fps": 30, "referenceS": 7.0, "endS": 7.0 + 59 / 30,
        "actionCount": 60, "prompt": "bottle",
        "reference": {"width": 64, "height": 48,
                      "object": {"x": 20, "y": 10, "width": 20, "height": 20, "areaPx": 400, "areaPercent": 13.0,
                                 "centerX": 29.5, "centerY": 19.5, "confidence": 0.78, "touchesBorder": False,
                                 "borderContactFraction": 0.0},
                      "files": {"mask": "reference/mask.png", "object": "reference/object.png"}},
    }
    manifest.update(extra)
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


class ActionPackageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        write_package(self.root)
        (self.root / "not_a_package").mkdir()
        self.patch = patch.object(action_package, "PACKAGES_DIR", self.root)
        self.patch.start()
        self.client = TestClient(app.app)

    def tearDown(self):
        self.patch.stop()
        self.temporary.cleanup()
        with state.reference_lock:
            state.reference = None

    def test_packages_are_listed(self):
        data = self.client.get("/api/action-packages").json()
        self.assertEqual([item["name"] for item in data["packages"]], ["bottle_lift"])
        self.assertEqual(data["packages"][0]["actionCount"], 60)

    def test_loaded_package_is_the_reference_with_joints_and_actions(self):
        with patch.object(state.camera, "source", "none"):
            loaded = self.client.post("/api/action-packages/bottle_lift/load").json()
        self.assertEqual(loaded["packageName"], "bottle_lift")
        self.assertEqual(loaded["prompt"], "bottle")
        self.assertTrue(loaded["image"].startswith("data:image/jpeg"))
        ref = state.reference
        self.assertTrue(datasets.has_joint_reference(ref))
        self.assertEqual(int(np.count_nonzero(ref["_mask_array"])), 400)
        self.assertAlmostEqual(datasets.reference_duration(ref), 7.0 + 59 / 30, places=4)
        actions = datasets.reference_actions(ref, 7.0, 7.5)
        self.assertEqual(len(actions), 16)
        self.assertEqual(actions[0].observed_joints, (0.5,) * 6)
        count = self.client.get("/api/demo/actions", params={
            "start_s": 7.0, "end_s": 8.0, "dataset_key": "package:bottle_lift"}).json()
        self.assertEqual(count["count"], 31)

    def test_time_up_to_which_the_object_is_followed_comes_from_the_package(self):
        write_package(self.root, "bottle_follow", replay={"placeMode": "absolute", "followObjectUntilS": 2.5, "fixedPlaceFromS": 7.5})
        loaded = self.client.post("/api/action-packages/bottle_follow/load").json()
        self.assertEqual((loaded["followObjectUntilS"], loaded["fixedPlaceFromS"]), (2.5, 7.5))
        write_package(self.root, "bottle_wrong", replay={"followObjectUntilS": 5, "fixedPlaceFromS": 3})
        self.assertEqual(self.client.post("/api/action-packages/bottle_wrong/load").status_code, 422)

    def test_place_mode_and_search_limits_come_from_the_package(self):
        write_package(self.root, "bottle_place", replay={"placeMode": "relative"},
                      search={"maxLpips": 0.08, "minIou": 0.85})
        with patch.object(state.camera, "source", "none"):
            loaded = self.client.post("/api/action-packages/bottle_place/load").json()
        self.assertEqual(loaded["placeMode"], "relative")
        self.assertEqual(loaded["searchLimits"], {"threshold": 0.08, "minIou": 0.85})
        self.assertFalse(execute_api.place_mode_absolute(state.reference))

    def test_old_packages_keep_the_app_settings(self):
        with patch.object(state.camera, "source", "none"):
            loaded = self.client.post("/api/action-packages/bottle_lift/load").json()
        self.assertIsNone(loaded["placeMode"])
        self.assertEqual(loaded["searchLimits"], {})
        self.assertIsNone(execute_api.place_mode_absolute(state.reference))

    def test_invalid_package_settings_are_refused(self):
        write_package(self.root, "bad_place", replay={"placeMode": "sideways"})
        write_package(self.root, "bad_iou", search={"minIou": 1.5})
        for name in ("bad_place", "bad_iou"):
            self.assertEqual(self.client.post(f"/api/action-packages/{name}/load").status_code, 422)

    def test_names_outside_the_packages_folder_are_refused(self):
        self.assertEqual(self.client.post("/api/action-packages/..%2F..%2Fetc/load").status_code, 404)
        self.assertEqual(self.client.post("/api/action-packages/not_a_package/load").status_code, 404)


if __name__ == "__main__":
    unittest.main()
