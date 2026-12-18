"""Two-arm XLeRobot recordings: one dataset entry, only the arms that move are needed."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl
from fastapi.testclient import TestClient

from backend import app as api
from backend import state
from backend.api import reference as reference_api
from backend.demos import datasets
from backend.demos.replay import load_demo_actions

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
NAMES = [f"{arm}_{joint}" for arm in ("left", "right") for joint in JOINTS]


def write_two_arm_dataset(root: Path) -> Path:
    path = root / "niche9_20261215_000000"
    (path / "meta").mkdir(parents=True)
    (path / "videos").mkdir()
    (path / "data/chunk-000").mkdir(parents=True)
    features = {"action": {"names": NAMES}, "observation.state": {"names": NAMES},
                **{f"observation.images.{name}": {"shape": [480, 640, 3]} for name in ("left", "center", "right")}}
    (path / "meta/info.json").write_text(json.dumps({"total_episodes": 1, "fps": 30, "robot_type": "bi_so_follower",
                                                     "features": features}))
    rows = [{"episode_index": 0, "frame_index": i, "timestamp": i / 30,
             "action": [float(i)] * 6 + [100.0 + i] * 6, "observation.state": [float(-i)] * 6 + [-100.0 - i] * 6}
            for i in range(30)]
    pl.DataFrame(rows).write_parquet(path / "data/chunk-000/file-000.parquet")
    return path


class TwoArmDatasetTests(unittest.TestCase):
    def test_each_arm_is_a_view_with_its_own_wrist_camera(self):
        with tempfile.TemporaryDirectory() as root:
            path = write_two_arm_dataset(Path(root))
            sources = datasets._sources(path.name, path)
        self.assertEqual(set(sources), {f"{path.name}:left", f"{path.name}:right"})
        self.assertEqual(sources[f"{path.name}:right"].video_key, "observation.images.right")
        self.assertEqual(sources[f"{path.name}:right"].arm, "right")

    def test_only_the_selected_arms_joints_are_replayed(self):
        with tempfile.TemporaryDirectory() as root:
            path = write_two_arm_dataset(Path(root))
            right = load_demo_actions(path, 0.0, 0.1, arm="right")
            left = load_demo_actions(path, 0.0, 0.1, arm="left")
        self.assertEqual(right[1].joints, (101.0,) * 6)
        self.assertEqual(right[1].observed_joints, (-101.0,) * 6)
        self.assertEqual(left[1].joints, (1.0,) * 6)

    def test_recording_date_comes_from_the_folder_name(self):
        with tempfile.TemporaryDirectory() as root:
            path = write_two_arm_dataset(Path(root))
            renamed = path.with_name("niche9_20261215_000000_newcal")
            path.rename(renamed)
            self.assertEqual(datasets.dataset_created_at(renamed), "2026-12-15T00:00:00")
            plain = renamed.with_name("plain")
            renamed.rename(plain)
            self.assertTrue(datasets.dataset_created_at(plain).startswith("20"))  # Metadata time instead.

    def test_dataset_list_has_one_entry_per_recording_newest_first(self):
        sources = {
            "old": datasets.DatasetSource(Path("/r/old_20261101_000000")),
            "new:right": datasets.DatasetSource(Path("/r/new_20261215_120000"), "observation.images.right", "right"),
            "new:left": datasets.DatasetSource(Path("/r/new_20261215_120000"), "observation.images.left", "left"),
            "mid": datasets.DatasetSource(Path("/r/mid_20261201_000000")),
        }
        from backend.api import demos as demos_api
        with patch.object(demos_api, "demo_sources", return_value=sources):
            keys = [entry["key"] for entry in TestClient(api.app).get("/api/demo/datasets").json()["datasets"]]
        self.assertEqual(keys, ["new", "mid", "old"])

    def test_export_needs_a_segmented_dataset_reference(self):
        with patch.object(state, "reference", {"prompt": "jar", "object": None, "datasetKey": "tele-test",
                                               "demoStartS": 1.0}), \
             patch.object(reference_api, "is_demo_dataset", return_value=True):
            response = TestClient(api.app).post("/api/action-packages/export", json={"name": "jar", "end_s": 3})
        self.assertEqual(response.status_code, 409)
        self.assertIn("adjust the prompt", response.json()["detail"])

    def test_export_passes_reference_arm_and_search_limits(self):
        source = datasets.DatasetSource(Path("/data/niche9"), "observation.images.right", "right")
        ref = {"prompt": "jar", "object": {"areaPx": 10}, "datasetKey": "niche9:right", "demoStartS": 1.5,
               "episodeIndex": 0}
        with tempfile.TemporaryDirectory() as root, \
             patch.object(state, "reference", ref), \
             patch.object(reference_api, "is_demo_dataset", return_value=True), \
             patch.object(reference_api, "demo_source", return_value=source), \
             patch.object(reference_api.action_package, "PACKAGES_DIR", Path(root)), \
             patch.object(reference_api.action_package, "list_packages", return_value=[{"name": "jar_right"}]), \
             patch.object(reference_api, "export") as export:
            response = TestClient(api.app).post("/api/action-packages/export", json={
                "name": "jar_right", "end_s": 9.0, "place_mode": "relative", "threshold": 0.2, "min_iou": 0.7,
                "max_scale_error": 0.15, "radius_cm": 10, "max_roll_deg": 30})
        self.assertEqual(response.status_code, 200, response.text)
        args, kwargs = export.call_args
        self.assertEqual(args[0], Path("/data/niche9"))
        self.assertEqual((kwargs["arm"], kwargs["reference_s"], kwargs["end_s"], kwargs["prompt"]), ("right", 1.5, 9.0, "jar"))
        self.assertEqual(kwargs["place_mode"], "relative")
        self.assertEqual(kwargs["search_limits"], {"maxLpips": 0.2, "minIou": 0.7, "maxScaleError": 0.15,
                                                   "radiusCm": 10.0, "maxRollDeg": 30.0})


if __name__ == "__main__":
    unittest.main()
