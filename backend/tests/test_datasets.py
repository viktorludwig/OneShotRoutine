"""LeRobot datasets are discovered from the dataset folder, not a fixed list."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import config
from backend.demos import datasets


def make_dataset(path: Path, episodes: int = 1, complete: bool = True) -> None:
    (path / "meta").mkdir(parents=True)
    (path / "meta/info.json").write_text(json.dumps({"total_episodes": episodes, "fps": 30}))
    if complete:
        (path / "data").mkdir()
        (path / "videos").mkdir()


class DatasetDiscoveryTests(unittest.TestCase):
    def test_new_recordings_next_to_default_dataset_are_found(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            make_dataset(root / "test1")
            make_dataset(root / "bottle1_20261130_001651")
            make_dataset(root / "aborted_recording", episodes=0)
            make_dataset(root / "only_meta", complete=False)
            with patch.object(datasets, "DATASET_DIR", root / "test1"):
                found = datasets.demo_datasets()
                self.assertEqual(found[config.DATASET_KEY], root / "test1")
                self.assertEqual(found["bottle1_20261130_001651"], root / "bottle1_20261130_001651")
                self.assertNotIn("aborted_recording", found)
                self.assertNotIn("only_meta", found)
                self.assertNotIn("test1", found)  # Listed once, under its fixed key.
                self.assertTrue(datasets.is_demo_dataset("bottle1_20261130_001651"))
                self.assertFalse(datasets.is_demo_dataset("unknown"))


if __name__ == "__main__":
    unittest.main()
