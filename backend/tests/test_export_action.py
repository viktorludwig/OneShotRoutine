"""Export of one action: rows of the chosen time range only."""

import tempfile
import unittest
from pathlib import Path

import polars as pl

from backend.demos.export_action import ExportError, load_episode_rows


class ExportRowsTests(unittest.TestCase):
    def test_time_range_and_episode_are_selected(self):
        with tempfile.TemporaryDirectory() as root:
            data = Path(root) / "data/chunk-000"
            data.mkdir(parents=True)
            rows = [{"episode_index": episode, "frame_index": i, "timestamp": i / 30,
                     "action": [float(i)] * 6, "observation.state": [float(i)] * 6}
                    for episode in (0, 1) for i in range(90)]
            pl.DataFrame(rows).write_parquet(data / "file-000.parquet")
            selected, duration = load_episode_rows(Path(root), 1, 1.0, 2.0)
            self.assertAlmostEqual(duration, 89 / 30)
            self.assertEqual(selected["frame_index"].to_list(), list(range(30, 61)))
            self.assertTrue((selected["episode_index"] == 1).all())
            to_end, _ = load_episode_rows(Path(root), 0, 2.5, None)
            self.assertEqual(to_end["frame_index"][-1], 89)
            with self.assertRaises(ExportError):
                load_episode_rows(Path(root), 0, 1.0, 5.0)  # Past the episode end.


if __name__ == "__main__":
    unittest.main()
