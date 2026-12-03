import os
import io
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.so101_bridge import ROOT, SO101Bridge, worker_environment


class WorkerEnvironmentTests(unittest.TestCase):
    def test_disconnect_cleans_up_when_worker_pipe_is_broken(self):
        bridge = SO101Bridge()
        class BrokenProcess:
            stdin = io.StringIO()
            def poll(self):
                return None
            def wait(self, timeout):
                return 0
        bridge.process = BrokenProcess()
        bridge.connected = True
        with patch.object(bridge, "_call", side_effect=BrokenPipeError("closed")):
            bridge.close()
        self.assertIsNone(bridge.process)
        self.assertFalse(bridge.connected)

    def test_worker_call_times_out_instead_of_waiting_forever(self):
        bridge = SO101Bridge()
        class SilentProcess:
            stdin = io.StringIO()
            stdout = io.StringIO()
            def poll(self):
                return None
        bridge.process = SilentProcess()
        with patch("backend.so101_bridge.select.select", return_value=([], [], [])):
            with self.assertRaisesRegex(RuntimeError, "antwortet nicht auf current_joints"):
                bridge._call("current_joints", timeout_s=0.01)

    def test_project_model_cache_does_not_move_existing_calibration(self):
        with patch.dict(os.environ, {}, clear=True):
            env = worker_environment()
        self.assertEqual(env["HF_HOME"], str(ROOT / ".model-cache/huggingface"))
        self.assertEqual(env["HF_LEROBOT_CALIBRATION"],
                         str(Path.home() / ".cache/huggingface/lerobot/calibration"))

    def test_explicit_lerobot_calibration_path_is_preserved(self):
        with patch.dict(os.environ, {"HF_LEROBOT_CALIBRATION": "/tmp/calibration",
                                      "HF_HOME": "/tmp/hf"}, clear=True):
            env = worker_environment()
        self.assertEqual(env["HF_LEROBOT_CALIBRATION"], "/tmp/calibration")
        self.assertEqual(env["HF_HOME"], "/tmp/hf")

    def test_lerobot_home_controls_default_calibration(self):
        with patch.dict(os.environ, {"HF_LEROBOT_HOME": "/tmp/lerobot"}, clear=True):
            env = worker_environment()
        self.assertEqual(env["HF_LEROBOT_CALIBRATION"], "/tmp/lerobot/calibration")


if __name__ == "__main__":
    unittest.main()
