import io
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import json
import subprocess
import sys
import threading
import time

from backend.errors import JointTargetNotReached, MotionStopped, WorkerError
from backend.robots.so101.bridge import ROOT, SO101Bridge, worker_environment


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
            killed = False
            def poll(self):
                return 0 if self.killed else None
            def kill(self):
                self.killed = True
            def wait(self, timeout):
                return 0
        process = SilentProcess()
        bridge.process = process
        bridge.connected = True
        with patch("backend.robots.so101.bridge.select.select", return_value=([], [], [])):
            with self.assertRaisesRegex(WorkerError, "did not answer current_joints"):
                bridge._call("current_joints", timeout_s=0.01)
        # A worker that missed its deadline is stopped, never asked again.
        self.assertTrue(process.killed)
        self.assertIsNone(bridge.process)
        self.assertFalse(bridge.connected)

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


# The real worker loop with a stand-in for the hardware: tests the protocol end to end.
FAKE_WORKER = """
import json, sys, time
from backend.errors import JointTargetNotReached, MotionStopped
import backend.robots.so101.worker as worker

class FakeHardware:
    def __init__(self):
        import threading
        self.stop_requested = threading.Event()
    def request_stop(self):
        self.stop_requested.set()
    def clear_stop(self):
        self.stop_requested.clear()
    def disconnect(self, keep_torque=False):
        pass
    def current_joints(self):
        # A stray line with a foreign ID must never be taken as this answer.
        print(json.dumps({"id": 999, "ok": True, "result": "stale"}), flush=True)
        return [1.0] * 6
    def move_to_joints(self, joints, tolerance_deg=1.0):
        for _ in range(200):
            if self.stop_requested.is_set():
                raise MotionStopped("Motion stopped")
            time.sleep(0.01)
        return joints
    def settle_joints(self, target, tolerance_deg=0.5, settle_timeout_s=4.0):
        if settle_timeout_s > 1:
            raise JointTargetNotReached("did not reach the joint target")
        time.sleep(1.0)
        return target

worker.SO101Hardware = FakeHardware
worker.main()
"""


class WorkerProtocolTests(unittest.TestCase):
    def start(self) -> SO101Bridge:
        bridge = SO101Bridge()
        bridge.process = subprocess.Popen([sys.executable, "-c", FAKE_WORKER], cwd=ROOT, env=worker_environment(),
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        bridge.connected = True
        process = bridge.process

        def cleanup():
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            process.stdin.close()
            process.stdout.close()
        self.addCleanup(cleanup)
        return bridge

    def test_reply_with_another_id_is_ignored(self):
        bridge = self.start()
        self.assertEqual(bridge._call("current_joints", timeout_s=10), [1.0] * 6)
        self.assertEqual(bridge._call("current_joints", timeout_s=10), [1.0] * 6)

    def test_error_type_survives_the_process_boundary(self):
        bridge = self.start()
        with self.assertRaises(JointTargetNotReached):
            bridge._call("settle_joints", timeout_s=10, target=[0.0] * 6, settle_timeout_s=4.0)

    def test_late_reply_is_never_read_by_the_next_call(self):
        bridge = self.start()
        with self.assertRaises(WorkerError):
            bridge._call("settle_joints", timeout_s=0.2, target=[0.0] * 6, settle_timeout_s=0.5)
        with self.assertRaises(WorkerError):
            bridge._call("current_joints", timeout_s=2)

    def test_stop_interrupts_a_running_motion(self):
        bridge = self.start()
        bridge._call("current_joints", timeout_s=10)  # worker is up
        threading.Timer(0.3, bridge.request_stop).start()
        started = time.monotonic()
        with self.assertRaises(MotionStopped):
            bridge._call("move_to_joints", timeout_s=10, joints=[0.0] * 6)
        self.assertLess(time.monotonic() - started, 1.5)  # the motion alone takes 2 s
        bridge._call("clear_stop", timeout_s=5)
        self.assertEqual(bridge._call("current_joints", timeout_s=10), [1.0] * 6)

