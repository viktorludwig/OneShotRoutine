import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

from backend import state
from backend.app import app
from backend.vision import camera as camera_module


class CameraDeviceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "video5").touch()
        (root / "camera_right").symlink_to(root / "video5")
        (root / "camera_gone").symlink_to(root / "video9")  # dangling: camera unplugged
        self.patch = mock.patch.object(camera_module, "CAMERA_LINK_DIR", root)
        self.patch.start()
        self.root = root

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_lists_named_links_with_their_current_device(self):
        self.assertEqual(camera_module.camera_links(),
                         [{"name": "right", "path": str(self.root / "camera_right"), "target": str(self.root / "video5")}])

    def test_named_camera_opens_the_device_the_link_points_to(self):
        cam = camera_module.Camera()
        opened = []

        class FakeCapture:
            def __init__(self, path, *args):
                opened.append(path)
            def set(self, *args):
                return True
            def isOpened(self):
                return False
            def release(self):
                pass

        with mock.patch.object(camera_module.cv2, "VideoCapture", FakeCapture):
            cam.set_index(4, "right")
            cam._capture_loop(4, "right")
        self.assertEqual(opened, [str(self.root / "video5")])
        self.assertIn("camera_right", cam.error)

    def test_lost_camera_drops_the_last_frame_and_reopens(self):
        cam = camera_module.Camera()
        opened = []
        good = np.zeros((4, 4, 3), np.uint8)

        class FlakyCapture:
            def __init__(self, path, *args):
                opened.append(path)
                self.reads = 0
            def set(self, *args):
                return True
            def isOpened(self):
                return True
            def read(self):
                self.reads += 1
                # First device: one frame, then gone (USB reconnect). Second: works.
                if len(opened) == 1 and self.reads > 1:
                    return False, None
                return True, good
            def release(self):
                pass

        with mock.patch.object(camera_module.cv2, "VideoCapture", FlakyCapture), \
             mock.patch.object(camera_module, "MAX_READ_FAILURES", 3):
            cam.set_index(0, "right")
            cam.stop_event.clear()  # set_index closed the (not running) capture
            cam._capture_loop(0, "right")  # returns once the device is lost
            self.assertIsNone(cam.latest)
            self.assertIn("Camera lost", cam.error)
            frame = cam.frame()  # reopens through the link
            cam.close()
        self.assertEqual(len(opened), 2)
        self.assertEqual(frame.shape, good.shape)

    def test_paused_camera_is_not_reopened_by_a_late_request(self):
        cam = camera_module.Camera()
        opened = []

        class Capture:
            def __init__(self, path, *args):
                opened.append(path)
            def set(self, *args):
                return True
            def isOpened(self):
                return True
            def read(self):
                return True, np.zeros((4, 4, 3), np.uint8)
            def release(self):
                pass

        with mock.patch.object(camera_module.cv2, "VideoCapture", Capture):
            cam.set_index(0, "right")
            cam.frame()
            cam.pause()
            with self.assertRaises(camera_module.HTTPException) as raised:
                cam.frame()  # e.g. the live stream still running after "Pause"
            self.assertIn("paused", raised.exception.detail)
            self.assertEqual(len(opened), 1)
            cam.set_index(0, "right")  # "Connect camera"
            cam.frame()
            cam.close()
        self.assertEqual(len(opened), 2)

    def test_unknown_link_is_rejected_by_the_api(self):
        client = TestClient(app)
        with mock.patch.object(state.camera, "set_index") as set_index:
            response = client.post("/api/camera/source", json={"index": 0, "device": "left"})
            self.assertEqual(response.status_code, 404)
            self.assertIn("/dev/camera_left does not exist", response.json()["detail"])
            response = client.post("/api/camera/source", json={"index": 0, "device": "right"})
            self.assertEqual(response.status_code, 200)
            set_index.assert_called_once_with(0, "right")


if __name__ == "__main__":
    unittest.main()
