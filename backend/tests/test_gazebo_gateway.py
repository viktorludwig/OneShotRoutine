import unittest
from unittest.mock import patch
from types import SimpleNamespace

import cv2
import numpy as np

from backend.vision.segmentation import gazebo_spray_mask
from backend.robots.so101.gazebo_gateway import image_to_ppm
from backend.robots.so101.constants import GRIPPER_MIN_RAD, GRIPPER_MAX_RAD, JOINT_NAMES
from backend.robots.so101.gazebo import GazeboRobot


class GazeboGatewayTests(unittest.TestCase):
    def test_rgb_image_with_row_padding_decodes_for_app_camera(self):
        message = SimpleNamespace(width=2, height=1, step=8, encoding="rgb8",
                                  data=bytes([255, 0, 0, 0, 255, 0, 9, 9]))
        frame = cv2.imdecode(np.frombuffer(image_to_ppm(message), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(frame.tolist(), [[[0, 0, 255], [0, 255, 0]]])

    def test_rejects_unsupported_image_encoding(self):
        message = SimpleNamespace(width=1, height=1, step=2, encoding="mono16", data=b"\0\0")
        with self.assertRaises(ValueError):
            image_to_ppm(message)

    def test_example_world_red_spray_is_segmented(self):
        frame = np.full((80, 100, 3), (90, 130, 180), np.uint8)
        cv2.rectangle(frame, (30, 20), (60, 70), (0, 0, 220), -1)
        mask = gazebo_spray_mask(frame)
        self.assertIsNotNone(mask)
        self.assertEqual(int(mask[40, 40]), 255)
        self.assertEqual(int(mask[10, 10]), 0)

    def test_gripper_uses_lerobot_range_not_degrees(self):
        robot = GazeboRobot("http://127.0.0.1:8765")
        state = {"joints_rad": {**dict.fromkeys(JOINT_NAMES, 0.0), "gripper": GRIPPER_MIN_RAD}}
        commands = []
        def request(path, payload=None):
            if path == "/state":
                return state
            commands.append(payload)
            return {"ok": True}
        with patch.object(robot, "_request", side_effect=request):
            self.assertAlmostEqual(robot.get_observation()["gripper.pos"], 0.0)
            robot.send_action({**{f"{name}.pos": 0 for name in JOINT_NAMES}, "gripper.pos": 100})
        self.assertAlmostEqual(commands[0]["joints_rad"]["gripper"], GRIPPER_MAX_RAD)


if __name__ == "__main__":
    unittest.main()
