import unittest

import numpy as np

from backend.so101_worker import ALL_NAMES, SO101Hardware


class FakeKinematics:
    def forward_kinematics(self, joints):
        pose = np.eye(4)
        pose[:3, 3] = np.asarray(joints[:3]) / 1000
        return pose

    def inverse_kinematics(self, current, desired, **_kwargs):
        solved = np.asarray(current, dtype=float).copy()
        solved[:3] = desired[:3, 3] * 1000
        return solved


class FakeRobot:
    def __init__(self, joints):
        self.joints = joints
        self.sent = []

    def get_observation(self):
        return {f"{name}.pos": value for name, value in zip(ALL_NAMES, self.joints)}

    def send_action(self, action):
        self.sent.append(action)
        return action


class RelativeReplayTests(unittest.TestCase):
    def test_demo_translates_from_found_pose_and_keeps_gripper_relative(self):
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 50))
        plan = hardware.plan_relative_actions(
            [[1, 0, 0, 0, 0, 19], [2, 0, 0, 0, 0, 18]],
            [0, 0, 0, 0, 0, 20],
        )
        self.assertEqual(plan["actions"], [[11, 0, 0, 0, 0, 49], [12, 0, 0, 0, 0, 48]])
        self.assertEqual(hardware.robot.sent, [])

    def test_unreachable_relative_pose_is_rejected_before_motion(self):
        class StuckKinematics(FakeKinematics):
            def inverse_kinematics(self, current, desired, **kwargs):
                return np.asarray(current, dtype=float)

        hardware = SO101Hardware()
        hardware.kinematics = StuckKinematics()
        hardware.robot = FakeRobot((0, 0, 0, 0, 0, 50))
        with self.assertRaisesRegex(RuntimeError, "nicht erreichbar"):
            hardware.plan_relative_actions([[10, 0, 0, 0, 0, 50]], [0, 0, 0, 0, 0, 50])
        self.assertEqual(hardware.robot.sent, [])


if __name__ == "__main__":
    unittest.main()
