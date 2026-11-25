import unittest
from types import SimpleNamespace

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
    def test_ik_reweights_orientation_before_declaring_pose_unreachable(self):
        class WeightedKinematics(FakeKinematics):
            def inverse_kinematics(self, current, desired, **kwargs):
                result = np.asarray(current, dtype=float).copy()
                error_mm = 6 if kwargs["orientation_weight"] >= 0.2 else 3
                result[0] = desired[0, 3] * 1000 - error_mm
                return result

        hardware = SO101Hardware()
        hardware.kinematics = WeightedKinematics()
        hardware.robot = FakeRobot((0, 0, 0, 0, 0, 50))
        plan = hardware.plan_relative_actions([[10, 0, 0, 0, 0, 50]], [0, 0, 0, 0, 0, 50])
        self.assertEqual(plan["actions"][0][0], 7)
        self.assertEqual(hardware.robot.sent, [])

    def test_global_planner_keeps_branch_needed_later(self):
        class BranchKinematics(FakeKinematics):
            def __init__(self):
                self.robot = self
                self.joints = np.zeros(6)

            def forward_kinematics(self, joints):
                self.joints = np.asarray(joints, dtype=float)
                pose = np.eye(4)
                pose[0, 3] = self.joints[0] / 1000
                return pose

            def inverse_kinematics(self, seed, desired, **_kwargs):
                target = round(desired[0, 3] * 1000)
                result = np.asarray(seed, dtype=float).copy()
                result[0] = target
                result[3] = (0 if seed[3] < 5 else 10) if target == 1 else 11
                return result

            def self_collisions(self, _include_contacts):
                if 1 < self.joints[0] < 2 and 2 < self.joints[3] < 8:
                    return [SimpleNamespace(parentA=1, parentB=3)]
                return []

        hardware = SO101Hardware()
        hardware.kinematics = BranchKinematics()
        hardware.robot = FakeRobot((0, 0, 0, 0, 0, 50))
        plan = hardware.plan_relative_actions(
            [[1, 0, 0, 10, 0, 50], [2, 0, 0, 11, 0, 50]],
            [0, 0, 0, 0, 0, 50],
        )
        self.assertEqual([row[3] for row in plan["actions"]], [10, 11])
        self.assertEqual(plan["pre_action_waypoints"]["0"][0][3], 5)
        self.assertEqual(hardware.robot.sent, [])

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
                return np.zeros(6, dtype=float)

        hardware = SO101Hardware()
        hardware.kinematics = StuckKinematics()
        hardware.robot = FakeRobot((0, 0, 0, 0, 0, 50))
        with self.assertRaisesRegex(RuntimeError, "nicht erreichbar"):
            hardware.plan_relative_actions([[10, 0, 0, 0, 0, 50]], [0, 0, 0, 0, 0, 50])
        self.assertEqual(hardware.robot.sent, [])


if __name__ == "__main__":
    unittest.main()
