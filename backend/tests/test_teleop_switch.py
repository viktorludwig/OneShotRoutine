"""Switching one leader between two followers (scripts/teleop_switch.py)."""

import unittest

from scripts.teleop_switch import ArmSwitch, status_line


def pose(pan: float, gripper: float = 50.0) -> dict[str, float]:
    return {"shoulder_pan.pos": pan, "gripper.pos": gripper}


class ArmSwitchTest(unittest.TestCase):
    def setUp(self):
        self.switch = ArmSwitch({"left": pose(0), "right": pose(40)}, "left",
                                tolerance=8, catch_up_speed=6)

    def engage(self, leader, start):
        self.switch.update(leader, start)
        return self.switch.update(leader, start + 0.5)

    def test_holds_until_pose_matches(self):
        self.assertIsNone(self.engage(pose(20), 0))
        self.assertFalse(self.switch.following)

    def test_engages_without_jump_then_mirrors(self):
        self.assertEqual(self.engage(pose(6), 0), pose(0))
        self.assertAlmostEqual(self.switch.update(pose(6), 1.0)["shoulder_pan.pos"], 3)
        self.assertEqual(self.switch.update(pose(30), 2), pose(30))

    def test_sweeping_past_the_pose_does_not_engage(self):
        self.assertIsNone(self.switch.update(pose(0), 0))
        self.assertIsNone(self.switch.update(pose(20), 0.2))
        self.assertIsNone(self.switch.update(pose(0), 0.4))

    def test_switch_holds_old_arm_and_waits_for_new_one(self):
        self.engage(pose(0), 0)
        self.switch.update(pose(10), 2)
        self.switch.select("right")
        self.assertIsNone(self.engage(pose(10), 3))
        self.assertEqual(self.switch.goals, {"left": pose(10), "right": pose(40)})
        self.assertIsNotNone(self.engage(pose(40), 4))
        self.assertEqual(self.switch.goals["left"], pose(10))
        # Coming back needs a match with the pose the left arm was left in.
        self.switch.select("left")
        self.assertIsNone(self.engage(pose(40), 5))
        self.assertIsNotNone(self.engage(pose(10), 6))

    def test_open_leader_gripper_does_not_release_the_grip(self):
        self.switch = ArmSwitch({"left": pose(0, gripper=5), "right": pose(40)}, "left")
        self.assertIsNone(self.engage(pose(0, gripper=60), 0))
        self.assertIn("gripper -55", status_line(self.switch, pose(0, gripper=60)))


if __name__ == "__main__":
    unittest.main()
