"""Regression tests for the gravity ratchet on the real SO-101.

The real servos stop a few degrees short of a loaded goal. Sending that
measured (sagged) pose back as the new goal removes the holding force, so the
arm sank about 7 mm per search trial. These tests use a servo model with such a
steady-state error.
"""

import unittest
from unittest.mock import patch

from backend.robot_workflow import align_reference_roll_opening
from backend.so101_worker import ALL_NAMES, SO101Hardware

SAG = (0.0, 0.6, 2.6, 0.0, 0.0, 0.0)  # Loaded shoulder and elbow stop short.


class SaggingServo:
    """Position servo with a constant steady-state error under gravity."""

    def __init__(self, goal):
        self.goal = list(goal)
        self.sent = []

    def get_observation(self):
        return {f"{name}.pos": goal - sag for name, goal, sag in zip(ALL_NAMES, self.goal, SAG)}

    def send_action(self, action):
        self.goal = [action[f"{name}.pos"] for name in ALL_NAMES]
        self.sent.append(self.goal.copy())
        return action


def connected_worker(start=(0.0, -80.0, 78.0, 35.0, -17.0, 25.0)) -> SO101Hardware:
    worker = SO101Hardware()
    worker.robot = SaggingServo(start)
    worker._reset_command_state()
    return worker


class SetpointHoldTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("backend.so101_worker.record_motion")
        patcher.start()
        self.addCleanup(patcher.stop)
        settle = patch("backend.so101_worker.wait_for_joint_settle",
                       side_effect=lambda read, **_kwargs: read())
        settle.start()
        self.addCleanup(settle.stop)
        sleep = patch("backend.so101_worker.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def test_settle_compensates_steady_state_error(self):
        worker = connected_worker()
        target = [0.0, -78.0, 76.0, 35.0, -17.0, 25.0]
        measured = worker.settle_joints(target)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(measured[:5], target[:5])), 0.5)
        self.assertAlmostEqual(worker.joint_offset[2], 2.6, delta=0.5)
        self.assertEqual(worker.last_command, target)  # The logical goal stays unchanged.
        self.assertEqual(worker.last_good_command, target)

    def test_repeated_holds_do_not_lower_the_arm(self):
        worker = connected_worker()
        target = [0.0, -78.0, 76.0, 35.0, -17.0, 25.0]
        worker.settle_joints(target)
        elbow = worker.current_joints()[2]
        for _ in range(8):  # One hold per failed search trial.
            worker.hold_position()
        self.assertAlmostEqual(worker.current_joints()[2], elbow, places=6)
        self.assertEqual(worker.last_command, target)

    def test_hold_returns_to_last_verified_goal_after_failed_step(self):
        worker = connected_worker()
        good = [0.0, -78.0, 76.0, 35.0, -17.0, 25.0]
        worker.settle_joints(good)
        failed = [0.0, -76.0, 75.0, 34.0, -17.0, 25.0]
        worker.send_action(failed)
        held = worker.hold_position(failed)
        self.assertEqual(held, good)
        self.assertEqual(worker.last_command, good)

    def test_roll_move_keeps_loaded_joints_at_their_goals(self):
        worker = connected_worker()
        target = [0.0, -78.0, 76.0, 35.0, -17.0, 25.0]
        worker.settle_joints(target)
        worker.move_to_roll_deg(-5.0)
        measured = worker.current_joints()
        self.assertAlmostEqual(measured[4], -5.0, delta=1.0)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(measured[:4], target[:4])), 0.5)
        self.assertEqual(worker.last_command[:4], target[:4])

    def test_settle_reports_joint_that_cannot_be_compensated(self):
        worker = connected_worker()
        worker.robot.get_observation = lambda: {
            f"{name}.pos": (value - 20.0 if name == "elbow_flex" else value)
            for name, value in zip(ALL_NAMES, worker.robot.goal)}
        with self.assertRaisesRegex(RuntimeError, "elbow_flex bleibt"):
            worker.settle_joints([0.0, -80.0, 78.0, 35.0, -17.0, 25.0])
        self.assertLessEqual(abs(worker.joint_offset[2]), 6.0)  # Bounded correction.

    def test_cartesian_move_reaches_target_without_sinking(self):
        import numpy as np

        class Kinematics:
            # x follows the pan joint, z follows the (loaded) elbow; 1° = 1 mm.
            def forward_kinematics(self, joints):
                pose = np.eye(4)
                pose[0, 3] = joints[0] / 1000
                pose[2, 3] = joints[2] / 1000
                return pose

            def inverse_kinematics(self, seed, pose, **_kwargs):
                solved = np.asarray(seed, dtype=float).copy()
                solved[0] = pose[0, 3] * 1000
                solved[2] = pose[2, 3] * 1000
                return solved

        worker = connected_worker(start=(0.0, -80.0, 78.0, 35.0, -17.0, 25.0))
        worker.kinematics = Kinematics()
        start_z = worker.end_effector_position_m()[2]  # Already 2.6 mm low.
        for x in (0.004, 0.008, 0.004):  # Three probes, as in the visual search.
            target = [x, 0.0, 0.078]
            with patch("backend.so101_worker.wait_for_position",
                       side_effect=lambda read, _target, **_kw: read()):
                result = worker.move_to_position_m(target)
            self.assertLessEqual(abs(result["position_m"][2] - 0.078), 0.0006)
        self.assertGreater(worker.end_effector_position_m()[2], start_z)

    def test_reference_roll_alignment_holds_commanded_body_goals(self):
        class Robot:
            goal = (0.0, -78.0, 76.0, 35.0, -17.0, 25.0)
            measured = (0.0, -78.6, 73.4, 35.0, -17.0, 25.0)  # Sagged.
            sent = []

            def current_joints(self):
                return (*self.measured[:4], *self.goal[4:])

            def commanded_joints(self):
                return self.goal

            def send_action(self, joints):
                self.sent.append(tuple(joints))
                self.goal = tuple(joints)

        robot = Robot()
        align_reference_roll_opening(robot, (0.0, 0.0, 0.0, 0.0, -10.0, 30.0), wait=lambda _s: None)
        self.assertTrue(robot.sent)
        self.assertTrue(all(command[:4] == (0.0, -78.0, 76.0, 35.0) for command in robot.sent))


if __name__ == "__main__":
    unittest.main()
