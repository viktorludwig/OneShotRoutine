import unittest
from unittest.mock import patch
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


class ReplayWithoutMatchTests(unittest.TestCase):
    def test_relative_plan_runs_from_current_pose_without_search_result(self):
        from backend.pose_search import DemoAction, replay_relative_plan

        sent = []
        actions = (DemoAction(0.0, (0.0,) * 6, (0.0,) * 6), DemoAction(0.03, (1.0,) * 6, (0.0,) * 6))
        plan = {"start_joints": [0.0] * 6, "actions": [[0.0] * 6, [1.0] * 6]}
        count = replay_relative_plan(None, actions, plan, sent.append, lambda: (0.0,) * 6,
                                     wait=lambda _s: None)
        self.assertEqual(count, 2)
        self.assertEqual(sent[-1], (1.0,) * 6)


class DemoCollisionAllowanceTests(unittest.TestCase):
    class CollisionKinematics(FakeKinematics):
        """Coarse collision bodies: a folded elbow (>90) overlaps upper arm and wrist."""

        def __init__(self):
            self.robot = self
            self.joints = np.zeros(6)

        def forward_kinematics(self, joints):
            self.joints = np.asarray(joints, dtype=float)
            return super().forward_kinematics(joints)

        def self_collisions(self, _include_contacts):
            contacts = [SimpleNamespace(parentA=1, parentB=2)]  # Adjacent: always ignored.
            if self.joints[2] > 90:
                contacts.append(SimpleNamespace(parentA=2, parentB=4))
            if self.joints[0] > 50:
                contacts.append(SimpleNamespace(parentA=1, parentB=3))
            return contacts

    def test_overlap_present_in_the_demo_itself_is_allowed(self):
        hardware = SO101Hardware()
        hardware.kinematics = self.CollisionKinematics()
        hardware.robot = FakeRobot((0, 0, 80, 0, 0, 50))
        rows = [[0, 0, 84, 0, 0, 50], [0, 0, 88, 0, 0, 50], [0, 0, 92, 0, 0, 50], [0, 0, 95, 0, 0, 50]]
        plan = hardware.plan_relative_actions(rows, [0, 0, 80, 0, 0, 50])
        self.assertEqual(plan["actions"][-1][2], 95)

    def test_overlap_the_demo_shows_one_action_later_is_allowed(self):
        # 30.11., action 817: the found pose folds the elbow a little further
        # than the demo, so the overlap appears one action earlier.
        hardware = SO101Hardware()
        hardware.kinematics = self.CollisionKinematics()
        hardware.robot = FakeRobot((0, 0, 83, 0, 0, 50))  # 3° more fold than the demo start.
        rows = [[0, 0, 84, 0, 0, 50], [0, 0, 88, 0, 0, 50], [0, 0, 90, 0, 0, 50], [0, 0, 92, 0, 0, 50]]
        plan = hardware.plan_relative_actions(rows, [0, 0, 80, 0, 0, 50])
        self.assertEqual(plan["actions"][2][2], 93)  # Overlap here; the demo has it only at the next row.

    def test_disabled_check_plans_through_and_reports_the_overlap(self):
        hardware = SO101Hardware()
        hardware.kinematics = self.CollisionKinematics()
        hardware.robot = FakeRobot((20, 0, 0, 0, 0, 50))
        rows = [[8, 0, 0, 0, 0, 50], [16, 0, 0, 0, 0, 50], [24, 0, 0, 0, 0, 50], [32, 0, 0, 0, 0, 50]]
        with patch("backend.so101_worker.record_motion") as record:
            plan = hardware.plan_relative_actions(rows, [0, 0, 0, 0, 0, 50], check_collisions=False)
        self.assertEqual(len(plan["actions"]), 4)
        self.assertEqual(plan["ignored_collisions"], [{"pair": "Schulter–Unterarm", "firstAction": 4}])  # Pan 32 + 20 > 50 only at the last row.
        self.assertIn("collision_check_disabled", [call.args[0] for call in record.call_args_list])

    def test_collision_checks_are_cached_and_refined_near_overlaps(self):
        class Counting(self.CollisionKinematics):
            calls = 0

            def self_collisions(self, include_contacts):
                Counting.calls += 1
                return super().self_collisions(include_contacts)

        hardware = SO101Hardware()
        hardware.kinematics = Counting()
        hardware.robot = FakeRobot((0, 0, 80, 0, 0, 50))
        # A demo that rests for 40 actions, then folds the elbow past 90°.
        rows = [[0, 0, 80, 0, 0, 50]] * 40 + [[0, 0, 80 + 0.4 * i, 0, 0, 50] for i in range(1, 31)]
        plan = hardware.plan_relative_actions(rows, [0, 0, 80, 0, 0, 50])
        self.assertEqual(len(plan["actions"]), 70)
        self.assertLess(Counting.calls, 50)  # Uncached: > 140 mesh checks.

    def test_overlap_the_demo_never_had_is_still_rejected(self):
        hardware = SO101Hardware()
        hardware.kinematics = self.CollisionKinematics()
        hardware.robot = FakeRobot((20, 0, 0, 0, 0, 50))  # Found pose 20 mm beside the demo start.
        rows = [[8, 0, 0, 0, 0, 50], [16, 0, 0, 0, 0, 50], [24, 0, 0, 0, 0, 50], [32, 0, 0, 0, 0, 50]]
        with self.assertRaisesRegex(RuntimeError, "Selbstkollision zwischen Schulter–Unterarm"):
            hardware.plan_relative_actions(rows, [0, 0, 0, 0, 0, 50])
