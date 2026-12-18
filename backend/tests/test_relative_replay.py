import unittest
from types import SimpleNamespace

import numpy as np

from backend.robots.so101.constants import ALL_NAMES, JOINT_NAMES
from backend.robots.so101.geometry import drop_adjacent_collision_pairs
from backend.robots.so101.hardware import SO101Hardware
from backend.tests.helpers import patch_everywhere


def demo(start, rows):
    """A demo whose leader starts where the follower stood, then moves through ``rows``.

    The planner works relative to the first command, so the start row comes first
    (the plan then has one more action, at index 0).
    """
    return [list(start)] + [list(row) for row in rows]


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


class CollisionPairTests(unittest.TestCase):
    def test_kinematics_without_collision_model_is_left_alone(self):
        self.assertEqual(drop_adjacent_collision_pairs(FakeKinematics()), 0)

    def test_dropping_neighbours_keeps_every_relevant_collision(self):
        try:
            import pinocchio  # noqa: F401
            from huggingface_hub import snapshot_download
            from lerobot.model.kinematics import RobotKinematics
            root = snapshot_download("lerobot/robot-urdfs", repo_type="dataset", allow_patterns="so101/*",
                                     local_files_only=True)
            kinematics = RobotKinematics(f"{root}/so101/so101_new_calib.urdf", "gripper_frame_link",
                                         list(JOINT_NAMES))
        except Exception as exc:
            self.skipTest(f"SO-101 model not available: {exc}")

        def pairs(joints):
            kinematics.forward_kinematics(np.asarray(joints, dtype=float))
            return {(min(c.parentA, c.parentB), max(c.parentA, c.parentB))
                    for c in kinematics.robot.self_collisions(False) if abs(c.parentA - c.parentB) > 1}

        rng = np.random.default_rng(0)
        poses = [rng.uniform([-90, -95, -90, -95, -150, 0], [90, 95, 90, 95, 160, 100]) for _ in range(40)]
        before = [pairs(joints) for joints in poses]
        self.assertTrue(any(before))  # Otherwise the comparison would prove nothing.
        self.assertGreater(drop_adjacent_collision_pairs(kinematics), 0)
        self.assertEqual([pairs(joints) for joints in poses], before)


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
        plan = hardware.plan_relative_actions(demo([0, 0, 0, 0, 0, 50], [[10, 0, 0, 0, 0, 50]]), [0, 0, 0, 0, 0, 50])
        self.assertEqual(plan["actions"][1][0], 7)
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
                if target != 0:  # The start row keeps the seed's branch.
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
            demo([0, 0, 0, 0, 0, 50], [[1, 0, 0, 10, 0, 50], [2, 0, 0, 11, 0, 50]]),
            [0, 0, 0, 0, 0, 50],
        )
        self.assertEqual([row[3] for row in plan["actions"][1:]], [10, 11])
        self.assertEqual(plan["pre_action_waypoints"]["1"][0][3], 5)
        self.assertEqual(hardware.robot.sent, [])

    def test_demo_translates_from_found_pose_and_keeps_gripper_relative(self):
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 50))
        plan = hardware.plan_relative_actions(
            demo([0, 0, 0, 0, 0, 20], [[1, 0, 0, 0, 0, 19], [2, 0, 0, 0, 0, 18]]),
            [0, 0, 0, 0, 0, 20],
        )
        self.assertEqual([[round(v, 6) for v in row] for row in plan["actions"][1:]],
                         [[11, 0, 0, 0, 0, 49], [12, 0, 0, 0, 0, 48]])
        self.assertEqual(hardware.robot.sent, [])

    def test_path_follows_the_follower_and_commands_add_the_leaders_lead(self):
        """The follower lagged 3 units behind the leader in the demo. The path repeats
        the follower's moves from where it stands now; each command adds the leader's
        lead at that row and is sent as it is."""
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 50))
        hardware._reset_command_state()
        hardware.joint_offset = [0.0, 2.0, 0.0, 0.0, 0.0, 0.0]  # Learned while searching: held goal 2.
        leader = [[0, 1, 0, 0, 0, 50], [5, 1, 0, 0, 0, 50], [8, 1, 0, 0, 0, 50]]
        follower = [[0, 0, 0, 0, 0, 50], [2, 0, 0, 0, 0, 50], [8, 0, 0, 0, 0, 50]]
        plan = hardware.plan_relative_actions(leader, follower)
        self.assertTrue(plan["physical"])
        rounded = lambda rows: [[round(v, 6) for v in row] for row in rows]
        self.assertEqual(rounded(plan["path"]), [[10, 0, 0, 0, 0, 50], [12, 0, 0, 0, 0, 50], [18, 0, 0, 0, 0, 50]])
        # Path + lead: 3 ahead while moving, 1 of sag on the shoulder throughout.
        self.assertEqual(rounded(plan["actions"]), [[10, 1, 0, 0, 0, 50], [15, 1, 0, 0, 0, 50], [18, 1, 0, 0, 0, 50]])
        hardware.send_action(plan["actions"][1], compensate=False)
        self.assertEqual(hardware.robot.sent[-1]["shoulder_lift.pos"], 1)  # No correction added.

    def test_leader_source_replays_leader_poses_with_the_correction(self):
        """SO101_REPLAY_SOURCE=leader: the leader's moves from the follower's start,
        sent with the learned correction (the replay before the path/lead split)."""
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 50))
        leader = [[0, 1, 0, 0, 0, 50], [5, 1, 0, 0, 0, 50]]
        follower = [[0, 0, 0, 0, 0, 50], [2, 0, 0, 0, 0, 50]]
        with patch_everywhere("REPLAY_SOURCE", "leader"):
            plan = hardware.plan_relative_actions(leader, follower)
        self.assertFalse(plan["physical"])
        self.assertEqual([[round(v, 6) for v in row] for row in plan["actions"]],
                         [[10, 1, 0, 0, 0, 50], [15, 1, 0, 0, 0, 50]])

    def test_press_against_an_object_is_kept(self):
        """The follower stopped at the switch while the leader went 5 further: the
        replay ends at the switch on the path and still commands 5 beyond it."""
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 50))
        plan = hardware.plan_relative_actions([[0, 0, 0, 0, 0, 50], [9, 0, 0, 0, 0, 50]],
                                              [[0, 0, 0, 0, 0, 50], [4, 0, 0, 0, 0, 50]])
        self.assertAlmostEqual(plan["path"][-1][0], 14)
        self.assertAlmostEqual(plan["actions"][-1][0], 19)

    def test_lead_past_a_stop_is_not_carried_away_from_it(self):
        """The leader pushed the shoulder past the follower's stop at the start: the
        part beyond the stop only pressed there and must not move the arm here."""
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 50))
        hardware.command_limits = [(-60.0, 60.0)] * 4 + [(-157.2, 162.8)]
        plan = hardware.plan_relative_actions([[-65, 0, 0, 0, 0, 50], [-50, 0, 0, 0, 0, 50]],
                                              [[-60, 0, 0, 0, 0, 50], [-50, 0, 0, 0, 0, 50]])
        self.assertAlmostEqual(plan["actions"][0][0], 10)
        self.assertAlmostEqual(plan["actions"][-1][0], 20)

    def test_large_lead_change_is_split_into_small_commands(self):
        """A lead that jumps by 12 between two rows is spread over the waypoints, so no
        single command moves a joint by more than the controller's step."""
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 50))
        plan = hardware.plan_relative_actions([[0, 0, 0, 0, 0, 50], [13, 0, 0, 0, 0, 50]],
                                              [[0, 0, 0, 0, 0, 50], [1, 0, 0, 0, 0, 50]])
        commands = [[10, 0, 0, 0, 0, 50], *plan["pre_action_waypoints"].get("1", []), plan["actions"][1]]
        self.assertAlmostEqual(commands[-1][0], 23)
        self.assertTrue(all(abs(b[0] - a[0]) <= 8 for a, b in zip(commands, commands[1:])))

    def test_gripper_closing_past_its_stop_is_fully_closed(self):
        """The follower starts more closed than the demo; the demo's close would end below 0."""
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 1))
        plan = hardware.plan_relative_actions(demo([0, 0, 0, 0, 0, 3], [[1, 0, 0, 0, 0, 0.5]]),
                                              [0, 0, 0, 0, 0, 3])
        self.assertEqual(plan["actions"][-1][5], 0.0)

    def test_start_beyond_a_stop_is_clipped_like_the_rows(self):
        """The leader started past the follower's stop: the path is measured from the
        stop, as every row is, not from the unreachable command."""
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 50))
        hardware.command_limits = [(-60.0, 60.0)] * 4 + [(-157.2, 162.8)]
        plan = hardware.plan_relative_actions(demo([-65, 0, 0, 0, 0, 50], [[-50, 0, 0, 0, 0, 50]]),
                                              [-60, 0, 0, 0, 0, 50])
        self.assertAlmostEqual(plan["actions"][-1][0], 20)  # 10 + (-50 - -60), not 10 + 15.

    def test_put_down_after_grasp_returns_to_the_demo_place(self):
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 50))
        # Open, close on the object (rows 2-11), release at the end.
        grip = [50, 50] + [0] * 10 + [50, 50]
        actions = demo([0, 0, 0, 0, 0, 50], [[1, 0, 0, 0, 0, g] for g in grip])
        with patch_everywhere("record_motion"):
            plan = hardware.plan_relative_actions(actions, [0, 0, 0, 0, 0, 50])
        x = [row[0] for row in plan["actions"][1:]]
        self.assertAlmostEqual(x[0], 11)  # Grasp: shifted to the found object.
        self.assertAlmostEqual(x[-1], 1)  # Put-down: where the demo put it.
        self.assertTrue(all(a >= b for a, b in zip(x, x[1:])))  # Smooth fade, no jump back.

    def test_relative_place_can_be_switched_back_on(self):
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 50))
        actions = demo([0, 0, 0, 0, 0, 50], [[1, 0, 0, 0, 0, g] for g in [50, 50] + [0] * 10 + [50, 50]])
        with patch_everywhere("ABSOLUTE_PLACE", False), patch_everywhere("record_motion"):
            plan = hardware.plan_relative_actions(actions, [0, 0, 0, 0, 0, 50])
        self.assertEqual({round(row[0], 6) for row in plan["actions"][1:]}, {11})

    def test_package_place_mode_overrides_the_default(self):
        hardware = SO101Hardware()
        hardware.kinematics = FakeKinematics()
        hardware.robot = FakeRobot((10, 0, 0, 0, 0, 50))
        actions = demo([0, 0, 0, 0, 0, 50], [[1, 0, 0, 0, 0, g] for g in [50, 50] + [0] * 10 + [50, 50]])
        with patch_everywhere("record_motion"):
            relative = hardware.plan_relative_actions(actions, [0, 0, 0, 0, 0, 50], absolute_place=False)
            with patch_everywhere("ABSOLUTE_PLACE", False):
                absolute = hardware.plan_relative_actions(actions, [0, 0, 0, 0, 0, 50], absolute_place=True)
        self.assertEqual({round(row[0], 6) for row in relative["actions"][1:]}, {11})
        self.assertAlmostEqual(absolute["actions"][-1][0], 1)

    def test_held_phase_ignores_gripper_closed_after_release(self):
        from backend.robots.so101.replay_planning import held_phase

        grip = np.array([47, 57, 1, 1, 1, 1, 1, 44, 7, 7, 7])
        self.assertEqual(held_phase(grip), (2, 7))
        self.assertIsNone(held_phase(np.array([20, 19, 18])))  # Nothing grasped.

    def test_empty_gripper_closed_at_the_start_is_no_grasp(self):
        """17.12.: the closed gripper of the approach counted as held object, so the
        arm left the found object before it had grasped it."""
        from backend.robots.so101.replay_planning import grasps, held_phase, place_weights

        approach = [1] * 20 + [50] * 20
        kept = np.array(approach + [10] * 10 + [8, 12] * 10)  # Never put down.
        self.assertEqual((grasps(kept), held_phase(kept)), ([(40, None)], None))
        self.assertFalse(place_weights(kept).any())
        put_down = np.array(approach + [10] * 20 + [50] * 5)
        self.assertEqual(held_phase(put_down), (40, 60))
        self.assertFalse(place_weights(put_down)[:41].any())

    def test_unreachable_lift_changes_over_once_the_grip_has_settled(self):
        from backend.robots.so101.replay_planning import earlier_blend

        grip = np.array([1] * 10 + [50] * 20 + [12, 10, 8, 6] + [5] * 166)  # Closes at 30, rests at 32.
        self.assertEqual(earlier_blend(grip, (150, 190), 120), (33, 119))
        self.assertEqual(earlier_blend(grip, (33, 119), 100), (33, 99))  # Still too late: shorter.
        self.assertIsNone(earlier_blend(grip, (33, 119), 30))
        self.assertIsNone(earlier_blend(grip, (150, 190), 25))  # The grasp itself is out of reach.
        self.assertIsNone(earlier_blend(grip, None, 120))  # Follows to the end on purpose.

    def test_marks_follow_the_demo_not_a_fixed_time(self):
        from backend.robots.so101.replay_planning import automatic_marks

        for closing in (4, 40):  # A slow grip settles later.
            grip = np.concatenate([np.full(20, 50.0), np.linspace(50, 5, closing), np.full(100, 5.0)])
            held, fixed = automatic_marks(grip)
            self.assertLessEqual(abs(held - (20 + closing)), 3)
            self.assertIsNone(fixed)
            held, fixed = automatic_marks(np.append(grip, np.full(10, 50.0)))
            self.assertTrue(held < fixed < len(grip))
        self.assertEqual(automatic_marks(np.full(50, 5.0)), (None, None))

    def test_chosen_change_over_replaces_the_detected_one(self):
        from backend.robots.so101.replay_planning import place_weights

        weights = place_weights(np.full(30, 5.0), (10, 20))
        self.assertFalse(weights[:11].any())
        self.assertTrue(0 < weights[15] < 1 and (weights[20:] == 1).all())

    def test_pose_at_a_joint_stop_is_approached_as_far_as_the_limits_allow(self):
        class ClampedKinematics(FakeKinematics):
            def inverse_kinematics(self, current, desired, **kwargs):
                solved = super().inverse_kinematics(current, desired)
                solved[0] = min(solved[0], upper)
                return solved

        hardware = SO101Hardware()
        hardware.kinematics = ClampedKinematics()
        upper = hardware.command_limits[0][1]
        start = [upper - 20, 0, 0, 0, 0, 50]
        for beyond, plans in ((5.0, True), (-1.0, False)):  # Leader past the stop, or not.
            with self.subTest(beyond=beyond):
                hardware.robot = FakeRobot((upper - 12, 0, 0, 0, 0, 50))  # Object 8 mm further out.
                rows = [[upper - 20, 0, 0, 0, 0, 50], [upper + beyond, 0, 0, 0, 0, 50]]
                with patch_everywhere("record_motion"):
                    if plans:
                        plan = hardware.plan_relative_actions(rows, start)
                        self.assertAlmostEqual(plan["actions"][-1][0], upper)
                        self.assertEqual(plan["approximated_at_stop"]["count"], 1)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "not reachable"):
                            hardware.plan_relative_actions(rows, start)
                self.assertEqual(hardware.robot.sent, [])

    def test_unreachable_relative_pose_is_rejected_before_motion(self):
        class StuckKinematics(FakeKinematics):
            def inverse_kinematics(self, current, desired, **kwargs):
                return np.zeros(6, dtype=float)

        hardware = SO101Hardware()
        hardware.kinematics = StuckKinematics()
        hardware.robot = FakeRobot((0, 0, 0, 0, 0, 50))
        with self.assertRaisesRegex(RuntimeError, "not reachable"):
            hardware.plan_relative_actions(demo([0, 0, 0, 0, 0, 50], [[10, 0, 0, 0, 0, 50]]), [0, 0, 0, 0, 0, 50])
        self.assertEqual(hardware.robot.sent, [])


if __name__ == "__main__":
    unittest.main()


class HandoverTests(unittest.TestCase):
    def test_keep_torque_hands_the_arm_over_holding_its_pose(self):
        for keep, disables in ((True, False), (False, True)):
            seen = []
            config = SimpleNamespace(disable_torque_on_disconnect=True)
            hardware = SO101Hardware()
            hardware.robot = SimpleNamespace(config=config,
                                             disconnect=lambda: seen.append(config.disable_torque_on_disconnect))
            hardware.disconnect(keep_torque=keep)
            self.assertEqual(seen, [disables])
            self.assertIsNone(hardware.robot)


class ReplayWithoutMatchTests(unittest.TestCase):
    def test_relative_plan_runs_from_current_pose_without_search_result(self):
        from backend.demos.replay import DemoAction, replay_relative_plan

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
        plan = hardware.plan_relative_actions(demo([0, 0, 80, 0, 0, 50], rows), [0, 0, 80, 0, 0, 50])
        self.assertEqual(plan["actions"][-1][2], 95)

    def test_overlap_the_demo_shows_one_action_later_is_allowed(self):
        # 30.11., action 817: the found pose folds the elbow a little further
        # than the demo, so the overlap appears one action earlier.
        hardware = SO101Hardware()
        hardware.kinematics = self.CollisionKinematics()
        hardware.robot = FakeRobot((0, 0, 83, 0, 0, 50))  # 3° more fold than the demo start.
        rows = [[0, 0, 84, 0, 0, 50], [0, 0, 88, 0, 0, 50], [0, 0, 90, 0, 0, 50], [0, 0, 92, 0, 0, 50]]
        plan = hardware.plan_relative_actions(demo([0, 0, 80, 0, 0, 50], rows), [0, 0, 80, 0, 0, 50])
        self.assertEqual(plan["actions"][3][2], 93)  # Overlap here; the demo has it only at the next row.

    def test_disabled_check_plans_through_and_reports_the_overlap(self):
        hardware = SO101Hardware()
        hardware.kinematics = self.CollisionKinematics()
        hardware.robot = FakeRobot((20, 0, 0, 0, 0, 50))
        rows = [[8, 0, 0, 0, 0, 50], [16, 0, 0, 0, 0, 50], [24, 0, 0, 0, 0, 50], [32, 0, 0, 0, 0, 50]]
        with patch_everywhere("record_motion") as record:
            plan = hardware.plan_relative_actions(demo([0, 0, 0, 0, 0, 50], rows), [0, 0, 0, 0, 0, 50],
                                                  check_collisions=False)
        self.assertEqual(len(plan["actions"]), 5)
        self.assertEqual(plan["ignored_collisions"], [{"pair": "shoulder–forearm", "firstAction": 5}])  # Pan 32 + 20 > 50 only at the last row.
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
        with self.assertRaisesRegex(RuntimeError, "self-collision between shoulder–forearm"):
            hardware.plan_relative_actions(demo([0, 0, 0, 0, 0, 50], rows), [0, 0, 0, 0, 0, 50])
