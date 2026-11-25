import math
import unittest
from pathlib import Path

from backend.pose_search import (
    DemoAction,
    SearchResult,
    Trial,
    load_demo_actions,
    replay_relative_plan,
    search_pose_turbo,
    search_pose_visual,
)


class PoseSearchTests(unittest.TestCase):
    def test_budget_radius_novelty_and_best_return(self):
        current = (0.0, 0.0, 0.0)
        moves = []

        def move(p):
            nonlocal current
            current = p
            moves.append(p)

        result = search_pose_turbo(
            (0.0, 0.0, 0.0), move,
            lambda: 0.3 + sum((a - b) ** 2 for a, b in zip(current, (0.02, -0.01, 0.0))),
            0.1, seed=4, settle_s=0,
        )
        self.assertFalse(result.matched)
        self.assertEqual(len(result.trials), 10)
        self.assertEqual(moves[-1], result.best.position_m)
        for trial in result.trials:
            self.assertLessEqual(math.dist(trial.position_m, (0, 0, 0)), 0.03 + 1e-10)
        for i, trial in enumerate(result.trials):
            for other in result.trials[:i]:
                self.assertGreaterEqual(math.dist(trial.position_m, other.position_m), 0.001 - 1e-10)

    def test_threshold_stops_and_replay_requires_match(self):
        current = (0.0, 0.0, 0.0)

        def move(p):
            nonlocal current
            current = p

        result = search_pose_turbo((0, 0, 0), move, lambda: 0.05, 0.1, settle_s=0)
        self.assertTrue(result.matched)
        self.assertEqual(len(result.trials), 1)
        actions = (DemoAction(8.0, (1, 2), (0, 0)), DemoAction(8.1, (2, 3), (1, 2)))
        plan = {"start_joints": [0] * 6, "actions": [[1] * 6, [2] * 6]}
        sent = []
        self.assertEqual(replay_relative_plan(result, actions, plan, sent.append, lambda: (0,) * 6, wait=lambda _: None), 2)
        self.assertEqual(sent, [(1,) * 6, (2,) * 6])
        unmatched = SearchResult(False, result.best, result.trials)
        with self.assertRaises(ValueError):
            replay_relative_plan(unmatched, actions, plan, sent.append, lambda: (0,) * 6, wait=lambda _: None)
        with self.assertRaises(ValueError):
            replay_relative_plan(result, actions, plan, sent.append, lambda: (30,) + (0,) * 5, wait=lambda _: None)

    def test_recorded_joint_step_is_split_before_replay(self):
        match = search_pose_turbo((0, 0, 0), lambda _: None, lambda: 0.01, 0.1, settle_s=0)
        actions = (DemoAction(1.8, (10, 0, 0, 0, 0, 0), (0,) * 6),)
        plan = {"start_joints": [0] * 6, "actions": [[10, 0, 0, 0, 0, 0]],
                "pre_action_waypoints": {"0": [[5, 0, 0, 0, 0, 0]]}}
        sent = []
        replay_relative_plan(match, actions, plan, sent.append, lambda: (0,) * 6, wait=lambda _: None)
        self.assertEqual([row[0] for row in sent], [5, 10])

    def test_noisy_single_low_score_is_not_a_match(self):
        measurements = iter((0.05, 0.4))
        result = search_pose_turbo((0, 0, 0), lambda _: None, lambda: next(measurements),
                                   0.1, max_trials=1, settle_s=0)
        self.assertFalse(result.matched)
        self.assertEqual(len(result.trials), 1)

    def test_gripper_closes_before_lift(self):
        match = search_pose_turbo((0, 0, 0), lambda _: None, lambda: 0.01, 0.1, settle_s=0)
        actions = tuple(DemoAction(i * 0.02, (0,) * 6, (0,) * 6) for i in range(5))
        plan = {"start_joints": [0, 0, 0, 0, 0, 40], "actions": [
            [0, 0, 0, 0, 0, 40], [1, 0, 0, 0, 0, 35],
            [2, 0, 0, 0, 0, 27], [3, 0, 0, 0, 0, 0],
            [4, 0, 0, 0, 0, 7]]}
        state = [0, 0, 0, 0, 0, 40]
        sent = []

        def send(target):
            sent.append(target)
            state[:] = target

        replay_relative_plan(match, actions, plan, send, lambda: tuple(state),
                             wait=lambda _: None, settle_grip=True)
        self.assertTrue(any(target[5] == 0 and target[0] == 1 for target in sent))
        self.assertTrue(all(target[5] == 0 for target in sent if 1 < target[0] <= 3))
        self.assertEqual(sent[-1][5], 7)

    def test_search_continues_past_loose_visual_similarity(self):
        observations = iter((
            {"centerDx": 0.03, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.75},
            {"centerDx": 0.01, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.92},
            {"centerDx": 0.01, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.92},
        ))
        result = search_pose_visual((0, 0, 0), lambda _: None, lambda: next(observations),
                                    0.12, min_iou=0.9, max_trials=2, settle_s=0)
        self.assertTrue(result.matched)
        self.assertEqual(len(result.trials), 2)

    def test_configured_xyz_radius_changes_probe_size(self):
        positions = []
        metrics = {"centerDx": 0.1, "centerDy": 0, "scaleRatio": 1,
                   "lpips": 0.2, "iou": 0.2}
        search_pose_visual((0, 0, 0), positions.append, lambda: metrics, 0.1,
                           radius_m=0.06, max_trials=2, settle_s=0)
        self.assertAlmostEqual(positions[1][0], 0.012)

    def test_perspective_search_tries_bounded_wrist_roll(self):
        roll = 0.0
        commands = []

        def move_roll(target):
            nonlocal roll
            commands.append(target)
            roll = target

        def measure():
            return {"centerDx": 0, "centerDy": 0, "scaleRatio": 1,
                    "lpips": 0.3 - 0.02 * roll, "iou": 0.95}

        result = search_pose_visual((0, 0, 0), lambda _: None, measure, 0.1,
                                    move_roll=move_roll, read_roll=lambda: roll,
                                    min_iou=0.9, settle_s=0)
        self.assertTrue(result.matched)
        self.assertEqual(result.best.roll_deg, 10)
        self.assertEqual(commands[:5], [2, -2, 5, -5, 10])
        self.assertTrue(all(abs(value) <= 15 for value in commands))

    def test_search_returns_to_xyz_when_roll_worsens_mask(self):
        roll = 0.0
        positions = []

        def move_roll(target):
            nonlocal roll
            roll = target

        def measure():
            return {"centerDx": 0.04 if roll else 0, "centerDy": 0,
                    "scaleRatio": 1, "lpips": 0.2, "iou": 0.7 if roll else 0.95}

        result = search_pose_visual((0, 0, 0), positions.append, measure, 0.1,
                                    move_roll=move_roll, read_roll=lambda: roll,
                                    min_iou=0.9, max_trials=4, settle_s=0)
        self.assertFalse(result.matched)
        self.assertEqual([t.roll_deg for t in result.trials], [None, 2, None, -2])
        self.assertNotEqual(result.trials[2].position_m, result.trials[0].position_m)

    def test_largest_mismatch_selects_roll_before_xyz_alignment(self):
        roll = 0.0
        positions = []

        def move_roll(target):
            nonlocal roll
            roll = target

        def measure():
            return {"centerDx": 0.03, "centerDy": 0,
                    "scaleRatio": 1, "lpips": 0.05 if roll else 0.3,
                    "iou": 0.85}

        result = search_pose_visual((0, 0, 0), positions.append, measure, 0.1,
                                    move_roll=move_roll, read_roll=lambda: roll,
                                    min_iou=0.9, max_trials=2, settle_s=0)
        self.assertTrue(result.matched)
        self.assertEqual([trial.roll_deg for trial in result.trials], [None, 2])
        self.assertEqual(positions, [(0.0, 0.0, 0.0)])
        self.assertAlmostEqual(result.trials[0].distance, 0.18)
        self.assertAlmostEqual(result.trials[1].distance, 0.05)

    def test_roll_match_uses_lpips_even_if_mask_and_size_shift(self):
        roll = 0.0
        measurements = 0

        def move_roll(target):
            nonlocal roll
            roll = target

        def measure():
            nonlocal measurements
            measurements += 1
            return {"centerDx": 0.05 if roll else 0, "centerDy": 0,
                    "scaleRatio": 1.3 if roll else 1,
                    "lpips": 0.05 if roll else 0.3,
                    "iou": 0.5 if roll else 0.95}

        result = search_pose_visual((0, 0, 0), lambda _: None, measure, 0.1,
                                    move_roll=move_roll, read_roll=lambda: roll,
                                    min_iou=0.9, max_trials=2, settle_s=0)
        self.assertTrue(result.matched)
        self.assertEqual([trial.roll_deg for trial in result.trials], [None, 2])
        self.assertEqual(result.best.distance, 0.05)
        self.assertEqual(measurements, 3)  # LPIPS is confirmed with a fresh frame.

    def test_visual_search_requires_iou_and_confirms_all_metrics(self):
        observations = iter((
            {"centerDx": 0, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.2},
            {"centerDx": 0, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.8},
            {"centerDx": 0, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.8},
        ))
        moves = []
        result = search_pose_visual((0, 0, 0), moves.append, lambda: next(observations),
                                    0.1, max_trials=2, settle_s=0)
        self.assertTrue(result.matched)
        self.assertEqual(len(result.trials), 2)
        self.assertEqual(result.trials[0].phase, "position")
        self.assertGreaterEqual(math.dist(moves[0], moves[1]), 0.001)

    def test_visual_search_separates_perspective_and_depth(self):
        for metrics, expected in (
            ({"centerDx": 0, "centerDy": 0, "scaleRatio": 1, "lpips": 0.3, "iou": 0.95}, "perspective"),
            ({"centerDx": 0, "centerDy": 0, "scaleRatio": 1.3, "lpips": 0.05, "iou": 0.95}, "depth"),
            ({"centerDx": 0.1, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.4}, "position"),
        ):
            result = search_pose_visual((0, 0, 0), lambda _: None, lambda: metrics,
                                        0.1, min_iou=0.9, max_trials=1, settle_s=0)
            self.assertFalse(result.matched)
            self.assertEqual(result.trials[0].phase, expected)

    def test_orbit_starts_only_after_iou_and_size_and_holds_depth(self):
        current = (0.0, 0.0, 0.0)
        roll = 0.0

        def move(position):
            nonlocal current
            current = position

        def turn(target):
            nonlocal roll
            roll = target

        def measure():
            z = current[2]
            aligned = z >= 0.005
            return {"centerDx": 0 if aligned else 0.08, "centerDy": 0,
                    "scaleRatio": math.exp(0.15 - 12.5 * z),
                    "lpips": 0.3, "iou": 0.95 if aligned else 0.4}

        result = search_pose_visual((0, 0, 0), move, measure, 0.1,
                                    move_roll=turn, read_roll=lambda: roll,
                                    min_iou=0.9, max_trials=8, seed=1, settle_s=0)
        self.assertFalse(result.matched)
        self.assertTrue(all(trial.phase in {"position", "depth"} for trial in result.trials[:3]))
        anchor = result.trials[3]
        self.assertIsNone(anchor.roll_deg)
        self.assertEqual(anchor.phase, "perspective")
        self.assertIsNotNone(result.trials[4].roll_deg)
        orbit = result.trials[5]
        self.assertIsNone(orbit.roll_deg)
        self.assertAlmostEqual(orbit.distance,
                               orbit.metrics["lpips"] + abs(math.log(orbit.metrics["scaleRatio"]))
                               + 1 - orbit.metrics["iou"]
                               + math.hypot(orbit.metrics["centerDx"], orbit.metrics["centerDy"]))
        self.assertAlmostEqual(orbit.position_m[2], anchor.position_m[2], places=8)
        self.assertGreater(math.dist(orbit.position_m, anchor.position_m), 0.001)
        self.assertTrue(all(abs(trial.position_m[2] - anchor.position_m[2]) < 1e-8
                            for trial in result.trials[4:]))

    def test_visual_search_learns_axis_effects_within_budget(self):
        current = (0.0, 0.0, 0.0)

        def move(position):
            nonlocal current
            current = position

        def measure():
            x, y, z = current
            dx = 0.08 - 5 * x
            return {"centerDx": dx, "centerDy": 0,
                    "lpips": max(0, 0.2 - 8 * y),
                    "scaleRatio": math.exp(math.log(1.2) - 8 * z),
                    "iou": max(0, 1 - 5 * abs(dx))}

        result = search_pose_visual((0, 0, 0), move, measure, 0.1,
                                    seed=2, settle_s=0)
        self.assertTrue(result.matched)
        self.assertLessEqual(len(result.trials), 10)
        self.assertLessEqual(math.dist(result.best.position_m, (0, 0, 0)), 0.03)
        self.assertLessEqual(result.best.metrics["lpips"], 0.1)
        self.assertGreaterEqual(result.best.metrics["iou"], 0.5)
        self.assertLessEqual(abs(math.log(result.best.metrics["scaleRatio"])), 0.1)

    def test_visual_search_records_measured_pose(self):
        actual = (0.001, 0.0, 0.0)
        metrics = {"centerDx": 0, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.8}
        result = search_pose_visual((0, 0, 0), lambda _: None, lambda: metrics,
                                    0.1, read_position=lambda: actual, max_trials=1, settle_s=0)
        self.assertEqual(result.best.position_m, actual)

    def test_visual_search_skips_unreachable_candidate(self):
        moves = 0
        measurements = 0

        def move(_):
            nonlocal moves
            moves += 1
            if moves == 5:
                raise RuntimeError("XYZ-Ziel ist mit der SO-101-Kinematik nicht erreichbar")

        def measure():
            nonlocal measurements
            measurements += 1
            return {"centerDx": 0.08 if measurements <= 4 else 0,
                    "centerDy": 0, "scaleRatio": 1,
                    "lpips": 0.05, "iou": 0.4 if measurements <= 4 else 0.8}

        result = search_pose_visual((0, 0, 0), move, measure, 0.1,
                                    min_iou=0.7, max_trials=5, seed=2, settle_s=0)
        self.assertTrue(result.matched)
        self.assertEqual(len(result.trials), 5)
        self.assertEqual(moves, 6)

    def test_recorded_actions_are_time_selected(self):
        dataset = Path(__file__).resolve().parents[1] / "tele-test/test1_20261112_020002"
        if not dataset.exists():
            self.skipTest("Datensatz fehlt")
        actions = load_demo_actions(dataset, 8.6, 8.7)
        self.assertGreaterEqual(len(actions), 2)
        self.assertEqual(len(actions[0].joints), 6)
        self.assertEqual(len(actions[0].observed_joints), 6)
        self.assertTrue(all(8.6 <= action.timestamp_s <= 8.7 for action in actions))

    def test_stop_prevents_new_motion(self):
        moves = []
        with self.assertRaisesRegex(RuntimeError, "gestoppt"):
            search_pose_turbo((0, 0, 0), moves.append, lambda: 0.5, 0.1,
                              should_stop=lambda: True)
        self.assertEqual(moves, [])


if __name__ == "__main__":
    unittest.main()
