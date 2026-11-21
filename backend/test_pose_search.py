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

    def test_noisy_single_low_score_is_not_a_match(self):
        measurements = iter((0.05, 0.4))
        result = search_pose_turbo((0, 0, 0), lambda _: None, lambda: next(measurements),
                                   0.1, max_trials=1, settle_s=0)
        self.assertFalse(result.matched)
        self.assertEqual(len(result.trials), 1)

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
