import unittest
from pathlib import Path

from backend.demos.replay import DemoAction, load_demo_actions, replay_relative_plan
from backend.search.result import SearchResult, Trial


def matched_at_origin() -> SearchResult:
    trial = Trial((0.0, 0.0, 0.0), 0.01)
    return SearchResult(True, trial, (trial,))


class ReplayTests(unittest.TestCase):
    def test_replay_requires_match(self):
        result = matched_at_origin()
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
        match = matched_at_origin()
        actions = (DemoAction(1.8, (10, 0, 0, 0, 0, 0), (0,) * 6),)
        plan = {"start_joints": [0] * 6, "actions": [[10, 0, 0, 0, 0, 0]],
                "pre_action_waypoints": {"0": [[5, 0, 0, 0, 0, 0]]}}
        sent = []
        replay_relative_plan(match, actions, plan, sent.append, lambda: (0,) * 6, wait=lambda _: None)
        self.assertEqual([row[0] for row in sent], [5, 10])

    def test_gripper_closes_before_lift(self):
        match = matched_at_origin()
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

    def test_recorded_actions_are_time_selected(self):
        dataset = Path(__file__).resolve().parents[2] / "tele-test/test1_20261112_020002"
        if not dataset.exists():
            self.skipTest("Dataset missing")
        actions = load_demo_actions(dataset, 8.6, 8.7)
        self.assertGreaterEqual(len(actions), 2)
        self.assertEqual(len(actions[0].joints), 6)
        self.assertEqual(len(actions[0].observed_joints), 6)
        self.assertTrue(all(8.6 <= action.timestamp_s <= 8.7 for action in actions))

if __name__ == "__main__":
    unittest.main()
