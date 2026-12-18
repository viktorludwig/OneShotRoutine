"""Needed arms: detection, automatic connection, alternating replay and packages."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import polars as pl
from fastapi.testclient import TestClient

from backend import app as api
from backend import state
from backend.api import execute as execute_api
from backend.demos import action_package, datasets, export_action
from backend.demos.replay import DemoAction, arm_segments, moving_arms
from backend.tests.test_two_arm_datasets import NAMES


def rows(values):
    return tuple(DemoAction(i / 30, (float(v),) * 6, (float(v),) * 6) for i, v in enumerate(values))


STILL = [5.0] * 60
EARLY = [*range(30), *[29.0] * 30]
LATE = [*[5.0] * 35, *range(5, 30)]


class FakeArm:
    """Records what it is told; connecting another one creates a new object."""
    made: list = []

    def __init__(self):
        self.connected, self.mode, self.closed, self.joints = False, "hardware", False, (0.0,) * 6
        FakeArm.made.append(self)

    def connect(self, port, robot_id, _urdf=None, gazebo_url=None):
        self.connected, self.port, self.robot_id = True, port, robot_id
        return {}

    def close(self, keep_torque=False):
        self.connected, self.closed = False, True

    def current_joints(self):
        return self.joints


class ArmTestCase(unittest.TestCase):
    def setUp(self):
        FakeArm.made = []
        for name, value in (("robot", FakeArm()), ("robots", {}), ("robot_arm", None), ("reference", None)):
            patcher = patch.object(state, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch("backend.api.robot.remember_follower_port")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(api.app)


class MotionTests(unittest.TestCase):
    def test_only_arms_that_move_count_first_mover_first(self):
        self.assertEqual(moving_arms({"left": rows(STILL), "right": rows(EARLY)}), ["right"])
        self.assertEqual(moving_arms({"left": rows(LATE), "right": rows(EARLY)}), ["right", "left"])
        self.assertEqual(moving_arms({"left": rows(STILL), "right": rows([5.0, 5.5] * 30)}), [])

    def test_segments_cover_the_action_in_turns(self):
        segments = arm_segments({"left": rows(LATE), "right": rows(EARLY)})
        self.assertEqual(segments, [("right", 0, 36), ("left", 36, 60)])

    def test_simultaneous_motion_is_refused(self):
        with self.assertRaisesRegex(ValueError, "same time"):
            arm_segments({"left": rows(EARLY), "right": rows(EARLY)})


class ConnectionTests(ArmTestCase):
    def test_needed_arms_connect_with_their_calibration_and_others_stay(self):
        self.client.post("/api/robot/connect-arms", json={"arms": ["right"]})
        body = self.client.post("/api/robot/connect-arms", json={"arms": ["left"]}).json()
        self.assertEqual(body, {"connectedArms": ["left", "right"], "newlyConnected": ["left"]})
        self.assertEqual({arm: robot.robot_id for arm, robot in state.robots.items()},
                         {"left": "follower_left", "right": "follower"})
        self.assertFalse(any(arm.closed for arm in FakeArm.made))  # no arm dropped
        self.assertIs(state.robot, state.robots["left"])
        again = self.client.post("/api/robot/connect-arms", json={"arms": ["right"]}).json()
        self.assertEqual(again["newlyConnected"], [])
        self.assertIs(state.robot, state.robots["right"])
        self.client.post("/api/robot/disconnect")
        self.assertTrue(all(arm.closed for arm in FakeArm.made))
        self.assertEqual(state.robots, {})

    def test_port_decides_the_calibration(self):
        for port, expected in (("/dev/arm_left", "follower_left"), ("/dev/arm_right", "follower"), ("/dev/other", "follower")):
            self.client.post("/api/robot/connect", json={"port": port})
            self.assertEqual(state.robot.robot_id, expected)
            self.client.post("/api/robot/disconnect")

    def test_reference_of_an_unconnected_arm_is_refused(self):
        self.client.post("/api/robot/connect-arms", json={"arms": ["right"]})
        state.reference = {"object": {}, "_mask_array": np.ones((2, 2)), "prompt": "x", "demoStartS": 1.0,
                           "datasetKey": "package:lid", "arm": "left", "_package_dir": "/x"}
        with patch.object(execute_api, "reference_duration", return_value=9.0):
            for path, body in (("reference-pose", None), ("search", {"threshold": 0.1}), ("execute", {"end_s": 3.0})):
                response = self.client.post(f"/api/robot/{path}", json=body)
                self.assertEqual(response.status_code, 409, response.text)
                self.assertIn("recorded with the left arm, but only the right arm", response.json()["detail"])


class ExecuteTests(ArmTestCase):
    def execute(self, arms, demo):
        self.client.post("/api/robot/connect-arms", json={"arms": arms})
        state.reference = {"demoStartS": 0.0, "datasetKey": "package:x", "arm": "right", "_package_dir": "/x", "prompt": "x"}
        played = []
        for arm, robot in state.robots.items():
            robot.joints = demo[arm][0].observed_joints
        self.prepare()
        with patch.object(execute_api, "reference_duration", return_value=9.0), \
                patch.object(execute_api, "reference_actions_by_arm", return_value=demo), \
                patch.object(execute_api, "reference_actions", return_value=demo["right"]), \
                patch("backend.workflow.execute_demo_segment",
                      side_effect=lambda robot, *_a, actions, **_k: played.append((robot.port, len(actions))) or len(actions)):
            return self.client.post("/api/robot/execute", json={"end_s": 2.0}), played

    def prepare(self):
        pass

    def test_arms_take_turns(self):
        response, played = self.execute(["right", "left"], {"left": rows(LATE), "right": rows(EARLY)})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(played, [("/dev/arm_right", 36), ("/dev/arm_left", 24)])

    def test_resting_arm_is_not_needed(self):
        response, played = self.execute(["right"], {"left": rows(STILL), "right": rows(EARLY)})
        self.assertEqual((response.status_code, played), (200, [("/dev/arm_right", 60)]))

    def test_missing_second_arm_stops_before_any_motion(self):
        response, played = self.execute(["right"], {"left": rows(LATE), "right": rows(EARLY)})
        self.assertEqual((response.status_code, played), (409, []))
        self.assertIn("also moves the left arm", response.json()["detail"])

    def test_second_arm_must_be_at_its_recorded_pose(self):
        self.prepare = lambda: setattr(state.robots["left"], "joints", (40.0,) * 6)
        response, played = self.execute(["right", "left"], {"left": rows(LATE), "right": rows(EARLY)})
        self.assertEqual((response.status_code, played), (409, []))
        self.assertIn("Load reference pose", response.json()["detail"])


class PackageTests(unittest.TestCase):
    def export(self, left, right, root):
        path = Path(root) / "rec_20261215_000000"
        (path / "meta").mkdir(parents=True)
        (path / "data/chunk-000").mkdir(parents=True)
        features = {"action": {"names": NAMES}, "observation.state": {"names": NAMES}}
        (path / "meta/info.json").write_text(json.dumps({"total_episodes": 1, "fps": 30, "features": features}))
        table = [{"episode_index": 0, "frame_index": i, "timestamp": i / 30, "action": [float(a)] * 6 + [float(b)] * 6,
                  "observation.state": [float(a)] * 6 + [float(b)] * 6} for i, (a, b) in enumerate(zip(left, right))]
        pl.DataFrame(table).write_parquet(path / "data/chunk-000/file-000.parquet")
        mask = np.zeros((80, 100), np.uint8)
        cv2.rectangle(mask, (20, 20), (60, 60), 255, -1)
        out = Path(root) / "pkg"
        with patch.object(export_action, "reference_frame", return_value=np.full((80, 100, 3), 90, np.uint8)), \
                patch.object(state.segmenter, "mask", return_value=(mask, 0.9)):
            return out, export_action.export(path, out, episode=0, reference_s=0.0, end_s=None, prompt="lid",
                                             arm="right", force=True)

    def test_package_lists_the_arms_and_cameras_it_needs(self):
        with tempfile.TemporaryDirectory() as root:
            out, manifest = self.export(STILL, EARLY, root)
            self.assertEqual(manifest["requires"], {"arms": ["right"], "cameras": ["right"]})
            self.assertEqual(manifest["format"], "oneshot-action/1")
            self.assertFalse((out / "actions_left.parquet").exists())

    def test_two_arm_package_carries_both_arms(self):
        with tempfile.TemporaryDirectory() as root:
            out, manifest = self.export(LATE, EARLY, root)
            self.assertEqual(manifest["requires"], {"arms": ["right", "left"], "cameras": ["right"]})
            self.assertEqual(manifest["format"], "oneshot-action/2")
            ref = action_package.load_reference(out)
            demo = datasets.reference_actions_by_arm(ref, 0.0, 9.0)
            self.assertEqual(arm_segments(demo), [("right", 0, 36), ("left", 36, 60)])
            self.assertEqual(datasets.reference_actions(ref, 0.0, 9.0), demo["right"])

    def test_older_package_needs_its_source_arm(self):
        self.assertEqual(action_package.package_requires({"source": {"arm": "right"}}), {"arms": ["right"], "cameras": ["right"]})
        self.assertEqual(action_package.package_requires({"source": {}}), {"arms": [], "cameras": []})


if __name__ == "__main__":
    unittest.main()
