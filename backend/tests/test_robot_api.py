import json
import logging
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import polars as pl
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.errors import MotionLimitError
from backend import app as api
from backend import config, state
from backend.api import robot as robot_api
from backend.api import search as search_api
from backend.demos import datasets
from backend.robots import motion_diagnostics
from backend.robots.so101.gazebo_gateway import randomize_cube_pose, reset_cube_pose
from backend.robots.so101.hardware import SO101Hardware
from backend.robots.so101.settling import wait_for_joint_settle, wait_for_position
from backend.search.result import SearchResult, Trial
from backend.tests.helpers import patch_everywhere
from backend.workflow import align_reference_roll_opening, find_matching_pose, reference_joint_targets
from sim import prepare_pai_cube


class FakeRobot:
    connected = True
    mode = "hardware"

    def __init__(self):
        self.moves = []
        self.joints = (0.0,) * 6

    def end_effector_position_m(self):
        return (0.2, 0.0, 0.1)

    def current_joints(self):
        return self.joints

    def sync_command_state(self):
        return self.joints

    def move_to_position_m(self, position, **_options):
        self.moves.append(position)

    # Camera motion primitives of the staged pose search.
    def camera_axis(self):
        return (1.0, 0.0, 0.0)

    def move_to_view(self, position, _axis):
        self.moves.append(position)

    def move_to_joints(self, joints):
        self.joints = tuple(joints)
        return self.joints

    def move_to_roll_deg(self, roll_deg):
        self.joints = (*self.joints[:4], roll_deg, self.joints[5])

    def send_action(self, joints):
        self.joints = tuple(joints)

    def commanded_joints(self):
        return self.joints

    def settle_joints(self, joints, tolerance_deg=0.5, settle_timeout_s=4.0):
        # An ideal servo: already at the last goal, nothing to correct.
        return self.joints

    def hold_position(self):
        self.send_action(self.joints)
        return self.joints


class RobotApiTests(unittest.TestCase):
    def setUp(self):
        state.failed_reference_revision = None
        state.failed_motion_revision = None
        self.enterContext(patch_everywhere("record_motion"))

    def test_motion_diagnostics_records_command_and_measurement(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(motion_diagnostics, "LOG_PATH", Path(folder) / "motion.jsonl"):
            motion_diagnostics.record_motion("joint_command", targetJoints=[73.4], measuredJoints=[76.4])
            event = json.loads(motion_diagnostics.LOG_PATH.read_text().strip())
        self.assertEqual(event["event"], "joint_command")
        self.assertEqual(event["targetJoints"], [73.4])
        self.assertEqual(event["measuredJoints"], [76.4])

    def test_camera_mount_limits_view_direction_without_forcing_image_roll(self):
        worker = SO101Hardware()
        worker.tool_to_camera = np.eye(4)
        yaw = np.deg2rad(30)
        around_optical_axis = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                                        [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        tilt = np.deg2rad(6)
        away_from_view = np.array([[np.cos(tilt), 0, np.sin(tilt)],
                                   [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]])
        self.assertAlmostEqual(worker.camera_orientation_error(around_optical_axis, np.eye(3)), 0)
        self.assertGreater(worker.camera_orientation_error(away_from_view, np.eye(3)), 5)

    def test_orientation_lock_uses_settled_encoders_as_command_origin(self):
        class Kinematics:
            def forward_kinematics(self, _joints):
                return np.eye(4)

        worker = SO101Hardware()
        worker.kinematics = Kinematics()
        worker.last_command = [9.0] * 6
        with patch.object(worker, "current_joints", return_value=[1.0] * 6), \
             patch("time.sleep"):
            worker.lock_search_orientation()
        self.assertEqual(worker.last_command, [9.0] * 6)
        self.assertEqual(worker.command_baseline, [1.0] * 6)
        self.assertEqual(worker.search_roll, 1.0)

    def test_joint_settle_waits_for_three_quiet_encoder_reads(self):
        clock_s = [0.0]
        readings = iter((0.0, 1.0, 1.2, 1.25, 1.27))

        def read():
            return [next(readings), 0, 0, 0, 0, 0]

        def wait(seconds):
            clock_s[0] += seconds

        result = wait_for_joint_settle(read, clock=lambda: clock_s[0], wait=wait)
        self.assertAlmostEqual(result[0], 1.27)

    def test_joint_settle_rejects_quiet_encoders_away_from_goal(self):
        clock_s = [0.0]

        def wait(seconds):
            clock_s[0] += seconds

        with self.assertRaisesRegex(RuntimeError, "did not reach the joint target"):
            wait_for_joint_settle(lambda: [0.0] * 6, target=[1.0] * 6,
                                  timeout_s=0.4, clock=lambda: clock_s[0], wait=wait)

    def test_unexpected_api_error_is_returned_as_json(self):
        class BrokenRobot:
            connected = False
            mode = "hardware"
            def connect(self, *_args, **_kwargs):
                raise OSError("worker pipe closed")

        with patch.object(state, "robot", BrokenRobot()), patch.object(logging, "getLogger"):
            client = TestClient(api.app, raise_server_exceptions=False)
            response = client.post("/api/robot/connect", json={"port": "/dev/tty.test"})
        self.assertEqual(response.status_code, 500)
        self.assertIn("worker pipe closed", response.json()["detail"])

    def test_search_orientation_lock_is_cleared_after_failure(self):
        class LockingRobot:
            calls = []
            def end_effector_position_m(self):
                return (0.0, 0.0, 0.0)
            def current_joints(self):
                return (0.0,) * 6
            def camera_axis(self):
                return (1.0, 0.0, 0.0)
            def move_to_view(self, position, axis):
                pass
            def move_to_joints(self, joints):
                return joints
            def move_to_roll_deg(self, roll_deg):
                pass
            def lock_search_orientation(self):
                self.calls.append("lock")
            def clear_search_orientation(self):
                self.calls.append("clear")

        robot = LockingRobot()
        with patch("backend.workflow.staged_search", side_effect=RuntimeError("search failed")):
            with self.assertRaisesRegex(RuntimeError, "search failed"):
                find_matching_pose(robot, lambda: {}, 0.1)
        self.assertEqual(robot.calls, ["clear"])

    def test_pose_search_needs_camera_motion_primitives(self):
        class PlainRobot:
            def end_effector_position_m(self):
                return (0.0, 0.0, 0.0)

        with self.assertRaisesRegex(TypeError, "move_to_view"):
            find_matching_pose(PlainRobot(), lambda: {}, 0.1)

    def test_last_follower_port_is_saved_and_reused(self):
        class ConnectionRobot:
            connected = False
            mode = "hardware"

            def connect(self, port, _robot_id, _urdf_path, *, gazebo_url=None):
                self.port = port
                self.connected = True
                return {"ok": True}

            def close(self, keep_torque=False):
                self.connected = False

        with tempfile.TemporaryDirectory() as folder:
            port_file = Path(folder) / "connection.json"
            robot = ConnectionRobot()
            with patch.object(robot_api, "APP_SETTINGS_PATH", port_file), \
                 patch.object(state, "robot", robot), \
                 patch.dict("os.environ", {"SO101_FOLLOWER_PORT": ""}):
                client = TestClient(api.app)
                first = client.post("/api/robot/connect", json={"port": "/dev/tty.test-follower"})
                self.assertEqual(first.status_code, 200)
                self.assertEqual(robot_api.last_follower_port(), "/dev/tty.test-follower")
                self.assertEqual(client.get("/api/status").json()["defaultFollowerPort"], "/dev/tty.test-follower")
                self.assertEqual(client.post("/api/robot/disconnect").status_code, 200)
                self.assertEqual(client.post("/api/robot/connect", json={"port": ""}).status_code, 200)
                self.assertEqual(robot.port, "/dev/tty.test-follower")

    def test_cartesian_settle_accepts_measured_pose_with_small_encoder_jitter(self):
        clock_s = [0.0]
        readings = iter(([0.0032, 0, 0], [0.0035, 0, 0],
                         [0.0031, 0, 0], [0.0033, 0, 0]))

        def wait(seconds):
            clock_s[0] += seconds

        actual = wait_for_position(lambda: next(readings), [0, 0, 0],
                                   clock=lambda: clock_s[0], wait=wait)
        self.assertEqual(actual, [0.0033, 0, 0])

    def test_cartesian_settle_reports_real_target_error(self):
        clock_s = [0.0]

        def wait(seconds):
            clock_s[0] += seconds

        with self.assertRaisesRegex(RuntimeError, "best distance 8.0 mm"):
            wait_for_position(lambda: [0.008, 0, 0], [0, 0, 0], timeout_s=0.4,
                              clock=lambda: clock_s[0], wait=wait)

    def test_cartesian_move_replans_from_measured_undershoot(self):
        class LaggyRobot:
            joints = [0.0] * 6
            commands = []

            def get_observation(self):
                return {f"{name}.pos": value for name, value in zip(
                    ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
                    self.joints)}

            def send_action(self, action):
                target = [action[f"{name}.pos"] for name in (
                    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
                self.commands.append(target)
                self.joints = [actual + 0.2 * (command - actual)
                               for actual, command in zip(self.joints, target)]
                return action

        class LinearKinematics:
            def forward_kinematics(self, joints):
                pose = np.eye(4)
                pose[0, 3] = joints[0] / 1000
                return pose

            def inverse_kinematics(self, seed, pose, **_kwargs):
                solved = np.asarray(seed).copy()
                solved[0] = pose[0, 3] * 1000
                return solved

        worker = SO101Hardware()
        worker.robot = LaggyRobot()
        worker.kinematics = LinearKinematics()
        worker.last_command = [0.0] * 6
        with patch("time.sleep"), \
             patch_everywhere("wait_for_joint_settle", side_effect=lambda read, **_kw: read()), \
             patch_everywhere("wait_for_position",
                   side_effect=lambda read, _target, **_kw: read()):
            result = worker.move_to_position_m([0.012, 0.0, 0.0])
        self.assertGreater(len(worker.robot.commands), 4)  # Initial plan needed correction.
        self.assertLessEqual(abs(result["position_m"][0] - 0.012), 0.005)
        self.assertAlmostEqual(worker.last_command[0], 12.0)
        self.assertAlmostEqual(worker.command_baseline[0], worker.current_joints()[0])

    def test_cartesian_move_rejects_large_undershoot(self):
        class LinearKinematics:
            def forward_kinematics(self, joints):
                pose = np.eye(4)
                pose[0, 3] = joints[0] / 1000
                return pose

            def inverse_kinematics(self, seed, pose, **_kwargs):
                solved = np.asarray(seed).copy()
                solved[0] = pose[0, 3] * 1000
                return solved

        worker = SO101Hardware()
        worker.kinematics = LinearKinematics()
        joints = [0.0] * 6

        def send(command, *_args, **_kwargs):
            joints[0] = min(command[0], 6.0)  # A loaded joint stalls at 6 mm.

        def sync():
            worker.last_command = joints.copy()
            return joints.copy()

        with patch.object(worker, "current_joints", side_effect=lambda: joints.copy()), \
             patch.object(worker, "end_effector_position_m", side_effect=lambda: [joints[0] / 1000, 0, 0]), \
             patch.object(worker, "_send", side_effect=send), \
             patch.object(worker, "sync_command_state", side_effect=sync), \
             patch("time.sleep"), \
             patch_everywhere("wait_for_joint_settle", side_effect=lambda read, **_kw: read()), \
             patch_everywhere("wait_for_position", side_effect=lambda read, _target, **_kw: read()):
            with self.assertRaisesRegex(RuntimeError, "did not reach the XYZ target"):
                worker.move_to_position_m([0.02, 0, 0])
        # Intermediate waypoints are no longer settled individually, so no
        # verified waypoint exists; the stalled pose is held (with offset).
        self.assertAlmostEqual(joints[0], 6.0)

    def test_four_mm_probe_is_not_complete_without_motor_motion(self):
        class Kinematics:
            def forward_kinematics(self, joints):
                pose = np.eye(4)
                pose[0, 3] = joints[0] / 1000
                return pose

            def inverse_kinematics(self, seed, pose, **_kwargs):
                solved = np.asarray(seed).copy()
                solved[0] = pose[0, 3] * 1000
                return solved

        worker = SO101Hardware()
        worker.kinematics = Kinematics()
        with patch.object(worker, "current_joints", return_value=[0.0] * 6), \
             patch.object(worker, "_send"), \
             patch_everywhere("wait_for_joint_settle", side_effect=lambda read, **_kw: read()), \
             patch_everywhere("wait_for_position", side_effect=lambda read, _target, **_kw: read()):
            with self.assertRaisesRegex(RuntimeError, "did not move towards the XYZ target despite two corrections"):
                worker.move_to_position_m([0.004, 0.0, 0.0])

    def test_cartesian_move_rejects_pitch_drift_before_sending_commands(self):
        class DriftingKinematics:
            def forward_kinematics(self, joints):
                pose = np.eye(4)
                pose[0, 3] = joints[0] / 1000
                angle = np.deg2rad(joints[1])
                pose[:3, :3] = [[np.cos(angle), 0, np.sin(angle)],
                                [0, 1, 0],
                                [-np.sin(angle), 0, np.cos(angle)]]
                return pose

            def inverse_kinematics(self, seed, pose, **_kwargs):
                solved = np.asarray(seed).copy()
                solved[0] = pose[0, 3] * 1000
                solved[1] = 10  # Would tilt the camera despite the requested pose.
                return solved

        worker = SO101Hardware()
        worker.kinematics = DriftingKinematics()
        worker.search_orientation = np.eye(3)
        with patch.object(worker, "current_joints", return_value=[0.0] * 6), \
             patch.object(worker, "end_effector_position_m", return_value=[0.0, 0.0, 0.0]), \
             patch.object(worker, "_send") as send:
            with self.assertRaisesRegex(RuntimeError, "5° camera deviation"):
                worker.move_to_position_m([0.004, 0.0, 0.0])
        send.assert_not_called()

    def test_cartesian_move_stops_when_measured_path_drops_out_of_plane(self):
        class FallingRobot:
            def __init__(self):
                self.joints = [0.0] * 6
                self.commands = []

            def get_observation(self):
                return {f"{name}.pos": value for name, value in zip(
                    ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
                    self.joints)}

            def send_action(self, action):
                command = [action[f"{name}.pos"] for name in (
                    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
                self.commands.append(command)
                self.joints = command.copy()
                self.joints[1] = -8.0  # Simulated gravity/load drift in Z beyond the 6 mm limit.
                return action

        class Kinematics:
            def forward_kinematics(self, joints):
                pose = np.eye(4)
                pose[0, 3] = joints[0] / 1000
                pose[2, 3] = joints[1] / 1000
                return pose

            def inverse_kinematics(self, seed, pose, **_kwargs):
                solved = np.asarray(seed).copy()
                solved[0] = pose[0, 3] * 1000
                solved[1] = pose[2, 3] * 1000
                return solved

        worker = SO101Hardware()
        worker.robot = FallingRobot()
        worker.kinematics = Kinematics()
        worker.last_command = [0.0] * 6
        worker.last_good_command = [0.0] * 6
        with patch_everywhere("wait_for_joint_settle", side_effect=lambda read, **_kw: read()):
            with self.assertRaisesRegex(RuntimeError, "cross-track error 8.0 mm"):
                worker.move_to_position_m([0.004, 0.0, 0.0])
        # Hold the last verified goal; the measured -4 would lower the arm further.
        self.assertEqual(worker.last_command, [0.0] * 6)
        self.assertGreater(worker.robot.commands[-1][1], 0.0)  # Offset still carries the load.

    def test_cartesian_move_splits_large_joint_change_on_verified_path(self):
        class Robot:
            def __init__(self):
                self.joints = [0.0] * 6
                self.commands = []

            def get_observation(self):
                return {f"{name}.pos": value for name, value in zip(
                    ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
                    self.joints)}

            def send_action(self, action):
                self.joints = [action[f"{name}.pos"] for name in (
                    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
                self.commands.append(self.joints.copy())
                return action

        class Kinematics:
            def forward_kinematics(self, joints):
                pose = np.eye(4)
                pose[0, 3] = joints[0] / 6000
                return pose

            def inverse_kinematics(self, seed, pose, **_kwargs):
                solved = np.asarray(seed).copy()
                solved[0] = pose[0, 3] * 6000
                return solved

        worker = SO101Hardware()
        worker.robot = Robot()
        worker.kinematics = Kinematics()
        worker.last_command = [0.0] * 6
        with patch_everywhere("wait_for_joint_settle", side_effect=lambda read, **_kw: read()), \
             patch_everywhere("wait_for_position", side_effect=lambda read, _target, **_kw: read()):
            result = worker.move_to_position_m([0.004, 0.0, 0.0])
        self.assertAlmostEqual(result["position_m"][0], 0.004)
        self.assertGreaterEqual(len(worker.robot.commands), 4)
        previous = [0.0] * 6
        for command in worker.robot.commands:
            self.assertLessEqual(max(abs(a - b) for a, b in zip(command, previous)), 8)
            previous = command

    def test_cartesian_move_rejects_unsafe_joint_interpolation_before_motion(self):
        class Kinematics:
            def forward_kinematics(self, joints):
                pose = np.eye(4)
                pose[0, 3] = joints[0] / 6000
                if 0 < joints[0] < 12:
                    pose[1, 3] = 0.01
                return pose

            def inverse_kinematics(self, seed, pose, **_kwargs):
                solved = np.asarray(seed).copy()
                solved[0] = pose[0, 3] * 6000
                return solved

        worker = SO101Hardware()
        worker.kinematics = Kinematics()
        worker.last_command = [0.0] * 6
        with patch.object(worker, "current_joints", return_value=[0.0] * 6), \
             patch.object(worker, "end_effector_position_m", return_value=[0.0, 0.0, 0.0]), \
             patch.object(worker, "_send") as send:
            with self.assertRaisesRegex(RuntimeError, "safe joint path"):
                worker.move_to_position_m([0.002, 0.0, 0.0])
        send.assert_not_called()

    def test_cartesian_move_returns_safe_prefix_for_visual_rescoring(self):
        class Robot:
            def __init__(self):
                self.joints = [0.0] * 6
                self.commands = []

            def get_observation(self):
                return {f"{name}.pos": value for name, value in zip(
                    ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
                    self.joints)}

            def send_action(self, action):
                self.joints = [action[f"{name}.pos"] for name in (
                    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]
                self.commands.append(self.joints.copy())
                return action

        class Kinematics:
            def forward_kinematics(self, joints):
                pose = np.eye(4)
                pose[0, 3] = joints[0] / 6000
                if 0 < joints[1] < 12:
                    pose[1, 3] = 0.01
                return pose

            def inverse_kinematics(self, seed, pose, **_kwargs):
                solved = np.asarray(seed).copy()
                solved[0] = pose[0, 3] * 6000
                solved[1] = 12 if pose[0, 3] > 0.004 else 0
                return solved

        worker = SO101Hardware()
        worker.robot = Robot()
        worker.kinematics = Kinematics()
        worker.last_command = [0.0] * 6
        with patch_everywhere("wait_for_joint_settle", side_effect=lambda read, **_kw: read()), \
             patch_everywhere("wait_for_position", side_effect=lambda read, _target, **_kw: read()):
            result = worker.move_to_position_m([0.008, 0.0, 0.0])
        self.assertAlmostEqual(result["position_m"][0], 0.004)
        self.assertTrue(worker.robot.commands)
        self.assertTrue(all(command[1] == 0 for command in worker.robot.commands))

    def test_uploaded_lerobot_video_recovers_episode_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "meta").mkdir()
            (root / "meta/info.json").write_text('{"total_episodes": 1}')
            video = root / "file-000.mp4"
            video.write_bytes(b"the recorded wrist video")
            info = {"name": "test", "fps": 30, "durationS": 13.0, "episodeIndex": 0,
                    "totalEpisodes": 1, "videoStartS": 0.0, "videoPath": video}

            def dataset(key):
                if key == config.DATASET_KEY:
                    return root
                raise HTTPException(422, "Other dataset unavailable")

            with patch.object(datasets, "demo_dataset_dir", side_effect=dataset), \
                 patch.object(datasets, "demo_metadata", return_value=info):
                client = TestClient(api.app)
                matched = client.post("/api/demo/identify-video", files={
                    "file": ("file-000.mp4", video.read_bytes(), "video/mp4")})
                unmatched = client.post("/api/demo/identify-video", files={
                    "file": ("file-000.mp4", b"other recorded wrist video", "video/mp4")})
        self.assertEqual(matched.status_code, 200)
        self.assertEqual(matched.json()["demoMatches"][0]["datasetKey"], config.DATASET_KEY)
        self.assertEqual(matched.json()["demoMatches"][0]["episodeIndex"], 0)
        self.assertEqual(unmatched.json()["demoMatches"], [])

    def test_disconnect_can_stop_a_running_task_and_release_the_arm(self):
        import threading

        closed = []
        fake = SimpleNamespace(close=lambda keep_torque=False: closed.append(keep_torque), connected=True, mode="hardware")
        task_seen_stop = threading.Event()

        def running_task():
            with state.robot_task_lock:
                state.robot_stop_event.clear()
                started.set()
                if state.robot_stop_event.wait(5):  # a search checks this between frames
                    task_seen_stop.set()

        started = threading.Event()
        with patch.object(state, "robot", fake), patch.object(state.camera, "source", "usb"):
            client = TestClient(api.app)
            worker = threading.Thread(target=running_task)
            worker.start()
            started.wait(2)
            self.assertEqual(client.post("/api/robot/disconnect").status_code, 409)  # UI default
            response = client.post("/api/robot/disconnect", params={"stop_running": "true", "wait_s": 5, "keep_torque": "true"})
            worker.join(5)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(task_seen_stop.is_set())
        self.assertEqual(closed, [True])  # handed over holding its pose

    def test_plan_error_keeps_match_for_retry(self):
        fake = FakeRobot()
        match = SearchResult(True, Trial((0.2, 0.0, 0.1), 0.05), (Trial((0.2, 0.0, 0.1), 0.05),),
                             best_joints=(0.0,) * 6)
        ref = {"datasetKey": "tele-test", "demoStartS": 8.67, "episodeIndex": 0}
        with patch.object(state, "robot", fake), patch.object(state, "reference", ref), \
             patch.object(state, "reference_revision", 3), \
             patch.object(state, "matched_search", match), \
             patch.object(state, "matched_reference_revision", 3), \
             patch.object(datasets, "demo_metadata", return_value={"durationS": 35}), \
             patch("backend.workflow.execute_demo_segment", side_effect=ValueError("Planning failed")):
            client = TestClient(api.app)
            response = client.post("/api/robot/execute", json={"end_s": 9.5})
            self.assertEqual(response.status_code, 422)
            self.assertTrue(client.get("/api/status").json()["matchReady"])

    def test_relative_ik_retries_continuous_demo_branch(self):
        class Robot:
            def get_observation(self):
                return {f"{name}.pos": 0.0 for name in (
                    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}

        class Kinematics:
            """x position = pan / 1000; exact IK."""
            def forward_kinematics(self, joints):
                pose = np.eye(4)
                pose[0, 3] = float(joints[0]) / 1000
                return pose
            def inverse_kinematics(self, seed, desired, **_kwargs):
                return np.asarray([desired[0, 3] * 1000, 0, 0, 0, 0, 0], dtype=float)

        class BranchKinematics(Kinematics):
            """From the current pose the solver falls onto a wrong branch (12 for 6)."""
            def inverse_kinematics(self, seed, desired, **kwargs):
                target = desired[0, 3] * 1000
                if target > 3 and seed[0] < 5:
                    return np.asarray([12, 0, 0, 0, 0, 0], dtype=float)
                return super().inverse_kinematics(seed, desired, **kwargs)

        worker = SO101Hardware()
        worker.robot = Robot()
        worker.kinematics = BranchKinematics()
        # The demo starts where the follower stands and moves the pan by 6.
        plan = worker.plan_relative_actions([[0] * 6, [6, 0, 0, 0, 0, 0]], [0] * 6)
        self.assertEqual(plan["actions"][1][0], 6)  # Seeded along the demo, not from the current pose.

        worker.kinematics = Kinematics()
        plan = worker.plan_relative_actions([[0] * 6, [12, 0, 0, 0, 0, 0]], [0] * 6)
        self.assertEqual(plan["pre_action_waypoints"]["1"][0][0], 6)  # A 12° step gets a waypoint.

        plan = worker.plan_relative_actions([[0] * 6, [10, 0, 0, 0, 0, 0]], [0] * 6)
        self.assertEqual(plan["pre_action_waypoints"]["1"][0][0], 5)
        self.assertEqual(plan["actions"][1][0], 10)

        class IdentityKinematics:
            """Every pose looks the same: only how a fixed IK solution is reached matters."""
            def forward_kinematics(self, _joints):
                return np.eye(4)

        class SlightIkAdjustment(IdentityKinematics):
            def inverse_kinematics(self, seed, desired, **kwargs):
                return np.asarray([10, 8.3, 0, 0, 0, 0], dtype=float)

        worker.kinematics = SlightIkAdjustment()
        plan = worker.plan_relative_actions([[10, 7.2, 0, 0, 0, 0]], [0] * 6)
        self.assertAlmostEqual(plan["pre_action_waypoints"]["0"][0][1], 4.15)

        class LateIkAdjustment(IdentityKinematics):
            def inverse_kinematics(self, seed, desired, **kwargs):
                return np.asarray([8.5, 0, 0, 0, 0, 0], dtype=float)

        worker.kinematics = LateIkAdjustment()
        plan = worker.plan_relative_actions([[6.4, 0, 0, 0, 0, 0]], [0] * 6)
        self.assertAlmostEqual(plan["pre_action_waypoints"]["0"][0][0], 4.25)
        self.assertAlmostEqual(plan["actions"][0][0], 8.5)

        class FastRecordedStart(IdentityKinematics):
            def inverse_kinematics(self, seed, desired, **kwargs):
                return np.asarray([10.4, -16.1, 15.0, 0, 0, 0], dtype=float)

        worker.kinematics = FastRecordedStart()
        plan = worker.plan_relative_actions([[9.4, -12.7, 12.5, 0, 0, 0]], [0] * 6)
        self.assertEqual(len(plan["pre_action_waypoints"]["0"]), 2)
        commands = [[0] * 6, *plan["pre_action_waypoints"]["0"], plan["actions"][0]]
        self.assertTrue(all(max(abs(a - b) for a, b in zip(first, second)) <= 8
                            for first, second in zip(commands, commands[1:])))

    def test_search_motion_limits_are_validated(self):
        client = TestClient(api.app)
        self.assertEqual(client.post("/api/robot/search", json={
            "threshold": 0.1, "radius_cm": 31, "max_roll_deg": 15}).status_code, 422)
        self.assertEqual(client.post("/api/robot/search", json={
            "threshold": 0.1, "radius_cm": 3, "max_roll_deg": 91}).status_code, 422)

    def test_new_motion_sequence_rebases_guard_without_erasing_last_goal(self):
        class SimRobot:
            def get_observation(self):
                return {f"{name}.pos": 0.0 for name in (
                    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")}

            def send_action(self, action):
                return action

        worker = SO101Hardware()
        worker.robot = SimRobot()
        worker.last_command = [40.0] * 6
        self.assertEqual(worker.sync_command_state(), [0.0] * 6)
        self.assertEqual(worker.last_command, [40.0] * 6)
        self.assertEqual(worker.command_baseline, [0.0] * 6)
        worker.send_action([6.0, 0, 0, 0, 0, 0])
        self.assertEqual(worker.last_command[0], 6.0)

    def test_reference_roll_and_opening_are_set_before_search(self):
        fake = FakeRobot()
        observed = (15, 0, 0, 0, -21, 49.8243381662)
        commands = []
        original_send = fake.send_action

        def send(joints):
            commands.append(tuple(joints))
            original_send(joints)

        fake.send_action = send
        target = reference_joint_targets(observed, gazebo_gripper_degrees=True)
        align_reference_roll_opening(fake, observed, gazebo_gripper_degrees=True, wait=lambda _: None)
        self.assertEqual(fake.joints[:4], (0, 0, 0, 0))
        self.assertAlmostEqual(fake.joints[4], -21)
        self.assertAlmostEqual(fake.joints[5], target[5])
        self.assertTrue(all(max(abs(a - b) for a, b in zip(current, previous)) <= 7.001
                            for current, previous in zip(commands, [(0,) * 6, *commands[:-1]])))

    def test_gazebo_connection_selects_simulated_camera(self):
        class SimRobot:
            connected = False
            mode = "hardware"
            def connect(self, port, robot_id, urdf_path, gazebo_url=None):
                self.connected = True
                self.mode = "gazebo" if gazebo_url else "hardware"
                self.url = gazebo_url
                return {"joints": [0] * 6, "position_m": [0, 0, 0]}
            def close(self, keep_torque=False):
                self.connected = False
                self.mode = "hardware"

        class SimCamera:
            source = "usb"
            index = 0
            device = None
            paused = False
            def set_gazebo(self, url):
                self.source = "gazebo"
                self.url = url
            def frame(self):
                return None
            def set_index(self, index, device=None):
                self.source = "usb"

        robot, camera = SimRobot(), SimCamera()
        with patch.object(state, "robot", robot), patch.object(state, "camera", camera):
            client = TestClient(api.app)
            denied = client.post("/api/robot/connect", json={"mode": "gazebo", "gazebo_url": "http://example.com:8765"})
            self.assertEqual(denied.status_code, 422)
            response = client.post("/api/robot/connect", json={"mode": "gazebo"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(camera.source, "gazebo")
            self.assertEqual(robot.url, "http://127.0.0.1:8765")
            self.assertEqual(client.get("/api/status").json()["robotMode"], "gazebo")
            self.assertEqual(client.post("/api/camera/source", json={"index": 0}).status_code, 409)
            self.assertEqual(client.post("/api/robot/disconnect").status_code, 200)
            self.assertEqual(camera.source, "usb")

    def test_sim_initial_pose_moves_in_bounded_joint_steps(self):
        class SimRobot:
            connected = True
            mode = "gazebo"
            joints = (0.0,) * 6
            commands = []
            settling_reads = 0
            def configure_gazebo_profile(self, profile):
                self.profile = profile
            def current_joints(self):
                if len(self.commands) == 3:
                    self.settling_reads += 1
                    if self.settling_reads <= 2:
                        return (self.joints[0] + 4.0, *self.joints[1:])
                return self.joints
            def sync_command_state(self):
                return self.joints
            def send_action(self, joints):
                self.commands.append(joints)
                self.joints = joints
            def settle_joints(self, joints, tolerance_deg=0.5, settle_timeout_s=4.0):
                return self.joints
            def hold_position(self):
                return self.joints

        fake = SimRobot()
        action = type("Action", (), {"observed_joints": (21.0, -14.0, 0.0, 0.0, 0.0, 7.0)})()
        with patch.object(state, "robot", fake), patch.object(state, "reference", {
                "datasetKey": "ros-pai-cube", "demoStartS": 3.0, "episodeIndex": 0}), \
             patch.object(datasets, "demo_metadata", return_value={"durationS": 35}), \
             patch.object(datasets, "load_demo_actions", return_value=[action]), \
             patch.object(robot_api, "reset_gazebo_cube") as reset_cube, \
             patch.object(time, "sleep"):
            response = TestClient(api.app).post("/api/robot/reference-pose")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(fake.commands), 3)
        self.assertEqual(fake.joints, action.observed_joints)
        self.assertLessEqual(max(abs(v) for v in fake.commands[0]), 7)
        self.assertGreaterEqual(fake.settling_reads, 5)
        self.assertTrue(response.json()["cubeReset"])
        reset_cube.assert_called_once()

    def test_reference_pose_button_moves_hardware_before_search(self):
        fake = FakeRobot()
        commands = []
        original_send = fake.send_action

        def send(joints):
            commands.append(tuple(joints))
            original_send(joints)

        fake.send_action = send
        target = (14.0, -7.0, 0.0, 0.0, 7.0, 21.0)
        action = SimpleNamespace(observed_joints=target)
        with patch.object(state, "robot", fake), patch.object(state, "reference", {
                "datasetKey": "tele-test", "demoStartS": 8.0, "episodeIndex": 0}), \
             patch.object(datasets, "demo_metadata", return_value={"durationS": 35}), \
             patch.object(datasets, "load_demo_actions", return_value=[action]), \
             patch.object(robot_api, "reset_gazebo_cube") as reset_cube, \
             patch.object(time, "sleep"):
            response = TestClient(api.app).post("/api/robot/reference-pose")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(fake.joints, target)
        self.assertEqual(len(commands), 3)
        self.assertTrue(all(max(abs(a - b) for a, b in zip(command, previous)) <= 7.001
                            for command, previous in zip(commands, [(0.0,) * 6, *commands[:-1]])))
        self.assertFalse(response.json()["cubeReset"])
        reset_cube.assert_not_called()

    def test_reference_pose_rejects_joint_limit_before_moving(self):
        fake = FakeRobot()
        action = SimpleNamespace(observed_joints=(120.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        with patch.object(state, "robot", fake), patch.object(state, "reference", {
                "datasetKey": "tele-test", "demoStartS": 8.0, "episodeIndex": 0}), \
             patch.object(datasets, "demo_metadata", return_value={"durationS": 35}), \
             patch.object(datasets, "load_demo_actions", return_value=[action]):
            response = TestClient(api.app).post("/api/robot/reference-pose")
        self.assertEqual(response.status_code, 422)
        self.assertIn("shoulder_pan", response.json()["detail"])
        self.assertEqual(fake.joints, (0.0,) * 6)

    def test_reference_pose_reports_joint_that_did_not_reach_waypoint(self):
        from fastapi import HTTPException

        fake = FakeRobot()
        fake.connected = True
        fake.mode = "hardware"
        commands = []
        fake.send_action = lambda joints: commands.append(tuple(joints))
        action = SimpleNamespace(observed_joints=(7.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        clock = [0.0]

        def wait(seconds):
            clock[0] += seconds

        with patch.object(state, "robot", fake), patch.object(state, "reference", {
                "datasetKey": "tele-test", "demoStartS": 8.0, "episodeIndex": 0}), \
             patch.object(datasets, "demo_metadata", return_value={"durationS": 35}), \
             patch.object(datasets, "load_demo_actions", return_value=[action]), \
             patch.object(time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(time, "sleep", side_effect=wait):
            with self.assertRaises(HTTPException) as error:
                robot_api.load_reference_pose()
        self.assertIn("shoulder_pan stayed at 0.0 instead of 7.0", error.exception.detail)
        self.assertEqual(commands[-1], (0.0,) * 6)

    def test_failed_reference_pose_still_allows_search_from_current_pose(self):
        trial = Trial((0.2, 0, 0.1), 0.3, {"lpips": 0.3}, "visibility")
        fake = FakeRobot()
        ref = {"prompt": "spray bottle", "object": {"areaPx": 10},
               "_mask_array": np.ones((2, 2), dtype=np.uint8)}
        with patch.object(state, "robot", fake), patch.object(state, "reference", ref), \
             patch.object(state, "reference_revision", 14), \
             patch.object(state, "failed_reference_revision", 14), \
             patch("backend.workflow.find_matching_pose",
                   return_value=SearchResult(False, trial, (trial,))) as search:
            client = TestClient(api.app)
            allowed = client.post("/api/robot/search", json={"threshold": 0.1})
        self.assertEqual(allowed.status_code, 200)
        search.assert_called_once()

    def test_failed_xyz_path_is_reported_but_does_not_block_next_search(self):
        fake = FakeRobot()
        ref = {"prompt": "spray bottle", "object": {"areaPx": 10},
               "_mask_array": np.ones((2, 2), dtype=np.uint8)}
        with patch.object(state, "robot", fake), patch.object(state, "reference", ref), \
             patch.object(state, "reference_revision", 15), \
             patch("backend.workflow.find_matching_pose",
                   side_effect=MotionLimitError("SO-101 left the planned XYZ path")) as search:
            client = TestClient(api.app)
            first = client.post("/api/robot/search", json={"threshold": 0.1})
            status = client.get("/api/status").json()
            second = client.post("/api/robot/search", json={"threshold": 0.1})
        self.assertEqual(first.status_code, 422)
        self.assertTrue(status["motionRecoveryRequired"])
        self.assertEqual(second.status_code, 422)  # The search ran again.
        self.assertEqual(search.call_count, 2)

    def test_reference_pose_explains_missing_demo_joints(self):
        fake = FakeRobot()
        with patch.object(state, "robot", fake), patch.object(state, "reference", {
                "prompt": "spray bottle", "object": {"areaPx": 10}}):
            response = TestClient(api.app).post("/api/robot/reference-pose")
        self.assertEqual(response.status_code, 409)
        self.assertIn("LeRobot dataset", response.json()["detail"])
        self.assertEqual(fake.joints, (0.0,) * 6)

    def test_cube_reset_uses_pose_from_generated_world(self):
        with tempfile.TemporaryDirectory() as folder:
            world = Path(folder) / "world.sdf"
            world.write_text('<sdf><world name="pai_world"><model name="cube_small">'
                             '<pose>0.31 0.12 0.41 0 0 0.06</pose>'
                             '</model></world></sdf>')
            with patch("backend.robots.so101.gazebo_gateway.shutil.which", return_value="gz"), \
                 patch("backend.robots.so101.gazebo_gateway.subprocess.run", return_value=SimpleNamespace(
                    returncode=0, stdout="data: true", stderr="")) as run:
                reset_cube_pose(world)
        command = run.call_args.args[0]
        self.assertIn("/world/pai_world/set_pose", command)
        self.assertIn('x: 0.31 y: 0.12 z: 0.41', command[-1])

    def test_random_cube_offset_uses_world_start_and_keeps_height(self):
        with tempfile.TemporaryDirectory() as folder:
            world = Path(folder) / "world.sdf"
            world.write_text('<sdf><world name="pai_world"><model name="cube_small">'
                             '<pose>0.24 0.11 0.41 0 0 0.06</pose>'
                             '</model></world></sdf>')
            with patch("backend.robots.so101.gazebo_gateway.shutil.which", return_value="gz"), \
                 patch("backend.robots.so101.gazebo_gateway.subprocess.run", return_value=SimpleNamespace(
                    returncode=0, stdout="data: true", stderr="")) as run, \
                 patch("backend.robots.so101.gazebo_gateway.random.uniform", side_effect=[0.02, 0.0]):
                result = randomize_cube_pose(world)
        self.assertAlmostEqual(result["offsetXCm"], 2)
        self.assertAlmostEqual(result["offsetYCm"], 0)
        self.assertAlmostEqual(result["zM"], 0.41)
        self.assertIn('x: 0.26 y: 0.11 z: 0.41', run.call_args.args[0][-1])

    def test_random_cube_endpoint_invalidates_old_match(self):
        fake = FakeRobot()
        fake.mode = "gazebo"
        match = SearchResult(True, Trial((0.2, 0.0, 0.1), 0.05),
                             (Trial((0.2, 0.0, 0.1), 0.05),))
        with patch.object(state, "robot", fake), patch.object(state, "reference", {
                "datasetKey": "ros-pai-cube", "demoStartS": 3.0}), \
             patch.object(state, "matched_search", match), \
             patch.object(state, "matched_reference_revision", state.reference_revision), \
             patch.object(robot_api, "randomize_gazebo_cube", return_value={
                "offsetXCm": 2.0, "offsetYCm": 0.0, "xM": 0.26, "yM": 0.11, "zM": 0.41}):
            response = TestClient(api.app).post("/api/robot/sim/randomize-cube")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["offsetXCm"], 2.0)
            self.assertFalse(TestClient(api.app).get("/api/status").json()["matchReady"])

    def test_editable_world_pose_drives_generated_offset(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "sim/pai_cube/world.sdf"
            source.parent.mkdir(parents=True)
            source.write_text('<sdf><world name="pai_world"><model name="cube_small">'
                              '<pose>0.30 0.12 0.41 0 0 0.06</pose>'
                              '</model></world></sdf>')
            with patch.object(prepare_pai_cube, "ROOT", root):
                generated = prepare_pai_cube.prepare_world(0.02)
            pose = ET.parse(generated).find(".//model[@name='cube_small']/pose").text
        self.assertAlmostEqual(float(pose.split()[0]), 0.32)
        self.assertAlmostEqual(float(pose.split()[1]), 0.12)

    def test_selected_demo_reference_drives_search(self):
        fake = FakeRobot()
        ref = {"datasetKey": "tele-test", "demoStartS": 8.67, "episodeIndex": 0, "prompt": "spray bottle", "object": {"areaPx": 100}, "_mask_array": object()}
        action = type("Action", (), {"observed_joints": (0, 0, 0, 0, 12, 40)})()
        with patch.object(state, "robot", fake), patch.object(state, "reference", ref), \
             patch.object(state, "reference_revision", 7), \
             patch.object(state, "matched_search", None), \
             patch.object(state, "matched_reference_revision", None), \
             patch.object(datasets, "demo_metadata", return_value={"durationS": 35}), \
             patch.object(datasets, "load_demo_actions", return_value=[action]), \
             patch.object(search_api, "measure_current_visual", return_value={"centerDx": 0, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.95}), \
             patch("backend.workflow.align_reference_roll_opening") as align, \
             patch("backend.workflow.execute_demo_segment", return_value=25) as replay:
            client = TestClient(api.app)
            response = client.post(
                "/api/robot/search",
                json={"threshold": 0.1},
            )
            self.assertEqual(replay.call_count, 0)
            align.assert_called_once()
            self.assertEqual(align.call_args.args[1], action.observed_joints)
            self.assertTrue(client.get("/api/status").json()["matchReady"])
            executed = client.post("/api/robot/execute", json={"end_s": 9.5})
            self.assertEqual(executed.status_code, 200)
            self.assertEqual(executed.json()["actionsSent"], 25)
            self.assertEqual(replay.call_count, 1)
            self.assertEqual(replay.call_args.kwargs["episode_index"], 0)
            self.assertIsNone(replay.call_args.kwargs["absolute_place"])  # Dataset: worker default.
            self.assertTrue(executed.json()["fromMatchedPose"])
            self.assertFalse(client.get("/api/status").json()["matchReady"])
            # The match is consumed, but a second execution still runs from the current pose.
            again = client.post("/api/robot/execute", json={"end_s": 9.5})
            self.assertEqual(again.status_code, 200)
            self.assertFalse(again.json()["fromMatchedPose"])
            self.assertIsNone(replay.call_args.args[1])
        self.assertEqual(response.status_code, 200)
        # The view already matches: one measurement plus the confirmation, no move.
        self.assertEqual(response.json()["trials"], 2)
        self.assertEqual(response.json()["lastPhase"], "confirm")
        self.assertTrue(response.json()["matched"])
        self.assertEqual(fake.moves, [])

    def test_uploaded_frame_can_search_but_cannot_replay(self):
        fake = FakeRobot()
        ref = {"prompt": "spray bottle", "object": {"areaPx": 100}, "_mask_array": object()}
        with patch.object(state, "robot", fake), patch.object(state, "reference", ref), \
             patch.object(state, "matched_search", None), patch.object(state, "matched_reference_revision", None), \
             patch.object(search_api, "measure_current_visual", return_value={"centerDx": 0, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.95}):
            client = TestClient(api.app)
            response = client.post("/api/robot/search", json={"threshold": 0.1})
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["matched"])
            self.assertEqual(client.post("/api/robot/execute", json={"end_s": 9.5}).status_code, 409)

    def test_gazebo_demo_routes_and_hardware_execution_guard(self):
        client = TestClient(api.app)
        info = client.get("/api/demo/info", params={"dataset_key": "gazebo-demo", "episode_index": 0})
        self.assertEqual(info.status_code, 200)
        self.assertEqual(info.json()["fps"], 10)
        self.assertEqual(info.json()["durationS"], 3.1)
        video = client.get("/api/demo/video", params={"dataset_key": "gazebo-demo"})
        self.assertEqual(video.status_code, 200)
        self.assertEqual(video.content[:4], b"\x00\x00\x00\x20")
        actions = client.get("/api/demo/actions", params={
            "dataset_key": "gazebo-demo", "start_s": 1.0, "end_s": 3.0,
        })
        self.assertEqual(actions.json()["count"], 21)
        with patch.object(state, "robot", FakeRobot()), \
             patch.object(state, "reference", {"datasetKey": "gazebo-demo", "demoStartS": 1.0}), \
             patch.object(state, "matched_search", object()), \
             patch.object(state, "matched_reference_revision", 11), \
             patch.object(state, "reference_revision", 11):
            denied = client.post("/api/robot/execute", json={"end_s": 3.0})
        self.assertEqual(denied.status_code, 409)
        self.assertIn("Gazebo-Modus", denied.json()["detail"])

    def test_ros_pai_cube_episode_contains_only_first_13_seconds(self):
        client = TestClient(api.app)
        info = client.get("/api/demo/info", params={"dataset_key": "ros-pai-cube"})
        self.assertEqual(info.status_code, 200)
        self.assertEqual(info.json()["totalEpisodes"], 1)
        self.assertAlmostEqual(info.json()["durationS"], 13.02)
        actions = client.get("/api/demo/actions", params={
            "dataset_key": "ros-pai-cube", "start_s": 3.0, "end_s": 6.0,
        })
        self.assertEqual(actions.status_code, 200)
        self.assertEqual(actions.json()["count"], 151)

    def test_changed_orientation_replays_from_current_pose_without_match(self):
        fake = FakeRobot()
        ref = {"datasetKey": "tele-test", "demoStartS": 8.67, "episodeIndex": 0, "prompt": "spray bottle", "object": {"areaPx": 100}, "_mask_array": object()}
        with patch.object(state, "robot", fake), patch.object(state, "reference", ref), \
             patch.object(state, "reference_revision", 8), \
             patch.object(state, "matched_search", None), \
             patch.object(state, "matched_reference_revision", None), \
             patch.object(search_api, "measure_current_visual", return_value={"centerDx": 0, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.95}), \
             patch("backend.workflow.execute_demo_segment") as replay:
            client = TestClient(api.app)
            self.assertEqual(client.post("/api/robot/search", json={"threshold": 0.1}).status_code, 200)
            fake.joints = (3.0, 0, 0, 0, 0, 0)
            replay.return_value = 4
            response = client.post("/api/robot/execute", json={"end_s": 9.5})
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()["fromMatchedPose"])
            self.assertIsNone(replay.call_args.args[1])  # The stale match is not used.

    def test_episode_index_selects_matching_video_and_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "meta/episodes/chunk-000").mkdir(parents=True)
            (root / "meta/info.json").write_text(json.dumps({
                "fps": 30, "total_episodes": 2,
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            }))
            pl.DataFrame({
                "episode_index": [0, 1], "length": [60, 90],
                "videos/observation.images.wrist/chunk_index": [0, 0],
                "videos/observation.images.wrist/file_index": [0, 1],
                "videos/observation.images.wrist/from_timestamp": [0.0, 4.0],
                "videos/observation.images.wrist/to_timestamp": [2.0, 7.0],
            }).write_parquet(root / "meta/episodes/chunk-000/file-000.parquet")
            for index in (0, 1):
                video = root / f"videos/observation.images.wrist/chunk-000/file-{index:03d}.mp4"
                video.parent.mkdir(parents=True, exist_ok=True)
                video.write_bytes(b"video")
            (root / "data/chunk-000").mkdir(parents=True)
            pl.DataFrame({
                "episode_index": [0, 1], "timestamp": [0.5, 0.5],
                "action": [[0.0] * 6, [1.0] * 6],
                "observation.state": [[0.0] * 6, [1.0] * 6],
            }).write_parquet(root / "data/chunk-000/file-000.parquet")
            with patch.object(datasets, "DATASET_DIR", root):
                client = TestClient(api.app)
                info = client.get("/api/demo/info", params={"episode_index": 1})
                self.assertEqual(info.status_code, 200)
                self.assertEqual(info.json()["durationS"], 3.0)
                self.assertEqual(info.json()["videoStartS"], 4.0)
                video = client.get("/api/demo/video", params={"episode_index": 1})
                self.assertEqual(video.content, b"video")
                actions = client.get("/api/demo/actions", params={
                    "episode_index": 1, "start_s": 0.0, "end_s": 1.0,
                })
                self.assertEqual(actions.json()["count"], 1)
                self.assertEqual(datasets.load_demo_actions(root, 0.0, 1.0, 1)[0].joints, (1.0,) * 6)
                self.assertEqual(client.get("/api/demo/info", params={"episode_index": 2}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
