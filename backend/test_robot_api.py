import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

from fastapi.testclient import TestClient
import polars as pl
import numpy as np

from backend import app as api
from backend.robot_workflow import align_reference_roll_opening, reference_joint_targets
from backend.so101_worker import SO101Hardware
from backend.gazebo_ros_gateway import randomize_cube_pose, reset_cube_pose
from backend.pose_search import SearchResult, Trial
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

    def move_to_position_m(self, position):
        self.moves.append(position)

    def send_action(self, joints):
        self.joints = tuple(joints)


class RobotApiTests(unittest.TestCase):
    def test_plan_error_keeps_match_for_retry(self):
        fake = FakeRobot()
        match = SearchResult(True, Trial((0.2, 0.0, 0.1), 0.05), (Trial((0.2, 0.0, 0.1), 0.05),),
                             best_joints=(0.0,) * 6)
        ref = {"datasetKey": "tele-test", "demoStartS": 8.67, "episodeIndex": 0}
        with patch.object(api, "robot", fake), patch.object(api, "reference", ref), \
             patch.object(api, "reference_revision", 3), \
             patch.object(api, "matched_search", match), \
             patch.object(api, "matched_reference_revision", 3), \
             patch.object(api, "demo_metadata", return_value={"durationS": 35}), \
             patch("backend.robot_workflow.execute_demo_segment", side_effect=ValueError("Planung fehlgeschlagen")):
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
            def forward_kinematics(self, _joints):
                return np.eye(4)
            def inverse_kinematics(self, seed, _desired, **_kwargs):
                return np.asarray([12 if seed[0] < 5 else 6, 0, 0, 0, 0, 0], dtype=float)

        worker = SO101Hardware()
        worker.robot = Robot()
        worker.kinematics = Kinematics()
        plan = worker.plan_relative_actions([[6, 0, 0, 0, 0, 0]], [0] * 6)
        self.assertEqual(plan["actions"][0][0], 6)

        class JumpKinematics(Kinematics):
            def inverse_kinematics(self, seed, desired, **kwargs):
                return np.asarray([12, 0, 0, 0, 0, 0], dtype=float)

        worker.kinematics = JumpKinematics()
        plan = worker.plan_relative_actions([[6, 0, 0, 0, 0, 0]], [0] * 6)
        self.assertEqual(plan["pre_action_waypoints"]["0"][0][0], 6)

        class RecordedJumpKinematics(Kinematics):
            def inverse_kinematics(self, seed, desired, **kwargs):
                return np.asarray([10, 0, 0, 0, 0, 0], dtype=float)

        worker.kinematics = RecordedJumpKinematics()
        plan = worker.plan_relative_actions([[10, 0, 0, 0, 0, 0]], [0] * 6)
        self.assertEqual(plan["pre_action_waypoints"]["0"][0][0], 5)
        self.assertEqual(plan["actions"][0][0], 10)

        class SlightIkAdjustment(Kinematics):
            def inverse_kinematics(self, seed, desired, **kwargs):
                return np.asarray([10, 8.3, 0, 0, 0, 0], dtype=float)

        worker.kinematics = SlightIkAdjustment()
        plan = worker.plan_relative_actions([[10, 7.2, 0, 0, 0, 0]], [0] * 6)
        self.assertAlmostEqual(plan["pre_action_waypoints"]["0"][0][1], 4.15)

        class LateIkAdjustment(Kinematics):
            def inverse_kinematics(self, seed, desired, **kwargs):
                return np.asarray([8.5, 0, 0, 0, 0, 0], dtype=float)

        worker.kinematics = LateIkAdjustment()
        plan = worker.plan_relative_actions([[6.4, 0, 0, 0, 0, 0]], [0] * 6)
        self.assertAlmostEqual(plan["pre_action_waypoints"]["0"][0][0], 4.25)
        self.assertAlmostEqual(plan["actions"][0][0], 8.5)

        class FastRecordedStart(Kinematics):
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
            "threshold": 0.1, "radius_cm": 7, "max_roll_deg": 15}).status_code, 422)
        self.assertEqual(client.post("/api/robot/search", json={
            "threshold": 0.1, "radius_cm": 3, "max_roll_deg": 31}).status_code, 422)

    def test_new_motion_sequence_forgets_stale_last_command(self):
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
            def close(self):
                self.connected = False
                self.mode = "hardware"

        class SimCamera:
            source = "usb"
            index = 0
            def set_gazebo(self, url):
                self.source = "gazebo"
                self.url = url
            def frame(self):
                return None
            def set_index(self, index):
                self.source = "usb"

        robot, camera = SimRobot(), SimCamera()
        with patch.object(api, "robot", robot), patch.object(api, "camera", camera):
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

        fake = SimRobot()
        action = type("Action", (), {"observed_joints": (21.0, -14.0, 0.0, 0.0, 0.0, 7.0)})()
        with patch.object(api, "robot", fake), patch.object(api, "reference", {
                "datasetKey": "ros-pai-cube", "demoStartS": 3.0, "episodeIndex": 0}), \
             patch.object(api, "demo_metadata", return_value={"durationS": 35}), \
             patch.object(api, "load_demo_actions", return_value=[action]), \
             patch.object(api, "reset_gazebo_cube") as reset_cube, \
             patch.object(api.time, "sleep"):
            response = TestClient(api.app).post("/api/robot/sim/initial-pose")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(fake.commands), 3)
        self.assertEqual(fake.joints, action.observed_joints)
        self.assertLessEqual(max(abs(v) for v in fake.commands[0]), 7)
        self.assertGreaterEqual(fake.settling_reads, 5)
        self.assertTrue(response.json()["cubeReset"])
        reset_cube.assert_called_once()

    def test_cube_reset_uses_pose_from_generated_world(self):
        with tempfile.TemporaryDirectory() as folder:
            world = Path(folder) / "world.sdf"
            world.write_text('<sdf><world name="pai_world"><model name="cube_small">'
                             '<pose>0.31 0.12 0.41 0 0 0.06</pose>'
                             '</model></world></sdf>')
            with patch("backend.gazebo_ros_gateway.shutil.which", return_value="gz"), \
                 patch("backend.gazebo_ros_gateway.subprocess.run", return_value=SimpleNamespace(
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
            with patch("backend.gazebo_ros_gateway.shutil.which", return_value="gz"), \
                 patch("backend.gazebo_ros_gateway.subprocess.run", return_value=SimpleNamespace(
                    returncode=0, stdout="data: true", stderr="")) as run, \
                 patch("backend.gazebo_ros_gateway.random.uniform", side_effect=[0.02, 0.0]):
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
        with patch.object(api, "robot", fake), patch.object(api, "reference", {
                "datasetKey": "ros-pai-cube", "demoStartS": 3.0}), \
             patch.object(api, "matched_search", match), \
             patch.object(api, "matched_reference_revision", api.reference_revision), \
             patch.object(api, "randomize_gazebo_cube", return_value={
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
        with patch.object(api, "robot", fake), patch.object(api, "reference", ref), \
             patch.object(api, "reference_revision", 7), \
             patch.object(api, "matched_search", None), \
             patch.object(api, "matched_reference_revision", None), \
             patch.object(api, "demo_metadata", return_value={"durationS": 35}), \
             patch.object(api, "load_demo_actions", return_value=[action]), \
             patch.object(api, "measure_current_visual", return_value={"centerDx": 0, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.95}), \
             patch("backend.robot_workflow.align_reference_roll_opening") as align, \
             patch("backend.robot_workflow.execute_demo_segment", return_value=25) as replay:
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
            self.assertFalse(client.get("/api/status").json()["matchReady"])
            self.assertEqual(client.post("/api/robot/execute", json={"end_s": 9.5}).status_code, 409)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["trials"], 1)
        self.assertTrue(response.json()["matched"])
        self.assertEqual(fake.moves, [(0.2, 0.0, 0.1)])

    def test_uploaded_frame_can_search_but_cannot_replay(self):
        fake = FakeRobot()
        ref = {"prompt": "spray bottle", "object": {"areaPx": 100}, "_mask_array": object()}
        with patch.object(api, "robot", fake), patch.object(api, "reference", ref), \
             patch.object(api, "matched_search", None), patch.object(api, "matched_reference_revision", None), \
             patch.object(api, "measure_current_visual", return_value={"centerDx": 0, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.95}):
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
        with patch.object(api, "robot", FakeRobot()), \
             patch.object(api, "reference", {"datasetKey": "gazebo-demo", "demoStartS": 1.0}), \
             patch.object(api, "matched_search", object()), \
             patch.object(api, "matched_reference_revision", 11), \
             patch.object(api, "reference_revision", 11):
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

    def test_changed_orientation_invalidates_match_before_replay(self):
        fake = FakeRobot()
        ref = {"datasetKey": "tele-test", "demoStartS": 8.67, "episodeIndex": 0, "prompt": "spray bottle", "object": {"areaPx": 100}, "_mask_array": object()}
        with patch.object(api, "robot", fake), patch.object(api, "reference", ref), \
             patch.object(api, "reference_revision", 8), \
             patch.object(api, "matched_search", None), \
             patch.object(api, "matched_reference_revision", None), \
             patch.object(api, "measure_current_visual", return_value={"centerDx": 0, "centerDy": 0, "scaleRatio": 1, "lpips": 0.05, "iou": 0.95}), \
             patch("backend.robot_workflow.execute_demo_segment") as replay:
            client = TestClient(api.app)
            self.assertEqual(client.post("/api/robot/search", json={"threshold": 0.1}).status_code, 200)
            fake.joints = (3.0, 0, 0, 0, 0, 0)
            response = client.post("/api/robot/execute", json={"end_s": 9.5})
            self.assertEqual(response.status_code, 409)
            self.assertEqual(replay.call_count, 0)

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
            with patch.object(api, "DATASET_DIR", root):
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
                self.assertEqual(api.load_demo_actions(root, 0.0, 1.0, 1)[0].joints, (1.0,) * 6)
                self.assertEqual(client.get("/api/demo/info", params={"episode_index": 2}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
