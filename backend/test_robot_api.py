import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import polars as pl

from backend import app as api


class FakeRobot:
    connected = True

    def __init__(self):
        self.moves = []
        self.joints = (0.0,) * 6

    def end_effector_position_m(self):
        return (0.2, 0.0, 0.1)

    def current_joints(self):
        return self.joints

    def move_to_position_m(self, position):
        self.moves.append(position)


class RobotApiTests(unittest.TestCase):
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
            def current_joints(self):
                return self.joints
            def send_action(self, joints):
                self.commands.append(joints)
                self.joints = joints

        fake = SimRobot()
        action = type("Action", (), {"observed_joints": (21.0, -14.0, 0.0, 0.0, 0.0, 7.0)})()
        with patch.object(api, "robot", fake), patch.object(api, "reference", {
                "datasetKey": "tele-test", "demoStartS": 8.67, "episodeIndex": 0}), \
             patch.object(api, "demo_metadata", return_value={"durationS": 35}), \
             patch.object(api, "load_demo_actions", return_value=[action]), \
             patch.object(api.time, "sleep"):
            response = TestClient(api.app).post("/api/robot/sim/initial-pose")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(fake.commands), 3)
        self.assertEqual(fake.joints, action.observed_joints)
        self.assertLessEqual(max(abs(v) for v in fake.commands[0]), 7)

    def test_selected_demo_reference_drives_search(self):
        fake = FakeRobot()
        ref = {"datasetKey": "tele-test", "demoStartS": 8.67, "episodeIndex": 0, "prompt": "spray bottle"}
        with patch.object(api, "robot", fake), patch.object(api, "reference", ref), \
             patch.object(api, "reference_revision", 7), \
             patch.object(api, "matched_search", None), \
             patch.object(api, "matched_reference_revision", None), \
             patch.object(api, "measure_current_distance", return_value=0.05), \
             patch("backend.robot_workflow.execute_demo_segment", return_value=25) as replay:
            client = TestClient(api.app)
            response = client.post(
                "/api/robot/search",
                json={"threshold": 0.1},
            )
            self.assertEqual(replay.call_count, 0)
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

    def test_uploaded_frame_without_demo_cannot_replay(self):
        with patch.object(api, "reference", {"prompt": "spray bottle"}):
            response = TestClient(api.app).post(
                "/api/robot/search", json={"threshold": 0.1}
            )
        self.assertEqual(response.status_code, 409)

    def test_changed_orientation_invalidates_match_before_replay(self):
        fake = FakeRobot()
        ref = {"datasetKey": "tele-test", "demoStartS": 8.67, "episodeIndex": 0, "prompt": "spray bottle"}
        with patch.object(api, "robot", fake), patch.object(api, "reference", ref), \
             patch.object(api, "reference_revision", 8), \
             patch.object(api, "matched_search", None), \
             patch.object(api, "matched_reference_revision", None), \
             patch.object(api, "measure_current_distance", return_value=0.05), \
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
