"""Record a small, reversible SO-101 Gazebo action and its wrist video.

Run after Gazebo, the ROS image bridge and gazebo_ros_gateway are ready:
    .app-venv/bin/python -m sim.record_action_demo
The scene should have the spray at its original (unshifted) position.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import polars as pl

from backend.config import GAZEBO_BRIDGE_URL
from backend.robots.so101.bridge import SO101Bridge

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "examples/gazebo_action_demo"
BRIDGE = GAZEBO_BRIDGE_URL


def target_at(start: np.ndarray, seconds: float) -> np.ndarray:
    """A gentle joint-space arc with one gripper cycle; returns to start."""
    peak = start.copy()
    peak[:5] += (2.0, 1.0, 0.0, -1.0, 0.0)
    peak[5] = min(40.0, start[5] + 30.0)
    if seconds <= 1.0:
        return start.copy()
    if seconds <= 1.6:
        fraction = (seconds - 1.0) / 0.6
        return start + fraction * (peak - start)
    if seconds <= 2.2:
        return peak.copy()
    fraction = min(1.0, (seconds - 2.2) / 0.8)
    return peak + fraction * (start - peak)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data_dir = OUTPUT / "data/chunk-000"
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_video = OUTPUT / "reference_raw.avi"
    video = OUTPUT / "reference_gazebo_action.mp4"
    robot = SO101Bridge()
    robot.connect("", "follower", gazebo_url=BRIDGE)
    start = np.asarray(robot.current_joints(), dtype=float)
    expected_start = np.array([0.0, 0.0, 0.0, np.degrees(0.65), 0.0])
    if np.max(np.abs(start[:5] - expected_start)) > 3:
        robot.close()
        raise RuntimeError("Move the Gazebo arm to neutral before recording")
    writer = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    if not writer.isOpened():
        robot.close()
        raise RuntimeError("Could not open the Gazebo VideoWriter")
    actions: list[list[float]] = []
    observations: list[list[float]] = []
    frame_at_1s: np.ndarray | None = None
    started = time.monotonic()
    try:
        for index in range(31):
            timestamp = index / 10
            goal = target_at(start, timestamp)
            robot.send_action(tuple(float(v) for v in goal))
            with urlopen(BRIDGE + "/frame", timeout=10) as response:
                frame = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (480, 640):
                raise RuntimeError("Gazebo camera image missing during recording")
            writer.write(frame)
            if index == 10:
                frame_at_1s = frame.copy()
            actions.append([float(v) for v in goal])
            observations.append([float(v) for v in robot.current_joints()])
            time.sleep(max(0, started + (index + 1) / 10 - time.monotonic()))
    finally:
        writer.release()
        try:
            robot.send_action(tuple(float(v) for v in start))
        finally:
            robot.close()
    if frame_at_1s is None:
        raise RuntimeError("Reference frame missing")
    cv2.imwrite(str(OUTPUT / "reference_frame_1s.png"), frame_at_1s)
    pl.DataFrame({
        "episode_index": [0] * len(actions),
        "timestamp": [index / 10 for index in range(len(actions))],
        "action": actions,
        "observation.state": observations,
    }).write_parquet(data_dir / "file-000.parquet")
    meta_dir = OUTPUT / "meta/episodes/chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "meta/info.json").write_text(json.dumps({
        "fps": 10, "total_episodes": 1, "video_path": "reference_gazebo_action.mp4",
    }, indent=2))
    pl.DataFrame({
        "episode_index": [0], "length": [len(actions)],
        "videos/observation.images.wrist/chunk_index": [0],
        "videos/observation.images.wrist/file_index": [0],
        "videos/observation.images.wrist/from_timestamp": [0.0],
        "videos/observation.images.wrist/to_timestamp": [len(actions) / 10],
    }).write_parquet(meta_dir / "file-000.parquet")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_video),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)],
                   check=True)
    raw_video.unlink()
    (OUTPUT / "recording.json").write_text(json.dumps({
        "reference_time_s": 1.0,
        "end_time_s": 3.0,
        "fps": 10,
        "start_joints": [float(v) for v in start],
        "peak_joint_delta": [2, 1, 0, -1, 0],
        "peak_gripper": float(min(40.0, start[5] + 30.0)),
    }, indent=2))
    print(video)


if __name__ == "__main__":
    main()
