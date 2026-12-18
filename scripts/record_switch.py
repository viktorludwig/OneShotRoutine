"""Record a LeRobot dataset with two SO-101 followers and one leader.

Works like teleop_switch.py. Frames are only recorded while a follower follows the
leader: after switching arms the recording pauses until the leader matches the pose
of the other arm, and then continues in the same episode without a gap.

Every frame holds both arms (left_* and right_*, as in LeRobot's bi_so_follower).

Run from the repository root:
    .app-venv/bin/python scripts/record_switch.py --name bottle --task "Lift the bottle"

Keys: Space = start / save episode, x = discard episode,
      l = left, r = right, Tab = other arm, q = quit.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.teleop_switch import (
    ArmSwitch,
    Pose,
    add_arm_arguments,
    check_arm_arguments,
    connected_arms,
    read_key,
    select_by_key,
    status_line,
)

from backend.config import CAMERA_LINK_PREFIX  # noqa: E402

DEFAULT_CAMERAS = tuple(f"{name}={CAMERA_LINK_PREFIX}{name}" for name in ("left", "center", "right"))


def both_arms(poses: dict[str, Pose]) -> Pose:
    return {f"{arm}_{joint}": value for arm in ("left", "right") for joint, value in poses[arm].items()}


class Recorder:
    """Episode state on top of a LeRobotDataset."""

    def __init__(self, dataset, task: str):
        self.dataset = dataset
        self.task = task
        self.active = False
        self.frames = 0

    def start(self) -> None:
        self.active = True
        self.frames = 0

    def add(self, observation: dict, action: Pose) -> None:
        from lerobot.utils.feature_utils import build_dataset_frame

        features = self.dataset.features
        self.dataset.add_frame({
            **build_dataset_frame(features, observation, prefix="observation"),
            **build_dataset_frame(features, action, prefix="action"),
            "task": self.task,
        })
        self.frames += 1

    def save(self) -> str:
        self.active = False
        if not self.frames:
            return "Empty episode, nothing saved"
        self.dataset.save_episode()
        return f"Episode {self.dataset.num_episodes - 1} saved ({self.frames / self.dataset.fps:.1f} s)"

    def discard(self) -> str:
        self.active = False
        if self.frames:
            self.dataset.clear_episode_buffer()
        return "Episode discarded"


def record_status(recorder: Recorder, switch: ArmSwitch, leader: Pose) -> str:
    if not recorder.active:
        state = "BEREIT"
    else:
        state = "AUFNAHME" if switch.following else "PAUSE"
        state += f" {recorder.frames / recorder.dataset.fps:.0f} s"
    return f"{state} | {status_line(switch, leader)}"


def run(leader, robots: dict, cameras: dict, switch: ArmSwitch, recorder: Recorder, fps: int) -> None:
    shown, shown_at = "", 0.0
    late = 0

    def message(text: str) -> None:
        print(f"\r\033[K{text}", flush=True)

    while True:
        start = time.monotonic()
        key = read_key()
        if key == "q":
            if not recorder.active:
                return
            message("Recording: press Space (save) or x (discard) first")
        elif key == " " and not recorder.active:
            recorder.start()
            late = 0
        elif recorder.active and key in (" ", "x"):
            if key == " ":
                message(recorder.save())
                if late > fps:
                    message(f"Warning: {late} ticks were late, the recording runs faster than real time")
            else:
                message(recorder.discard())
            # Saving takes a moment in which the leader may have moved.
            switch.select(switch.selected)
            continue
        select_by_key(switch, key)

        recording = recorder.active and switch.following
        if recording:
            observation = both_arms({arm: robot.get_observation() for arm, robot in robots.items()})
            observation.update({name: camera.read_latest() for name, camera in cameras.items()})

        pose = leader.get_action()
        goal = switch.update(pose, time.monotonic())
        if goal is not None:
            robots[switch.selected].send_action(goal)
        if recording:
            # The resting arm is recorded with the goal it is holding.
            recorder.add(observation, both_arms(switch.goals))

        line = record_status(recorder, switch, pose)
        if line != shown and start - shown_at > 0.1:
            print(f"\r\033[K{line}", end="", flush=True)
            shown, shown_at = line, start
        remaining = 1 / fps - (time.monotonic() - start)
        if remaining > 0:
            time.sleep(remaining)
        elif recording:
            late += 1


def make_cameras(specs: list[str], fps: int, width: int, height: int) -> dict:
    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

    cameras = {}
    for spec in specs:
        name, _, path = spec.partition("=")
        # MJPG: three uncompressed streams do not fit through the shared USB 2 hub.
        cameras[name] = OpenCVCamera(OpenCVCameraConfig(
            index_or_path=int(path) if path.isdigit() else Path(path),
            fps=fps, width=width, height=height, fourcc="MJPG"))
    return cameras


def create_dataset(args: argparse.Namespace, root: Path, joints: list[str], cameras: list[str]):
    import av
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.feature_utils import hw_to_dataset_features

    # LeRobot restores FFmpeg's own log output, which would bury the status line.
    av.logging.set_libav_level(av.logging.ERROR)
    motors = {f"{arm}_{joint}": float for arm in ("left", "right") for joint in joints}
    images = {name: (args.height, args.width, 3) for name in cameras}
    return LeRobotDataset.create(
        root.name, args.fps, root=root, robot_type="bi_so_follower",
        features={**hw_to_dataset_features(motors, "action"),
                  **hw_to_dataset_features({**motors, **images}, "observation")},
        # The Pi 5 encodes three cameras live in H.264; AV1, LeRobot's default, is too slow.
        streaming_encoding=True, encoder_queue_maxsize=2 * args.fps,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="veryfast"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Dataset name; the start time is appended")
    parser.add_argument("--task", required=True, help="Task description stored with every frame")
    parser.add_argument("--output", type=Path, default=Path.home() / ".cache/huggingface/lerobot",
                        help="Folder in which the dataset folder is created")
    parser.add_argument("--cameras", nargs="*", default=list(DEFAULT_CAMERAS), metavar="NAME=DEVICE")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    add_arm_arguments(parser)
    args = parser.parse_args()
    if any(not all(spec.partition("=")) for spec in args.cameras):
        parser.error(f"--cameras expects NAME=DEVICE, e.g. left={CAMERA_LINK_PREFIX}left")
    if not args.task.strip() or "/" in args.name:
        parser.error("--task must not be empty and --name must not contain '/'")
    check_arm_arguments(parser, args)

    root = args.output / f"{args.name}_{datetime.now():%Y%m%d_%H%M%S}"
    cameras = make_cameras(args.cameras, args.fps, args.width, args.height)
    try:
        for camera in cameras.values():
            camera.connect()
        with connected_arms(args) as (leader, robots, switch):
            dataset = create_dataset(args, root, list(switch.goals["left"]), list(cameras))
            recorder = Recorder(dataset, args.task)
            print("Space = start/save episode, x = discard, "
                  "l = left, r = right, Tab = switch, q = quit")
            try:
                run(leader, robots, cameras, switch, recorder, args.fps)
            finally:
                # Before anybody is asked about the arms, so that no episode is lost.
                if recorder.active:
                    print(f"\nAborted: running episode not saved. {recorder.discard()}")
                episodes = dataset.num_episodes
                dataset.finalize()
                if episodes:
                    print(f"\n{episodes} episode(s) in {root}")
                else:
                    shutil.rmtree(root)
                    print("\nNo episode saved.")
    finally:
        for camera in cameras.values():
            if camera.is_connected:
                camera.disconnect()


if __name__ == "__main__":
    main()
