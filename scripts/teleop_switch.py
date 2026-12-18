"""Teleoperate two SO-101 followers alternately with one leader.

Only one follower is selected at a time; the other holds its last goal. A newly
selected follower keeps holding until the leader roughly matches its pose, closes
the remaining difference slowly and then follows.

Run from the repository root:
    .app-venv/bin/python scripts/teleop_switch.py

Keys: l = left, r = right, Tab = other arm, q = quit.
"""

from __future__ import annotations

import argparse
import os
import select
import signal
import subprocess
import sys
import termios
import time
import tty
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import ARM_PORTS, LEADER_ID, LEADER_PORT  # noqa: E402

Pose = dict[str, float]


class ArmSwitch:
    """Decides which follower gets which goal. Knows nothing about the hardware."""

    def __init__(self, goals: dict[str, Pose], selected: str, *, tolerance: float = 20.0,
                 gripper_tolerance: float = 30.0, dwell_s: float = 0.3, catch_up_speed: float = 10.0):
        self.goals = {arm: dict(goal) for arm, goal in goals.items()}
        self.tolerance = tolerance
        self.gripper_tolerance = gripper_tolerance
        self.dwell_s = dwell_s
        self.catch_up_speed = catch_up_speed
        self.select(selected)

    def select(self, arm: str) -> None:
        if arm not in self.goals:
            raise KeyError(arm)
        self.selected = arm
        self.following = False
        self.catching_up = False
        self._matched_since: float | None = None

    def mismatch(self, leader: Pose) -> Pose:
        """Joints outside the tolerance, with the distance the leader still has to move."""
        goal = self.goals[self.selected]
        return {
            joint: goal[joint] - leader[joint] for joint in goal
            if abs(goal[joint] - leader[joint])
            > (self.gripper_tolerance if joint.startswith("gripper") else self.tolerance)
        }

    def update(self, leader: Pose, now: float) -> Pose | None:
        """New goal for the selected follower, or None while it has to hold.

        Compares with the last goal, not the measured pose: a gripper closed on an
        object stops short of its goal, and that goal is what keeps the grip.
        """
        goal = self.goals[self.selected]
        if not self.following:
            if self.mismatch(leader):
                self._matched_since = None
                return None
            if self._matched_since is None:
                self._matched_since = now
            if now - self._matched_since < self.dwell_s:
                return None
            self.following = True
            self._follow_start = now
            self._offset = {joint: goal[joint] - leader[joint] for joint in goal}
            # All joints arrive together; the furthest one moves at catch_up_speed.
            self._catch_up_s = max(map(abs, self._offset.values())) / self.catch_up_speed

        # Drive the remaining difference out slowly instead of jumping to the leader.
        elapsed = now - self._follow_start
        self.catching_up = elapsed < self._catch_up_s
        fade = 1.0 - elapsed / self._catch_up_s if self.catching_up else 0.0
        new_goal = {joint: leader[joint] + fade * self._offset[joint] for joint in goal}
        self.goals[self.selected] = new_goal
        return new_goal


def status_line(switch: ArmSwitch, leader: Pose) -> str:
    if switch.following:
        return f"[{switch.selected}] " + ("closing the gap slowly" if switch.catching_up else "following the leader")
    missing = switch.mismatch(leader)
    if not missing:
        return f"[{switch.selected}] pose matches, hold still"
    parts = (f"{joint.removesuffix('.pos')} {delta:+.0f}" for joint, delta in missing.items())
    return f"[{switch.selected}] holding, move the leader: " + "  ".join(parts)


def require_free_port(port: str) -> None:
    """Two programs on one motor bus corrupt each other's packets."""
    if not Path(port).exists():
        raise SystemExit(f"{port} is missing. Is the arm connected via USB?")
    if subprocess.run(["fuser", "-s", port], check=False).returncode == 0:
        raise SystemExit(f"{port} is already in use. Is lerobot-teleoperate still running?")


def require_calibration(device) -> None:
    if not device.is_calibrated:
        raise RuntimeError(
            f"Calibration {device.calibration_fpath} is missing or does not match the motors. "
            "Start the arm once with lerobot-teleoperate and the same ID and accept the "
            "file with ENTER there."
        )


def connect_follower(robot) -> Pose:
    """Connect without sagging or jumping; returns the pose the arm now holds."""
    from backend.robots.so101.servo_setup import configure_without_torque_drop

    robot.bus.connect()
    require_calibration(robot)
    # Enabling torque drives to the stored goal, which may be from an earlier run.
    pose = robot.get_observation()
    robot.send_action(pose)
    configure_without_torque_drop(robot)
    return pose


def read_key() -> str | None:
    if select.select([sys.stdin], [], [], 0)[0]:
        return os.read(sys.stdin.fileno(), 1).decode(errors="ignore").lower()
    return None


def select_by_key(switch: ArmSwitch, key: str | None) -> None:
    other = "left" if switch.selected == "right" else "right"
    target = {"l": "left", "r": "right", "\t": other}.get(key)
    if target and target != switch.selected:
        switch.select(target)


def run(leader, robots: dict, switch: ArmSwitch, fps: int) -> None:
    shown, shown_at = "", 0.0
    while True:
        start = time.monotonic()
        key = read_key()
        if key == "q":
            return
        select_by_key(switch, key)

        pose = leader.get_action()
        goal = switch.update(pose, time.monotonic())
        if goal is not None:
            robots[switch.selected].send_action(goal)

        line = status_line(switch, pose)
        if line != shown and start - shown_at > 0.1:
            print(f"\r\033[K{line}", end="", flush=True)
            shown, shown_at = line, start
        time.sleep(max(0.0, 1 / fps - (time.monotonic() - start)))


def add_arm_arguments(parser: argparse.ArgumentParser) -> None:
    # Defaults come from .env (XLEROBOT_*_PORT / XLEROBOT_*_ID).
    parser.add_argument("--left-port", default=ARM_PORTS["left"][0])
    parser.add_argument("--left-id", default=ARM_PORTS["left"][1])
    parser.add_argument("--right-port", default=ARM_PORTS["right"][0])
    parser.add_argument("--right-id", default=ARM_PORTS["right"][1])
    parser.add_argument("--leader-port", default=LEADER_PORT)
    parser.add_argument("--leader-id", default=LEADER_ID)
    parser.add_argument("--start", choices=("left", "right"), default="right", help="Arm selected first")
    parser.add_argument("--tolerance", type=float, default=20.0, help="Pose match per joint in degrees")
    parser.add_argument("--gripper-tolerance", type=float, default=30.0, help="Gripper match (0-100 scale)")
    parser.add_argument("--catch-up-speed", type=float, default=10.0,
                        help="Degrees per second for closing the remaining difference after a match")


def check_arm_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if min(args.tolerance, args.gripper_tolerance, args.catch_up_speed, args.fps) <= 0:
        parser.error("--tolerance, --gripper-tolerance, --catch-up-speed and --fps must be positive")
    if not sys.stdin.isatty():
        parser.error("needs an interactive terminal for the keys")
    for port in (args.left_port, args.right_port, args.leader_port):
        require_free_port(port)


class TerminalClosed(Exception):
    """The terminal or SSH connection is gone, so nobody can be asked to support the arms."""


def _on_hangup(signum, frame) -> None:
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    # Later output must not fail, or it would interrupt the cleanup.
    null = os.open(os.devnull, os.O_RDWR)
    for stream in (0, 1, 2):
        os.dup2(null, stream)
    raise TerminalClosed


@contextmanager
def connected_arms(args: argparse.Namespace) -> Iterator[tuple]:
    """Yields ``(leader, robots, switch)`` with single-key input enabled.

    On exit both arms hold until the user confirms that they are supported. If the
    terminal is gone, they keep holding and only the ports are released.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
    from lerobot.teleoperators.so_leader import SOLeader, SOLeaderTeleopConfig

    leader = SOLeader(SOLeaderTeleopConfig(port=args.leader_port, id=args.leader_id, use_degrees=True))
    robots = {
        "left": SOFollower(SOFollowerRobotConfig(port=args.left_port, id=args.left_id, use_degrees=True)),
        "right": SOFollower(SOFollowerRobotConfig(port=args.right_port, id=args.right_id, use_degrees=True)),
    }
    terminal = termios.tcgetattr(sys.stdin)
    signal.signal(signal.SIGHUP, _on_hangup)
    release = True
    try:
        leader.connect(calibrate=False)
        require_calibration(leader)
        goals = {arm: connect_follower(robot) for arm, robot in robots.items()}
        switch = ArmSwitch(goals, args.start, tolerance=args.tolerance,
                           gripper_tolerance=args.gripper_tolerance, catch_up_speed=args.catch_up_speed)
        tty.setcbreak(sys.stdin)
        yield leader, robots, switch
    except KeyboardInterrupt:
        pass
    except TerminalClosed:
        release = False
    except Exception as error:
        print(f"\nError: {error}", file=sys.stderr)
        raise
    finally:
        if release:
            release = confirm_release(robots, terminal)
        for robot in robots.values():
            robot.config.disable_torque_on_disconnect = release
        for device in (*robots.values(), leader):
            if device.is_connected:
                try:
                    device.disconnect()
                except Exception as error:  # still release the other arms
                    print(f"{device}: disconnect failed: {error}", file=sys.stderr)


def confirm_release(robots: dict, terminal: list) -> bool:
    """Disconnecting switches the torque off, so a raised arm would drop."""
    try:
        termios.tcsetattr(sys.stdin, termios.TCSAFLUSH, terminal)
        if any(robot.is_connected for robot in robots.values()):
            input("\nBoth arms are still holding. Support the arms, then ENTER: motors will be switched off. ")
    except KeyboardInterrupt:
        pass
    except (TerminalClosed, EOFError, OSError, termios.error):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arm_arguments(parser)
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()
    check_arm_arguments(parser, args)

    with connected_arms(args) as (leader, robots, switch):
        print("l = links, r = rechts, Tab = wechseln, q = beenden")
        run(leader, robots, switch, args.fps)


if __name__ == "__main__":
    main()
