"""Log a stationary SO-101 follower without running teleoperation or pose search.

Run with the LeRobot Python environment while the arm is supported. Connecting
briefly disables torque during configuration; disconnecting disables it again.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig


MOTORS = ("shoulder_lift", "elbow_flex", "wrist_flex")
REGISTERS = (
    "Goal_Position",
    "Present_Position",
    "Present_Voltage",
    "Present_Current",
    "Present_Load",
    "Present_Temperature",
    "Torque_Enable",
    "Status",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Follower USB port, e.g. /dev/tty.usbmodem...")
    parser.add_argument("--id", default="follower", help="LeRobot calibration ID")
    parser.add_argument("--duration", type=float, default=15.0, help="Measurement time in seconds")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between samples")
    parser.add_argument("--output", type=Path, default=Path(".runtime/so101-hold-diagnostic.jsonl"))
    args = parser.parse_args()
    if args.duration <= 0 or args.interval <= 0:
        parser.error("--duration and --interval must be positive")

    robot = SOFollower(SOFollowerRobotConfig(port=args.port, id=args.id, use_degrees=True))
    try:
        robot.connect(calibrate=False)
        if not robot.is_calibrated:
            raise RuntimeError(f"Calibration for ID {args.id!r} is missing or does not match the motors")

        # Hold the encoder pose already occupied by the arm. No trajectory or
        # reference pose is sent. This also makes the commanded position explicit.
        initial = robot.get_observation()
        robot.send_action({f"{name}.pos": initial[f"{name}.pos"] for name in robot.bus.motors})

        args.output.parent.mkdir(parents=True, exist_ok=True)
        print(f"Logging {args.duration:g} s to {args.output}. Keep the arm supported.", flush=True)
        with args.output.open("w", encoding="utf-8") as stream:
            start = time.monotonic()
            next_sample = start
            while True:
                now = time.monotonic()
                if now - start > args.duration:
                    break
                readings = {
                    register: robot.bus.sync_read(register, MOTORS, normalize=register not in
                                                  {"Present_Voltage", "Present_Current", "Present_Load",
                                                   "Present_Temperature", "Torque_Enable", "Status"})
                    for register in REGISTERS
                }
                row = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_s": round(now - start, 3),
                    "motors": {
                        motor: {register: readings[register][motor] for register in REGISTERS}
                        for motor in MOTORS
                    },
                }
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(
                    f"{row['elapsed_s']:5.1f}s " + " | ".join(
                        f"{motor}: goal={readings['Goal_Position'][motor]:.1f}° "
                        f"actual={readings['Present_Position'][motor]:.1f}° "
                        f"Vraw={readings['Present_Voltage'][motor]} "
                        f"Iraw={readings['Present_Current'][motor]} "
                        f"load={readings['Present_Load'][motor]} "
                        f"temp={readings['Present_Temperature'][motor]} "
                        f"torque={readings['Torque_Enable'][motor]} "
                        f"status={readings['Status'][motor]}"
                        for motor in MOTORS
                    ),
                    flush=True,
                )
                next_sample += args.interval
                time.sleep(max(0.0, next_sample - time.monotonic()))
    finally:
        if robot.is_connected:
            robot.disconnect()


if __name__ == "__main__":
    main()
