"""Place the Gazebo spray at its reference pose or a lateral offset.

Run after sourcing ROS 2 / Gazebo, for example:
    python3 -m sim.set_spray_offset --cm 2
    python3 -m sim.set_spray_offset --cm 0
"""

from __future__ import annotations

import argparse
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cm", type=float, default=2.0, help="Lateral offset from the reference pose in cm")
    args = parser.parse_args()
    if not -3.0 <= args.cm <= 3.0:
        parser.error("Offset muss innerhalb von ±3 cm liegen")
    request = f'name: "spray" position: {{x: 0.50 y: {args.cm / 100:.4f} z: 0.81}} orientation: {{w: 1}}'
    result = subprocess.run([
        "gz", "service", "-s", "/world/oneshot/set_pose",
        "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
        "--timeout", "10000", "--req", request,
    ], capture_output=True, text=True, check=True)
    if "data: true" not in result.stdout:
        raise RuntimeError(f"Gazebo hat die Objektpose nicht übernommen: {result.stdout} {result.stderr}")
    print(f"Spray: (0.50, {args.cm / 100:.4f}, 0.81) m")


if __name__ == "__main__":
    main()
