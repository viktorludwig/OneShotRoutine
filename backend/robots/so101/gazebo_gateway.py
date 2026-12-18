"""Local ROS 2 gateway for a Gazebo SO-101 with a joint trajectory controller.

Run with the Python interpreter from a sourced ROS 2 installation. The main
FastAPI app and LeRobot worker communicate with it over loopback HTTP.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from backend.config import GAZEBO_BRIDGE_PORT


JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
JOINT_LIMITS = ((-1.91986, 1.91986), (-1.74533, 1.74533), (-1.69, 1.69),
                (-1.65806, 1.65806), (-2.74385, 2.84121), (-0.174533, 1.74533))
PAI_WORLD = Path(__file__).resolve().parents[3] / "sim/generated/pai_cube_world.sdf"


def set_cube_pose(world_path: Path = PAI_WORLD, *, offset_x_m: float = 0.0,
                  offset_y_m: float = 0.0) -> tuple[float, float, float]:
    """Place the cube relative to the generated world's fixed starting pose."""
    root = ET.parse(world_path).getroot()
    world = root.find("world")
    cube = world.find("./model[@name='cube_small']/pose") if world is not None else None
    if world is None or cube is None:
        raise RuntimeError("cube_small is missing in the Gazebo world")
    pose = [float(value) for value in (cube.text or "").split()]
    if len(pose) != 6 or not all(math.isfinite(value) for value in pose):
        raise RuntimeError("Invalid cube pose in the Gazebo world")
    if not all(math.isfinite(v) and abs(v) <= 0.03 for v in (offset_x_m, offset_y_m)):
        raise ValueError("Cube offset must be within 3 cm")
    x, y, z, roll, pitch, yaw = pose
    x += offset_x_m
    y += offset_y_m
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    request = (f'name: "cube_small" position {{ x: {x} y: {y} z: {z} }} '
               f'orientation {{ x: {qx} y: {qy} z: {qz} w: {qw} }}')
    env = os.environ.copy()
    env["PATH"] = "/opt/homebrew/opt/ruby/bin:" + env.get("PATH", "")
    gz = shutil.which("gz", path=env["PATH"])
    if gz is None:
        raise RuntimeError("Gazebo command gz is missing")
    result = subprocess.run([gz, "service", "-s", f"/world/{world.get('name')}/set_pose",
                             "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
                             "--timeout", "10000", "--req", request],
                            capture_output=True, text=True, timeout=25, env=env)
    if result.returncode != 0 or "data: true" not in result.stdout:
        raise RuntimeError(f"Gazebo could not move the cube: {result.stderr or result.stdout}")
    return x, y, z


def reset_cube_pose(world_path: Path = PAI_WORLD) -> None:
    """Reset only the cube, using the pose in the generated test world."""
    set_cube_pose(world_path)


def randomize_cube_pose(world_path: Path = PAI_WORLD) -> dict[str, float]:
    """Move the cube 1–3 cm in a random direction on the table."""
    radius = random.uniform(0.01, 0.03)
    angle = random.uniform(0, 2 * math.pi)
    dx, dy = radius * math.cos(angle), radius * math.sin(angle)
    x, y, z = set_cube_pose(world_path, offset_x_m=dx, offset_y_m=dy)
    return {"xM": x, "yM": y, "zM": z, "offsetXCm": dx * 100, "offsetYCm": dy * 100}


def image_to_ppm(message) -> bytes:
    """Convert a ROS Image to a PPM image without OpenCV in the ROS environment."""
    width, height, step = message.width, message.height, message.step
    if not 0 < width <= 4096 or not 0 < height <= 4096:
        raise ValueError("Invalid Gazebo image size")
    encoding = message.encoding.lower()
    if encoding not in {"rgb8", "bgr8", "rgba8", "bgra8"}:
        raise ValueError(f"Gazebo image format {encoding} is not supported")
    channels = 4 if "a8" in encoding else 3
    if step < width * channels or len(message.data) < step * height:
        raise ValueError("Gazebo image data is incomplete")
    pixels = np.frombuffer(message.data, dtype=np.uint8, count=step * height)
    pixels = pixels.reshape(height, step)[:, :width * channels].reshape(height, width, channels)
    rgb = pixels[:, :, [2, 1, 0] if encoding.startswith("bgr") else [0, 1, 2]]
    return f"P6\n{width} {height}\n255\n".encode() + rgb.tobytes()


class GatewayState:
    def __init__(self, node, image_topic: str, joints_topic: str, command_topic: str,
                 joint_suffix: str = "") -> None:
        from sensor_msgs.msg import Image, JointState
        from trajectory_msgs.msg import JointTrajectory

        self.lock = threading.Lock()
        self.joint_suffix = joint_suffix
        self.joints: dict[str, float] | None = None
        self.joints_time = 0.0
        self.frame: bytes | None = None
        self.frame_time = 0.0
        self.image_error: str | None = None
        self.publisher = node.create_publisher(JointTrajectory, command_topic, 10)
        self.trajectory_type = JointTrajectory
        node.create_subscription(JointState, joints_topic, self.on_joints, 10)
        node.create_subscription(Image, image_topic, self.on_image, 2)

    def on_joints(self, message) -> None:
        by_name = {name.removesuffix(self.joint_suffix) if self.joint_suffix else name: value
                   for name, value in zip(message.name, message.position)}
        if not all(name in by_name and math.isfinite(by_name[name]) for name in JOINT_NAMES):
            return
        with self.lock:
            self.joints = {name: float(by_name[name]) for name in JOINT_NAMES}
            self.joints_time = time.monotonic()

    def on_image(self, message) -> None:
        try:
            frame = image_to_ppm(message)
        except ValueError as exc:
            with self.lock:
                self.image_error = str(exc)
            return
        with self.lock:
            self.frame = frame
            self.frame_time = time.monotonic()
            self.image_error = None

    def command(self, joints: dict[str, float]) -> None:
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectoryPoint

        if set(joints) != set(JOINT_NAMES):
            raise ValueError("All six SO-101 joints must be given")
        values = [float(joints[name]) for name in JOINT_NAMES]
        if any(not math.isfinite(value) or not lower <= value <= upper
               for value, (lower, upper) in zip(values, JOINT_LIMITS)):
            raise ValueError("Joint target is outside the SO-101 URDF limits")
        with self.lock:
            if self.joints is None or time.monotonic() - self.joints_time > 2:
                raise RuntimeError("Gazebo joint state is missing or stale")
        if self.publisher.get_subscription_count() == 0:
            raise RuntimeError("No JointTrajectory controller listens on the command topic")
        trajectory = self.trajectory_type()
        trajectory.joint_names = [name + self.joint_suffix for name in JOINT_NAMES]
        point = JointTrajectoryPoint()
        point.positions = values
        point.time_from_start = Duration(sec=0, nanosec=150_000_000)
        trajectory.points = [point]
        self.publisher.publish(trajectory)


def make_handler(state: GatewayState):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, code: int, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def error(self, code: int, message: str) -> None:
            self.respond(code, json.dumps({"error": message}).encode())

        def do_GET(self) -> None:
            with state.lock:
                if self.path == "/state":
                    if state.joints is None or time.monotonic() - state.joints_time > 2:
                        return self.error(503, "Gazebo joint state is missing or stale")
                    return self.respond(200, json.dumps({"joints_rad": state.joints}).encode())
                if self.path == "/frame":
                    if state.frame is None or time.monotonic() - state.frame_time > 2:
                        return self.error(503, state.image_error or "Gazebo camera image is missing or stale")
                    return self.respond(200, state.frame, "image/x-portable-pixmap")
            self.error(404, "Unknown path")

        def do_POST(self) -> None:
            if self.path == "/reset-cube":
                try:
                    reset_cube_pose()
                    return self.respond(200, b'{"ok":true}')
                except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, ET.ParseError) as exc:
                    return self.error(422, str(exc))
            if self.path == "/randomize-cube":
                try:
                    result = randomize_cube_pose()
                    return self.respond(200, json.dumps(result).encode())
                except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, ET.ParseError) as exc:
                    return self.error(422, str(exc))
            if self.path != "/command":
                return self.error(404, "Unknown path")
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Invalid command size")
                payload = json.loads(self.rfile.read(size))
                state.command(payload["joints_rad"])
                self.respond(200, b'{"ok":true}')
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                self.error(422, str(exc))

    return Handler


def main() -> None:
    import rclpy

    parser = argparse.ArgumentParser()
    parser.add_argument("--image-topic", default="/so101/wrist/image_raw")
    parser.add_argument("--joints-topic", default="/joint_states")
    parser.add_argument("--command-topic", default="/so101_controller/joint_trajectory")
    parser.add_argument("--port", type=int, default=GAZEBO_BRIDGE_PORT, help="Default: port of GAZEBO_BRIDGE_URL")
    parser.add_argument("--joint-suffix", default="")
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("oneshot_gazebo_gateway")
    state = GatewayState(node, args.image_topic, args.joints_topic, args.command_topic,
                         args.joint_suffix)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        rclpy.spin(node)
    finally:
        server.shutdown()
        server.server_close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
