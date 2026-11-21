"""Local ROS 2 gateway for a Gazebo SO-101 with a joint trajectory controller.

Run with the Python interpreter from a sourced ROS 2 installation. The main
FastAPI app and LeRobot worker communicate with it over loopback HTTP.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np


JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
JOINT_LIMITS = ((-1.91986, 1.91986), (-1.74533, 1.74533), (-1.69, 1.69),
                (-1.65806, 1.65806), (-2.74385, 2.84121), (-0.174533, 1.74533))


def image_to_ppm(message) -> bytes:
    """Convert a ROS Image to a PPM image without OpenCV in the ROS environment."""
    width, height, step = message.width, message.height, message.step
    if not 0 < width <= 4096 or not 0 < height <= 4096:
        raise ValueError("Ungültige Gazebo-Bildgröße")
    encoding = message.encoding.lower()
    if encoding not in {"rgb8", "bgr8", "rgba8", "bgra8"}:
        raise ValueError(f"Gazebo-Bildformat {encoding} wird nicht unterstützt")
    channels = 4 if "a8" in encoding else 3
    if step < width * channels or len(message.data) < step * height:
        raise ValueError("Gazebo-Bilddaten sind unvollständig")
    pixels = np.frombuffer(message.data, dtype=np.uint8, count=step * height)
    pixels = pixels.reshape(height, step)[:, :width * channels].reshape(height, width, channels)
    rgb = pixels[:, :, [2, 1, 0] if encoding.startswith("bgr") else [0, 1, 2]]
    return f"P6\n{width} {height}\n255\n".encode() + rgb.tobytes()


class GatewayState:
    def __init__(self, node, image_topic: str, joints_topic: str, command_topic: str) -> None:
        from sensor_msgs.msg import Image, JointState
        from trajectory_msgs.msg import JointTrajectory

        self.lock = threading.Lock()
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
        by_name = dict(zip(message.name, message.position))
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
            raise ValueError("Alle sechs SO-101-Gelenke müssen angegeben werden")
        values = [float(joints[name]) for name in JOINT_NAMES]
        if any(not math.isfinite(value) or not lower <= value <= upper
               for value, (lower, upper) in zip(values, JOINT_LIMITS)):
            raise ValueError("Gelenkziel liegt außerhalb der SO-101-URDF-Grenzen")
        with self.lock:
            if self.joints is None or time.monotonic() - self.joints_time > 2:
                raise RuntimeError("Gazebo-Gelenkzustand fehlt oder ist veraltet")
        if self.publisher.get_subscription_count() == 0:
            raise RuntimeError("Kein JointTrajectory-Controller hört auf dem Befehlsthema")
        trajectory = self.trajectory_type()
        trajectory.joint_names = list(JOINT_NAMES)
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
                        return self.error(503, "Gazebo-Gelenkzustand fehlt oder ist veraltet")
                    return self.respond(200, json.dumps({"joints_rad": state.joints}).encode())
                if self.path == "/frame":
                    if state.frame is None or time.monotonic() - state.frame_time > 2:
                        return self.error(503, state.image_error or "Gazebo-Kamerabild fehlt oder ist veraltet")
                    return self.respond(200, state.frame, "image/x-portable-pixmap")
            self.error(404, "Unbekannter Pfad")

        def do_POST(self) -> None:
            if self.path != "/command":
                return self.error(404, "Unbekannter Pfad")
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 4096:
                    raise ValueError("Ungültige Befehlsgröße")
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
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("oneshot_gazebo_gateway")
    state = GatewayState(node, args.image_topic, args.joints_topic, args.command_topic)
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
