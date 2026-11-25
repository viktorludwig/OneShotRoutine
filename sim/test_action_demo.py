"""Run the bounded pose search and relative replay against the Gazebo demo.

Run with the spray shifted 2 cm sideways from its recording position:
    .app-venv/bin/python -m sim.test_action_demo
Only the local Gazebo robot and its HTTP bridge are commanded.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from backend.app import analyze, comparison_metrics, gazebo_spray_mask
from backend.pose_search import search_pose_visual
from backend.robot_workflow import execute_demo_segment
from backend.so101_bridge import SO101Bridge


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples/gazebo_action_demo"
BRIDGE = "http://127.0.0.1:8765"


def frame() -> np.ndarray:
    with urlopen(BRIDGE + "/frame", timeout=20) as response:
        decoded = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("Gazebo-Kamerabild fehlt")
    return decoded


def main() -> None:
    capture = cv2.VideoCapture(str(DEMO / "reference_gazebo_action.mp4"))
    capture.set(cv2.CAP_PROP_POS_MSEC, 1000)
    ok, reference_frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError("Gazebo-Demovideo fehlt")
    reference = analyze(reference_frame, True, "red cylinder", gazebo_spray_mask(reference_frame),
                        None, "Gazebo-Rotmaske")
    robot = SO101Bridge()
    robot.connect("", "follower", gazebo_url=BRIDGE)
    demo_start = np.asarray(json.loads((DEMO / "recording.json").read_text())["start_joints"], dtype=float)
    current = np.asarray(robot.current_joints(), dtype=float)
    steps = max(1, math.ceil(float(np.max(np.abs(demo_start - current))) / 6))
    for step in range(1, steps + 1):
        robot.send_action(tuple(float(v) for v in current + (demo_start - current) * step / steps))
        time.sleep(0.2)
    time.sleep(0.7)
    origin = robot.end_effector_position_m()
    cv2.imwrite(str(DEMO / "shifted_2cm.png"), frame())
    samples: list[dict] = []
    stop_samples = threading.Event()
    report: dict = {}

    def measure() -> dict:
        live = frame()
        result = analyze(live, True, "red cylinder", gazebo_spray_mask(live), None, "Gazebo-Rotmaske")
        metrics = comparison_metrics(reference, result)
        print("search", metrics, flush=True)
        return metrics

    def sample_joints() -> None:
        while not stop_samples.is_set():
            try:
                with urlopen(BRIDGE + "/state", timeout=2) as response:
                    state = json.load(response)["joints_rad"]
                samples.append({"time_s": time.monotonic(),
                                "shoulder_pan_deg": math.degrees(state["shoulder_pan"]),
                                "shoulder_lift_deg": math.degrees(state["shoulder_lift"]),
                                "gripper_0_100": 100 * (state["gripper"] + 0.174533) / 1.919863})
            except Exception:
                pass
            time.sleep(0.04)

    try:
        search = search_pose_visual(origin, robot.move_to_position_m, measure, 0.12,
                                    min_iou=0.75, read_position=robot.end_effector_position_m,
                                    settle_s=1.0, seed=2)
        report["search"] = {"matched": search.matched, "measured_poses": len(search.trials),
                            "initial": search.trials[0].metrics, "best": search.best.metrics}
        if not search.matched:
            raise RuntimeError("Keine passende Pose für die Aktionsausführung gefunden")
        matched_pose = robot.end_effector_position_m()
        report["matched_pose_m"] = matched_pose
        sampler = threading.Thread(target=sample_joints, daemon=True)
        sampler.start()
        try:
            report["actions_sent"] = execute_demo_segment(robot, search, DEMO, 1.0, 3.0)
            time.sleep(0.6)
        finally:
            stop_samples.set()
            sampler.join(timeout=2)
        report["final_pose_m"] = robot.end_effector_position_m()
        report["return_error_m"] = math.dist(matched_pose, report["final_pose_m"])
        report["joint_samples"] = samples
        report["pan_span_deg"] = max(s["shoulder_pan_deg"] for s in samples) - min(s["shoulder_pan_deg"] for s in samples)
        report["gripper_span"] = max(s["gripper_0_100"] for s in samples) - min(s["gripper_0_100"] for s in samples)
        (DEMO / "test_result.json").write_text(json.dumps(report, indent=2))
        print("result", {key: report[key] for key in ("actions_sent", "return_error_m", "pan_span_deg", "gripper_span")}, flush=True)
    finally:
        stop_samples.set()
        try:
            safe = list(robot.current_joints())
            safe[5] = 9.0909
            robot.send_action(safe)
        finally:
            robot.close()


if __name__ == "__main__":
    main()
