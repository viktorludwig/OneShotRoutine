"""Add Gazebo controls and a wrist camera to the cached LeRobot SO-101 URDF."""

from __future__ import annotations

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def prepare(source: Path, target: Path) -> None:
    # Hugging Face snapshot files are symlinks into blobs/. Keep the snapshot
    # directory so mesh paths remain relative to so101/assets/.
    source = source.expanduser().absolute()
    if not source.is_file():
        raise FileNotFoundError(f"SO-101 URDF missing: {source}")
    robot = ET.parse(source).getroot()
    for mesh in robot.iter("mesh"):
        filename = mesh.get("filename")
        if filename and not filename.startswith(("file://", "package://")):
            mesh.set("filename", (source.parent / filename).absolute().as_uri())

    ET.SubElement(robot, "link", {"name": "world"})
    base_joint = ET.SubElement(robot, "joint", {"name": "world_joint", "type": "fixed"})
    ET.SubElement(base_joint, "parent", {"link": "world"})
    ET.SubElement(base_joint, "child", {"link": "base_link"})
    ET.SubElement(base_joint, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})

    ET.SubElement(robot, "link", {"name": "wrist_camera_link"})
    camera_joint = ET.SubElement(robot, "joint", {"name": "wrist_camera_joint", "type": "fixed"})
    ET.SubElement(camera_joint, "parent", {"link": "wrist_link"})
    ET.SubElement(camera_joint, "child", {"link": "wrist_camera_link"})
    # Based on the measured wrist_link -> optical-frame transform from
    # dhruvilmahidhariya/so101_ros2. Gazebo cameras look along +X, so convert
    # the ROS optical frame (+Z forward) into a Gazebo camera-link rotation.
    ET.SubElement(camera_joint, "origin", {
        "xyz": "-0.050360 -0.045513 0.018273",
        "rpy": "1.604935 -0.017795 -1.422473",
    })
    gazebo_camera = ET.SubElement(robot, "gazebo", {"reference": "wrist_camera_link"})
    sensor = ET.SubElement(gazebo_camera, "sensor", {"name": "wrist_camera", "type": "camera"})
    for key, value in (("always_on", "1"), ("update_rate", "10"),
                       ("topic", "/so101/wrist/image_raw")):
        ET.SubElement(sensor, key).text = value
    camera = ET.SubElement(sensor, "camera")
    image = ET.SubElement(camera, "image")
    ET.SubElement(image, "width").text = "640"
    ET.SubElement(image, "height").text = "480"
    ET.SubElement(image, "format").text = "R8G8B8"
    ET.SubElement(camera, "horizontal_fov").text = "1.35"
    clip = ET.SubElement(camera, "clip")
    ET.SubElement(clip, "near").text = "0.02"
    ET.SubElement(clip, "far").text = "5"

    control = ET.SubElement(robot, "ros2_control", {"name": "GazeboSimSystem", "type": "system"})
    hardware = ET.SubElement(control, "hardware")
    ET.SubElement(hardware, "plugin").text = "gz_ros2_control/GazeboSimSystem"
    for name in JOINTS:
        joint = ET.SubElement(control, "joint", {"name": name})
        ET.SubElement(joint, "command_interface", {"name": "position"})
        state = ET.SubElement(joint, "state_interface", {"name": "position"})
        # A pitched wrist makes the calibrated camera look towards an object
        # on the tabletop instead of straight across the room.
        ET.SubElement(state, "param", {"name": "initial_value"}).text = "0.65" if name == "wrist_flex" else "0"
        ET.SubElement(joint, "state_interface", {"name": "velocity"})
    gazebo_control = ET.SubElement(robot, "gazebo")
    plugin = ET.SubElement(gazebo_control, "plugin", {
        "name": "gz_ros2_control::GazeboSimROS2ControlPlugin",
        "filename": "libgz_ros2_control-system",
    })
    ET.SubElement(plugin, "parameters").text = str((ROOT / "sim/controllers.yaml").resolve())

    target.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(robot).write(target, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--urdf", type=Path, help="Path to the official LeRobot SO-101 URDF")
    parser.add_argument("--output", type=Path, default=ROOT / "sim/generated/so101_gazebo.urdf")
    args = parser.parse_args()
    if args.urdf:
        source = args.urdf
    else:
        matches = list((ROOT / ".model-cache/huggingface/hub/datasets--lerobot--robot-urdfs")
                       .glob("snapshots/*/so101/so101_new_calib.urdf"))
        if not matches:
            parser.error("LeRobot URDF not in the cache; pass --urdf")
        source = matches[0]
    prepare(source, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
