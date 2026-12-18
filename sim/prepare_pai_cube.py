"""Generate the ROS Physical AI SO-101 and world for the wrist-only cube test.

Source archives from ros-physical-ai/demos and ros-physical-ai/ros2_so_arm
must be present in .model-cache/ros_pai_source. Run with ROS 2 sourced so
`xacro` is available. The generated files are local build artifacts.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".model-cache/ros_pai_source"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def prepare_cube() -> Path:
    demo = SOURCE / "demos/pai_bringup"
    arm = SOURCE / "ros2_so_arm/so_arm101_description"
    main = demo / "urdf/so_arm_gz.urdf.xacro"
    macro = arm / "urdf/so_arm101_macro.xacro"
    control = demo / "config/control/so_arm101.ros2_control.xacro"
    cameras = demo / "urdf/cameras.xacro"
    for path in (main, macro, control, cameras):
        if not path.is_file():
            raise FileNotFoundError(f"ROS Physical AI source file missing: {path}")

    with tempfile.TemporaryDirectory() as folder:
        patched = Path(folder) / "so_arm_gz.urdf.xacro"
        patched.write_text(main.read_text().replace("$(find pai_bringup)/urdf/cameras.xacro", str(cameras)))
        expanded = subprocess.run(
            ["xacro", str(patched), f"urdf_file:={macro}",
             f"ros2_control_file:={control}",
             f"simulation_controllers:={ROOT / 'sim/pai_cube/controllers.yaml'}",
             "x:=0", "y:=0", "z:=0.4"],
            check=True, capture_output=True, text=True,
        )
    robot = ET.fromstring(expanded.stdout)
    # This experiment uses the wrist stream exclusively.
    for item in list(robot):
        if ((item.tag == "link" and item.get("name") == "static_camera_link")
                or (item.tag == "joint" and item.get("name") == "static_camera_joint")
                or (item.tag == "gazebo" and item.get("reference") in {"static_camera_link", "static_camera_joint"})):
            robot.remove(item)
    for mesh in robot.iter("mesh"):
        filename = mesh.get("filename", "")
        prefix = "package://so_arm101_description/"
        if filename.startswith(prefix):
            mesh.set("filename", (arm / filename[len(prefix):]).absolute().as_uri())
    wrist_topic = robot.find("./gazebo/sensor[@name='wrist_camera']/topic")
    if wrist_topic is None:
        raise RuntimeError("Wrist camera topic missing")
    wrist_topic.text = "/so101/wrist/image_raw"
    wrist_origin = robot.find("./joint[@name='wrist_camera_joint']/origin")
    if wrist_origin is None:
        raise RuntimeError("Wrist camera mount missing")
    # Keep the published wrist-camera extrinsics. A visual fit must never
    # silently change the camera-to-gripper geometry used by the action.
    wrist_origin.set("xyz", "0.0 0.065 -0.03")
    for plugin in robot.findall("./gazebo/plugin"):
        parameters = plugin.find("parameters")
        if parameters is not None:
            parameters.text = str((ROOT / "sim/pai_cube/controllers.yaml").resolve())
    data = pl.read_parquet(ROOT / "examples/ros_pai_cube/data/chunk-000/file-000.parquet")
    row = data.filter((pl.col("episode_index") == 0) & (pl.col("timestamp") >= 3.0)).row(0, named=True)
    for name, degrees in zip(JOINTS, row["observation.state"]):
        control_joint = robot.find(f"./ros2_control/joint[@name='{name}_joint']")
        if control_joint is None:
            raise RuntimeError(f"Initial value for {name} missing")
        value = str(math.radians(float(degrees)))
        initial = control_joint.find("./param[@name='initial_position']")
        if initial is not None:
            initial.text = value
        state = control_joint.find("./state_interface[@name='position']")
        if state is None:
            raise RuntimeError(f"Position state for {name} missing")
        param = state.find("./param[@name='initial_value']")
        if param is None:
            param = ET.SubElement(state, "param", {"name": "initial_value"})
        param.text = value
    target = ROOT / "sim/generated/so_arm101_pai_cube.urdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(robot).write(target, encoding="utf-8", xml_declaration=True)
    return target


def prepare_world(cube_offset_m: float = 0.02) -> Path:
    """Keep upstream geometry, add physics, and place the small cube for episode 0.

    The published world is a template; episode 0 uses a different cube pose.
    The dataset does not ship an episode-specific world pose. This position
    is only a visual estimate and cannot validate a physical grasp.
    """
    sdf = ET.parse(ROOT / "sim/pai_cube/world.sdf").getroot()
    world = sdf.find("world")
    if world is None:
        raise RuntimeError("Upstream world is missing")
    cube_pose = world.find("./model[@name='cube_small']/pose")
    if cube_pose is None:
        raise RuntimeError("Small cube pose is missing")
    pose = [float(value) for value in (cube_pose.text or "").split()]
    if len(pose) != 6 or not all(math.isfinite(value) for value in pose):
        raise ValueError("cube_small needs a valid SDF pose with six numbers")
    pose[0] += cube_offset_m
    cube_pose.text = " ".join(f"{value:.6f}" for value in pose)
    world.insert(0, ET.Element("plugin", {
        "filename": "gz-sim-physics-system", "name": "gz::sim::systems::Physics",
    }))
    sensors = world.find("./plugin[@filename='gz-sim-sensors-system']")
    if sensors is not None:
        for child in list(sensors):
            sensors.remove(child)
        ET.SubElement(sensors, "render_engine").text = "ogre2"
    target = ROOT / ("sim/generated/pai_cube_world.sdf" if cube_offset_m else
                     "sim/generated/pai_cube_world_reference.sdf")
    target.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(sdf).write(target, encoding="utf-8", xml_declaration=True)
    return target


if __name__ == "__main__":
    print(prepare_cube())
    print(prepare_world(0.0))
    print(prepare_world())
