# Simulation with Gazebo

Instead of a real follower, OneShotRoutine can drive a simulated SO-101 with a wrist camera in Gazebo Harmonic with ROS 2 Jazzy. Pose search and replay are the same code as on hardware.

The adapter expects:
- Gazebo Sim with `gz_ros2_control` and `/joint_states`,
- an active `JointTrajectoryController` for the six SO-101 joints,
- the wrist camera image bridged to ROS 2.

A local gateway (`backend/robots/so101/gazebo_gateway.py`) forwards these ROS topics to the FastAPI backend.

Two example worlds are included:

| World | Object | Segmentation |
|---|---|---|
| `sim/world.sdf` | red spray-bottle placeholder | by its red colour |
| `sim/pai_cube/world.sdf` | cube from the [ROS Physical AI demos](https://github.com/ros-physical-ai/demos), with a recorded wrist-camera episode | – |

## Installing ROS 2 and Gazebo

**Ubuntu 24.04** is the most reproducible setup. Install ROS 2 Jazzy, `ros-jazzy-ros-gz`, `ros-jazzy-gz-ros2-control` and `ros-jazzy-ros2-controllers`.

**macOS (Apple Silicon):** a [community Homebrew package for ROS 2 Jazzy](https://github.com/idesign0/homebrew-ros2) also includes Gazebo Harmonic, `ros_gz_bridge` and `gz_ros2_control`. It needs [Python 3.11 from python.org](https://www.python.org/downloads/macos/) under `/Library/Frameworks/Python.framework/Versions/3.11/`; Homebrew's Python does not replace it.

```bash
brew tap idesign0/ros2
brew tap osrf/simulation
brew install ros2-jazzy
/Library/Frameworks/Python.framework/Versions/3.11/bin/python3 -m pip install \
    empy==3.3.4 lark==1.1.1 catkin_pkg netifaces osrf-pycommon PyYAML packaging psutil \
    typeguard jinja2 lxml numpy argcomplete typing_extensions filelock
source "$(brew --prefix)/opt/ros2-jazzy/setup.zsh"
```

This is a third-party build:
- A Python 3.11 from `uv` is not enough, because Gazebo loads the framework library directly.
- If `gz sim` reports a Ruby or DYLD loading error, run `export PATH="$(brew --prefix ruby)/bin:$PATH"` before sourcing ROS.
- The [official ROS 2 route for macOS](https://docs.ros.org/en/jazzy/Installation/Alternatives/macOS-Development-Setup.html) is a source build.

## Spray bottle example

Prepare the Gazebo URDF once:

```bash
.app-venv/bin/python sim/prepare_gazebo.py
```

Then, in separate terminals, each in the project folder with ROS 2 sourced:

```bash
gz sim -r sim/world.sdf
```

On macOS, start server and GUI separately: `gz sim -r -s sim/world.sdf` and `gz sim -g`.

```bash
ros2 run ros_gz_sim create --world oneshot --file "$PWD/sim/generated/so101_gazebo.urdf" --name so101 --z 0.75
```

```bash
ros2 run robot_state_publisher robot_state_publisher sim/generated/so101_gazebo.urdf
```

```bash
ros2 run controller_manager spawner joint_state_broadcaster -c /controller_manager
ros2 run controller_manager spawner so101_controller -c /controller_manager
```

```bash
ros2 run ros_gz_bridge parameter_bridge '/so101/wrist/image_raw@sensor_msgs/msg/Image[gz.msgs.Image'
```

```bash
python3 -m backend.robots.so101.gazebo_gateway
```

On macOS, run the gateway with the ROS package's Python 3.11 (`/Library/Frameworks/Python.framework/Versions/3.11/bin/python3`).

To check that joint states, the camera image and both controllers arrive, use `ros2 topic echo /joint_states --once`, `ros2 topic echo /so101/wrist/image_raw --once` and `ros2 control list_controllers`.

**Recording the demonstration:** the dataset **Gazebo action demo** is not part of the repository. With the spray at its original position, record it once into `examples/gazebo_action_demo`:

```bash
.app-venv/bin/python -m sim.record_action_demo
```

**Running the example:**
1. Start the backend and frontend as usual.
2. Choose **Gazebo / ROS 2**, connect to the bridge (`GAZEBO_BRIDGE_URL`, default `http://127.0.0.1:8765`) and choose the dataset **Gazebo action demo**.
3. At second 1, apply the frame.
4. Click **Load reference pose**, **Search pose**, and after a match **Execute action**.

`python3 -m sim.set_spray_offset --cm 2` moves the spray in the running world; `--cm 0` moves it back.

The wrist camera mounting follows [published calibration values](https://github.com/dhruvilmahidhariya/so101_ros2) of a modified SO-101. Matching a simulated view against a real recording usually fails because the renderings differ. Use references from the same camera setup.

## Cube example with a recorded episode

The dataset **ROS PAI · cube (wrist)** uses episode 0 of [rospai_sim_arm101_place_cubes_on_tray](https://huggingface.co/datasets/francocipollone/rospai_sim_arm101_place_cubes_on_tray), only the first 13 seconds of the wrist video and its actions.

Download the dataset into `examples/ros_pai_cube` (it is not part of the repository), clone the two source projects and run the generator:

```bash
hf download francocipollone/rospai_sim_arm101_place_cubes_on_tray --repo-type dataset --local-dir examples/ros_pai_cube
git clone https://github.com/ros-physical-ai/demos .model-cache/ros_pai_source/demos
git clone https://github.com/ros-physical-ai/ros2_so_arm .model-cache/ros_pai_source/ros2_so_arm
.app-venv/bin/python -m sim.prepare_pai_cube
gz sim -r -s sim/generated/pai_cube_world.sdf
ros2 run robot_state_publisher robot_state_publisher sim/generated/so_arm101_pai_cube.urdf
ros2 run ros_gz_sim create -world pai_world -file sim/generated/so_arm101_pai_cube.urdf -name so101 -x 0 -y 0 -z 0
ros2 run controller_manager spawner joint_state_broadcaster -c /controller_manager
ros2 run controller_manager spawner so101_controller -c /controller_manager
ros2 run ros_gz_bridge parameter_bridge '/so101/wrist/image_raw@sensor_msgs/msg/Image[gz.msgs.Image'
python3 -m backend.robots.so101.gazebo_gateway --joint-suffix _joint
```

Gazebo, publisher, bridge and gateway each run in their own terminal.

**What the generator changes:** it adds the physics plugin that `gz_ros2_control` needs and turns off the expensive global illumination.

**How faithful the scene is:**
- The robot base stands at X = 0, not at the X = 0.38 m of the published launch file.
- The dataset contains no exact cube pose. The cube (25 mm) was placed at `(0.22, 0.11, 0.41)` m from the segmented wrist view at 3.0 s.
- `pai_cube_world.sdf` offsets the cube by 2 cm in X for the search test. `pai_cube_world_reference.sdf` holds the pose without the offset.

### Moving the cube

The cube pose is set in `sim/pai_cube/world.sdf`, model `cube_small`, as `<pose>x y z roll pitch yaw</pose>` in metres and radians. Regenerate the world with `.app-venv/bin/python -m sim.prepare_pai_cube` and restart Gazebo.

In the app:
- **Reset arm and cube** loads the reference pose and puts the cube back.
- **Move cube randomly** moves it 1–3 cm in X/Y and discards an old match.

A full trial is **Reset arm and cube → Move cube randomly → Search pose → Execute action**.
