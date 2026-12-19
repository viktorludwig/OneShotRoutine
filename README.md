<div align="center">

# 🎯 OneShotRoutine

**Teach a robot arm a task once. It finds the object again with its wrist camera and repeats the motion from there.**

![Robot: SO-101](https://img.shields.io/badge/robot-SO--101%20%7C%20XLeRobot-orange)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/frontend-React%2019-61DAFB?logo=react&logoColor=black)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

</div>

OneShotRoutine turns a single [LeRobot](https://github.com/huggingface/lerobot) teleoperation recording into a reusable skill. You pick one frame of the demonstration that shows the object. Later, with the object somewhere else, the arm searches with its wrist camera until it sees the object the way it did in that frame. Then it replays the recorded motion relative to where it found it.

It needs no training run, no 3D model of the object and no camera calibration. It runs on a Raspberry Pi 5.

```mermaid
flowchart LR
    A[One demonstration<br/>LeRobot dataset] --> B[Pick the reference frame<br/>and mark the object]
    B --> C[Action package<br/>~100 KB]
    C --> D[Visual pose search<br/>wrist camera]
    D --> E[Relative replay<br/>IK-planned, collision-checked]
```

## Features

🎯 **One-shot**: a single demonstration is the whole training set.

🏷️ **Open-vocabulary object selection**: describe the object in words, or draw a box around it when words fail (transparent lids, unusual parts). From then on, [YOLOE](https://docs.ultralytics.com/models/yoloe/) finds it by its appearance (a visual embedding), not by the text.

👁️ **Visual pose search**: visual servoing with a staged search that compares the live view with the reference frame. It uses mask position, size, outline shape, image rotation, overlap (IoU) and perceptual similarity (LPIPS).

🔁 **Relative replay**: the motion is re-planned with inverse kinematics around the pose where the object was found. Every step is checked for joint limits, joint jumps and self-collisions before the first command is sent.

📦 **Portable action packages**: export one action with its reference frame and search limits as a small folder. Search and replay need neither the video nor the dataset.

🦾 **Two-arm support** for [XLeRobot](https://github.com/Vector-Wangel/XLeRobot): it detects which arms move in a recording and searches with the right wrist camera.

🌐 **Browser UI**: UI to export Routines from recordings and for debugging

🧪 **Gazebo mode**: a simulated SO-101 with a wrist camera for testing without hardware.

📊 **Diagnostics**: every joint command, measurement and search decision goes to a JSON Lines log.

## Hardware

|                | Tested with                                                                                               |
| -------------- | --------------------------------------------------------------------------------------------------------- |
| Arm            | [SO-101](https://github.com/TheRobotStudio/SO-ARM100) follower (single arm) or XLeRobot (two SO-101 arms) |
| Camera         | USB wrist camera on the gripper, 640×480                                                                  |
| Computer       | Raspberry Pi 5 (4 GB, CPU only), macOS on Apple Silicon                                                   |
| Demonstrations | LeRobot datasets recorded with a leader arm                                                               |

A GPU is not required. On the Raspberry Pi, a YOLOE frame takes about 1.3 s. YOLOE can optionally run on another machine (see [`YOLOE_URL`](docs/configuration.md)).

## Quick start

Requirements: Python 3.10+, Node.js 20+, and a calibrated SO-101 follower if you want to move a real arm.

```bash
git clone https://github.com/viktorludwig/OneShotRoutine.git
cd OneShotRoutine

# Settings: ports, URLs and device paths
cp .env.example .env

# Backend
python3 -m venv .app-venv
source .app-venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 5
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open <http://127.0.0.1:5173>.

The robot itself is driven by a separate worker process that needs LeRobot with the Feetech and kinematics extras:

```bash
pip install 'lerobot[feetech,placo-dep]>=0.7'
```

Install it into `.app-venv`, or into a separate environment that you point to with `LEROBOT_PYTHON`.

> [!NOTE]
> Model weights are downloaded on first use into `.model-cache/`:
>
> | Model            | Size              |
> | ---------------- | ----------------- |
> | YOLOE 26s        | ~30 MB            |
> | Text encoder     | ~242 MB           |
> | LPIPS SqueezeNet | small             |
> | SAM 2.1 Tiny     | ~149 MB, optional |
>
> The SO-101 URDF comes from [`lerobot/robot-urdfs`](https://huggingface.co/datasets/lerobot/robot-urdfs).

Platform-specific notes for the Raspberry Pi, macOS and remote access are in [docs/installation.md](docs/installation.md).

## Usage

### 1. Record a demonstration

Record a task with LeRobot as usual, for example lifting a bottle or opening a lid ([commands](docs/recording.md)). Datasets in LeRobot's recording folder (`HF_LEROBOT_HOME`, default `~/.cache/huggingface/lerobot`) appear in the app automatically.

### 2. Choose the reference frame and the object

In the **Training frame** card:

1. Choose **Raw dataset**, then the recording and the episode, and click **Load demo video**.
2. Scrub to a moment shortly before the arm acts on the object. The object should be clearly visible in the wrist camera there.
3. Enter a short English description in **Text description** (e.g. `white coffee grinder`) and click **Apply object**. If YOLOE cannot find it by name, switch to **Bounding box**, click **Draw bounding box**, drag a box around the object and click **Use this box**.

Check the mask overlay. The search compares everything against this mask.

### 3. Export an action package (recommended)

Click **Export as action package …**. The dialog plays the episode, marks the reference frame and the action end on a timeline, and lets you set:

- the end of the action (**End action here**),
- the search limits (IoU, LPIPS, size error, search radius, roll),
- **What the arm follows**: **Object held from** and **At the fixed place from** for pick-and-place tasks,
- the package name.

Packages are written to `exports/<name>` and appear under **Action package**. See [docs/action-packages.md](docs/action-packages.md) for the format and the command-line exporter.

### 4. Search and execute

1. Load the package under **Action package** and click **Load package**. The app connects the arms that move in the recording and opens the searching arm's wrist camera.
2. Click **Load reference pose**. The arm drives to the joint pose of the reference frame.
3. Place or move the object, then click **Search pose**. The **Search criteria** card shows each measurement against its limit.
4. When the search has found the view, click **Execute action**.

**Stop** interrupts any motion after the current step.

## How it works

YOLOE segments the object in the live wrist-camera view and compares it with the reference frame: position, size, outline, rotation and perceptual similarity. A staged search moves the arm until the view matches, then the recorded motion is re-planned with inverse kinematics relative to the found pose and checked before the first command. Details, design decisions and the measurements behind the defaults are in [docs/how-it-works.md](docs/how-it-works.md).

## Configuration

All ports, URLs and device paths live in a `.env` file in the repository root. Copy [`.env.example`](.env.example), which lists every setting with its default. Variables set in the shell take precedence, and empty values mean "use the default". Backend, robot worker, Gazebo gateway, scripts and the frontend dev server all read the same file.

The web app starts without any setting. To move a real arm, set the values that depend on your hardware; everything else is optional.

### Required for a real arm

| Variable                                              | Default                                                | Purpose                                                                                                    |
| ----------------------------------------------------- | ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| `SO101_FOLLOWER_PORT`                                 | last used                                              | Serial port of a single SO-101 follower. Needed on the first connect unless you enter the port in the app  |
| `SO101_CAMERA_INDEX` / `SO101_CAMERA_DEVICE`          | `0` / –                                                | OpenCV index or camera link name of the wrist camera; set one of them if the wrist camera is not index `0` |
| `XLEROBOT_LEFT_PORT` / `_RIGHT_PORT` / `_LEADER_PORT` | `/dev/arm_left` / `/dev/arm_right` / `/dev/arm_leader` | XLeRobot only: device links of the arms, if yours differ                                                   |
| `XLEROBOT_LEFT_ID` / `_RIGHT_ID` / `_LEADER_ID`       | `follower_left` / `follower` / `leader`                | XLeRobot only: LeRobot calibration ids; must match your calibration                                        |

In Gazebo mode none of these are needed.

### Optional

All other settings (web app addresses, camera resolution, replay mode, YOLOE model and server, dataset folders and more) have working defaults. They are listed in [docs/configuration.md](docs/configuration.md).

## Simulation

OneShotRoutine can drive a simulated SO-101 with a wrist camera in Gazebo Harmonic with ROS 2 Jazzy, using the same search and replay code as on hardware. Setup for Ubuntu and macOS and the example worlds are described in [docs/simulation.md](docs/simulation.md).

## Project structure

```text
backend/
  app.py            FastAPI application
  api/              HTTP endpoints (camera, reference, demos, robot, search, execute, status)
  vision/           camera, YOLOE / SAM 2, image analysis and comparison
  search/           staged search, visual servoing, measurements
  demos/            LeRobot datasets, action packages, exporter
  robots/so101/     SO-101 worker process: hardware, Cartesian motion, replay planning, Gazebo
  tests/            unit tests
frontend/           React + Vite user interface
scripts/            teleoperation and recording for two arms, calibration conversion
sim/                Gazebo worlds and generators
docs/               installation, recording, internals, experiment log, action packages, simulation
```

The robot runs in its own process (`robots/so101/worker.py`), started by `bridge.py` with the LeRobot interpreter. That way the app and LeRobot may use different Python environments.

## Development

```bash
# Backend tests
.app-venv/bin/python -m unittest discover -s backend/tests -t .

# Frontend type check and production build
cd frontend && npm run build
```

Run the backend without `--reload` while a real arm is connected. A reload restarts the robot worker and releases the motor torque.

Motion and search diagnostics are written to `.runtime/motion-diagnostics.jsonl` and served at `/api/robot/diagnostics`.

## Safety

> [!WARNING]
> This software moves a physical robot arm.
>
> - Keep the workspace clear and a hand near the power switch.
> - **Stop** ends any motion after its current step. A motion also stops when a servo nears its own overload or temperature limit.
> - The collision check covers the arm's own links only. It does not know the table, the object or other arms.
> - Restarting the backend or disconnecting releases the motor torque: hold the arm, or it will drop.
> - `npm run dev:lan` (or `FRONTEND_HOST=0.0.0.0`) lets anyone on your network open the UI and move the robot. Use it only on a trusted network.

## Limitations

- **Robot:** the SO-101 has five joints. A purely horizontal orbit around the object is not possible while the object stays at its place in the image.
- **Speed:** on a Raspberry Pi a measurement takes several seconds, so a search takes one to a few minutes.
- **LPIPS:** sensitive to lighting and background changes. Adjust its limit per task.
- **Objects at the image edge:** the size estimate is less accurate when the object is cut off by the edge.

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Bug reports with a short description and the relevant lines from `.runtime/motion-diagnostics.jsonl` help most.

## Acknowledgements

- [LeRobot](https://github.com/huggingface/lerobot): datasets, the SO-101 driver and kinematics
- [Ultralytics YOLOE](https://docs.ultralytics.com/models/yoloe/): open-vocabulary and visual-prompt segmentation
- [SAM 2](https://github.com/facebookresearch/sam2): mask tracking
- [LPIPS](https://github.com/richzhang/PerceptualSimilarity): perceptual similarity
- [SO-ARM100 / SO-101](https://github.com/TheRobotStudio/SO-ARM100) and [XLeRobot](https://github.com/Vector-Wangel/XLeRobot): hardware
- [ROS Physical AI demos](https://github.com/ros-physical-ai/demos) and [so101_ros2](https://github.com/dhruvilmahidhariya/so101_ros2): simulation assets and camera mounting
