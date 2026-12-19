# Configuration

All ports, URLs and device paths live in a `.env` file in the repository root. Copy [`.env.example`](../.env.example), which lists every setting with its default. Variables set in the shell take precedence, and empty values mean "use the default". Backend, robot worker, Gazebo gateway, scripts and the frontend dev server all read the same file.

The settings you need for a real arm (serial ports, wrist camera, XLeRobot calibration ids) are in the [README](../README.md#configuration). All other settings are optional:

| Variable                                      | Default                        | Purpose                                                                                                                    |
| --------------------------------------------- | ------------------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| `BACKEND_URL`                                 | `http://127.0.0.1:8000`        | Where the frontend dev server forwards `/api`; must match the uvicorn `--host`/`--port`                                    |
| `FRONTEND_HOST` / `FRONTEND_PORT`             | `127.0.0.1` / `5173`           | Frontend dev server; `0.0.0.0` makes it reachable on the network                                                           |
| `FRONTEND_ORIGINS`                            | `http://localhost:5173,…`      | Browser origins allowed to call the backend directly                                                                       |
| `LEROBOT_PYTHON`                              | auto                           | Python interpreter with LeRobot installed, used for the robot worker                                                       |
| `CAMERA_LINK_PREFIX`                          | `/dev/camera_`                 | Named udev links of the wrist cameras, e.g. `/dev/camera_right`                                                            |
| `SO101_CAMERA_WIDTH` / `SO101_CAMERA_HEIGHT`  | `640` / `480`                  | Camera resolution; must match the recording's aspect ratio                                                                 |
| `SO101_TOOL_TO_CAMERA`                        | –                              | Measured 4×4 transform from `gripper_frame_link` to the camera's optical frame (JSON); without it the gripper axis is used |
| `SO101_RELATIVE_PLACE`                        | off                            | `1`: replay the whole motion relative to the object, including the put-down                                                |
| `SO101_REPLAY_SOURCE`                         | `follower`                     | `leader`: replay the leader's poses with the sag correction instead of the follower's path plus the leader's lead          |
| `YOLOE_MODEL`                                 | `yoloe-26s-seg`                | YOLOE weights, e.g. `yoloe-26n-seg` (faster, less accurate)                                                                |
| `YOLOE_URL`                                   | –                              | Run YOLOE on a server instead of locally (`POST /predict`, text prompts only)                                              |
| `SAM2_FALLBACK`                               | `auto`                         | `auto`: SAM 2 only with a GPU (MPS/CUDA); `on`/`off` forces it                                                             |
| `HF_LEROBOT_HOME`                             | `~/.cache/huggingface/lerobot` | LeRobot recording folder                                                                                                   |
| `LEROBOT_DATASET_DIR` / `LEROBOT_DATASET_KEY` | –                              | Optional default dataset and its name in the list                                                                          |
| `LEROBOT_DATASET_ROOTS`                       | –                              | Additional dataset folders (`:`-separated)                                                                                 |
| `ACTION_PACKAGES_DIR`                         | `exports`                      | Where action packages are stored                                                                                           |
| `GAZEBO_BRIDGE_URL`                           | `http://127.0.0.1:8765`        | Gazebo gateway address; the gateway listens on its port                                                                    |

Relative paths count from the repository root.
