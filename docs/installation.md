# Installation

The [quick start](../README.md#quick-start) covers a standard Linux or macOS machine. This page collects the platform-specific details.

- [Raspberry Pi 5](#raspberry-pi-5)
- [macOS (Apple Silicon)](#macos-apple-silicon)
- [Robot worker environment](#robot-worker-environment)
- [Access from another computer](#access-from-another-computer)
- [Running YOLOE on a server](#running-yoloe-on-a-server)
- [Model downloads](#model-downloads)

## Raspberry Pi 5

Tested on 64-bit Raspberry Pi OS (Debian 13 "Trixie") with Python 3.13 and 4 GB RAM.

A plain `pip install -r backend/requirements.txt` fails while building `sam2` with `[Errno 28] No space left on device`, even with plenty of space on the SD card. There are two reasons:

- `/tmp` is a RAM-backed `tmpfs` (2 GB on a 4 GB Pi). pip builds `sam2` from source in a temporary environment there.
- `sam2` requires `torch>=2.5.1` at build time. For Linux/aarch64, PyPI serves the CUDA build of PyTorch with several GB of NVIDIA libraries that are useless without an NVIDIA GPU.

The fix is three steps: install the CPU build of PyTorch first, build `sam2` without build isolation against it, and keep temporary files on the SD card:

```bash
python3 -m venv .app-venv
source .app-venv/bin/activate
mkdir -p ~/tmp
export TMPDIR=$HOME/tmp
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install setuptools wheel
pip install --no-build-isolation 'sam2>=1.1,<2'
pip install -r backend/requirements.txt
pip install 'lerobot[feetech,placo-dep]>=0.7' 'opencv-python==4.13.0.92'
PIP_CONFIG_FILE=/dev/null pip install --no-deps --force-reinstall --no-cache-dir 'lpips==0.1.4'
```

Notes on these steps:

- **`TMPDIR`** applies to the current terminal only.
- **PyTorch:** `torch` and `torchvision` already satisfy `requirements.txt`, so pip keeps the CPU build.
- **One environment:** on the Pi, LeRobot runs in the same `.app-venv` as the app. LeRobot 0.7 pins `numpy<2.3`, which is fine under Python 3.13.
- **OpenCV:** Ultralytics depends on `opencv-python`, LeRobot on `opencv-python-headless`. Both install the same `cv2` module, so `opencv-python` is pinned to the version LeRobot requires for `opencv-python-headless`.
- **LPIPS:** Raspberry Pi OS adds [piwheels](https://www.piwheels.org) as an extra package index in `/etc/pip.conf`. Its `lpips` wheel lacks the model weights, and the first comparison then fails with `FileNotFoundError: …/lpips/weights/v0.1/squeeze.pth`. The last command reinstalls the PyPI wheel; `PIP_CONFIG_FILE=/dev/null` hides the piwheels configuration (`--index-url` or `--isolated` alone are not enough). Check with:

  ```bash
  ls .app-venv/lib/python3*/site-packages/lpips/weights/v0.1/squeeze.pth
  ```

- **Disk space:** afterwards, `pip cache purge` frees space in `~/.cache`.

### AV1 video decoding

LeRobot stores camera videos as AV1. The FFmpeg bundled with the OpenCV wheels for Linux/aarch64 has no AV1 decoder, so `cv2.VideoCapture` reads no frames there. The exporter then falls back to the system `ffmpeg`, which decodes AV1 with libdav1d:

```bash
sudo apt install ffmpeg
ffmpeg -hide_banner -decoders | grep -i dav1d   # should list libdav1d
```

### Node.js

Debian 13 ships Node.js 20, but `npm` is a separate package:

```bash
sudo apt update
sudo apt install nodejs npm
node -v   # v20 or newer
```

On Debian 12 ("Bookworm") apt only has Node.js 18. Install Node.js 20+ from [NodeSource](https://github.com/nodesource/distributions) or with [nvm](https://github.com/nvm-sh/nvm).

### Performance

Everything runs on the CPU:

| Step | Time on the Pi |
|---|---|
| YOLOE 26s, per frame | ~1.3 s |
| YOLOE 26n (`YOLOE_MODEL=yoloe-26n-seg`), per frame | ~0.5 s |
| SAM 2, per frame | ~16 s |

SAM 2 is too slow on the Pi, so it is off by default without a GPU (`SAM2_FALLBACK=auto`). YOLOE can also run on another machine, see [Running YOLOE on a server](#running-yoloe-on-a-server).

## macOS (Apple Silicon)

The app runs in `.app-venv` with any recent Python. SAM 2 and LPIPS use Metal (MPS) when PyTorch provides it.

On macOS with Python 3.14, the app needs `numpy>=2.3`, while LeRobot 0.7 requires `numpy<2.3`. Install LeRobot into a separate environment and point the backend to it, see below.

## Robot worker environment

The robot runs in its own process, started by `backend/robots/so101/bridge.py`. The backend uses the first of these interpreters:

1. `LEROBOT_PYTHON` from `.env` or the shell, if set,
2. `tele-test/.venv/bin/python`, if it exists,
3. the backend's own Python, if LeRobot is installed there.

To set up a separate environment, for example with [uv](https://docs.astral.sh/uv/):

```bash
uv venv tele-test/.venv --python 3.12
uv pip install --python tele-test/.venv/bin/python 'lerobot[feetech,placo-dep]'
```

A virtual environment copied from another machine does not work, because it points to that machine's interpreter.

### Ports and calibration

- **Calibration:** LeRobot calibrations stay where LeRobot writes them, by default `~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json`.
- **Single SO-101:** enter the serial port as **Follower port** in the UI, or set `SO101_FOLLOWER_PORT` in `.env`. The last port that worked is remembered in `.runtime/connection.json`.
- **XLeRobot:** by default the app expects udev links `/dev/arm_left` and `/dev/arm_right`, with calibrations `follower_left.json` and `follower.json`. Change them with `XLEROBOT_*_PORT` and `XLEROBOT_*_ID` in `.env`; `scripts/teleop_switch.py` and `scripts/record_switch.py` use the same values. Loading a recording connects exactly the arms that move in it. Arms that are already connected stay connected, so that they do not drop.

## Access from another computer

To use the UI from a laptop while the app runs on a Pi:

```bash
cd frontend
npm run dev:lan
```

Alternatively set `FRONTEND_HOST=0.0.0.0` in `.env`. FastAPI stays on `127.0.0.1:8000` (`BACKEND_URL`). Vite forwards all `/api` requests, including the camera stream. Open `http://<pi-ip>:5173`; `hostname -I` shows the IP.

Vite only answers requests for `localhost` or an IP address. To use a host name such as `raspberrypi.local`, add it to `server.allowedHosts` in `frontend/vite.config.ts`.

> [!WARNING]
> Anyone on the network can then open the UI and move the robot.

## Running YOLOE on a server

Set `YOLOE_URL` in `.env` to run YOLOE inference on another machine:

```bash
YOLOE_URL=http://<server>:8000/predict
```

**The server's interface:**
- **Request:** `POST /predict` with the multipart fields `file` (image), `prompts` and `conf`.
- **Response:** `{"detections": [{"confidence": …, "segments": {"x": […], "y": […]}}]}`, with outlines in pixel coordinates of the image sent.
- **Address:** `YOLOE_URL` may be given without `/predict`.

**Behaviour:**
- If the server is unreachable, the image endpoints answer HTTP 503.
- The UI and `/api/status` (`segmentation`) show where YOLOE runs.
- A remote server knows only text prompts. Drawn boxes and visual embeddings need local YOLOE.

## Model downloads

| Model | Size | Downloaded |
|---|---|---|
| YOLOE 26s segmentation | ~30 MB | on first segmentation |
| MobileCLIP text encoder | ~242 MB | for the first text prompt |
| SAM 2.1 Tiny | ~149 MB | when SAM 2 is first enabled |
| LPIPS SqueezeNet | small | on the first comparison |
| SO-101 URDF and meshes | small | on the first connection, from [`lerobot/robot-urdfs`](https://huggingface.co/datasets/lerobot/robot-urdfs) |

All of them are stored in `.model-cache/`.
