# Recording demonstrations

OneShotRoutine learns from ordinary LeRobot recordings made with a leader arm. This page collects the commands used to set up the arms and record.

Replace the placeholders with your own values. Serial ports look like `/dev/ttyACM0` on Linux and `/dev/tty.usbmodem…` on macOS; stable udev links such as `/dev/arm_right` are easier (see `XLEROBOT_*_PORT` in [`.env.example`](../.env.example)).

```bash
LEADER_PORT=/dev/ttyACM0
FOLLOWER_PORT=/dev/ttyACM1
```

## Calibration

```bash
lerobot-calibrate --teleop.type=so101_leader --teleop.port=$LEADER_PORT --teleop.id=leader
lerobot-calibrate --robot.type=so101_follower --robot.port=$FOLLOWER_PORT --robot.id=follower
```

## Teleoperation

```bash
lerobot-teleoperate \
  --robot.type=so101_follower --robot.port=$FOLLOWER_PORT --robot.id=follower \
  --teleop.type=so101_leader --teleop.port=$LEADER_PORT --teleop.id=leader
```

### Switching between the left and right arm (XLeRobot)

```bash
.app-venv/bin/python scripts/teleop_switch.py
```

Keys: `l` = left, `r` = right, `Tab` = other arm, `q` = quit.

- The arm that is not selected holds its last position.
- The selected arm only follows once the leader roughly matches its pose (default 20° per joint, `--tolerance`).
- The remaining difference is then closed slowly (10°/s, `--catch-up-speed`).

## Cameras

```bash
lerobot-find-cameras opencv
```

lists the OpenCV indices of the connected cameras.

## Recording

### Two arms with switching (XLeRobot)

```bash
.app-venv/bin/python scripts/record_switch.py --name bottle --task "Lift the bottle"
```

Keys: `Space` = start / save episode, `x` = discard episode, `l` / `r` / `Tab` = switch arm, `q` = quit.

- After switching arms, recording pauses until the leader matches the pose of the other arm.
- Every frame holds both arms (`left_*`, `right_*`, 12 values) and three cameras.
- Datasets are saved to `~/.cache/huggingface/lerobot/<name>_<time>`.
- The recorder needs LeRobot's dataset extra once: `.app-venv/bin/python -m pip install "lerobot[dataset]==0.7.0"`.

### One arm with lerobot-record

```bash
lerobot-record \
  --robot.type=so101_follower --robot.port=$FOLLOWER_PORT --robot.id=follower \
  --robot.cameras="{ wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --teleop.type=so101_leader --teleop.port=$LEADER_PORT --teleop.id=leader \
  --display_data=true \
  --dataset.repo_id=bottle1 \
  --dataset.num_episodes=1 \
  --dataset.single_task="Lift a bottle and place it in a basket." \
  --dataset.push_to_hub=False
```

The wrist camera must record at the resolution the app uses later (`SO101_CAMERA_WIDTH` / `SO101_CAMERA_HEIGHT`, default 640×480).
