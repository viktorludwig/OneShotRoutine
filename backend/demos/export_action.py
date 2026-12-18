"""Export one demonstrated action from a LeRobot dataset into a small package.

The package holds only what pose search and replay need, not the video:

    <out>/
      manifest.json         source, robot, joints, time range, prompt, reference object,
                            replay.placeMode and optional search limits (see --place, --max-lpips …)
      actions.parquet       rows of the episode from the reference time to the end:
                            timestamp, frame_index, action, observation.state
      reference/mask.png    YOLOE mask of the reference frame (IoU, size, centroid)
      reference/object.png  the object cut out onto white, 192x192 (LPIPS input)
      reference/frame.jpg   the reference frame itself (only with --with-frame)

Segmentation uses the same code as the app: YOLOE locally, or on the server in
``YOLOE_URL`` if it is set.

Example:
    python -m backend.export_action tele-test/bottle1_20261130_001651 exports/bottle1_lift \\
        --reference-s 7.42 --end-s 56.17 --prompt "spray bottle"
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

# Without an AV1 decoder OpenCV's FFmpeg logs hundreds of lines per failed read before
# read_video_frame falls back to ffmpeg; failures are reported by this script instead.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

import cv2
import numpy as np

# YOLOE confidence below which the prompt probably does not fit (as in the UI).
LOW_CONFIDENCE = 0.25
WRIST_VIDEO_KEY = "observation.images.wrist"


class ExportError(ValueError):
    """The export cannot be made from these inputs (message says why)."""


def load_episode_rows(dataset: Path, episode: int, start_s: float, end_s: float | None):
    """Rows of one episode from ``start_s`` to ``end_s`` (None: to the end)."""
    import polars as pl

    files = sorted((dataset / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise ExportError(f"No action data under {dataset / 'data'}")
    columns = ["episode_index", "frame_index", "timestamp", "action", "observation.state"]
    frames = pl.concat([pl.read_parquet(path, columns=columns) for path in files])
    episode_rows = frames.filter(pl.col("episode_index") == episode).sort("timestamp")
    if episode_rows.is_empty():
        raise ExportError(f"Episode {episode} is not in the dataset")
    duration = float(episode_rows["timestamp"].max())
    end_s = duration if end_s is None else end_s
    if not 0 <= start_s < end_s:
        raise ExportError("Reference time must be before the end of the action")
    # The app's episode length counts frames (length / fps), one frame past the last timestamp.
    if end_s > duration + 0.05:
        raise ExportError(f"Action end {end_s:.2f} s is after the end of the episode ({duration:.2f} s)")
    selected = episode_rows.filter((pl.col("timestamp") >= start_s) & (pl.col("timestamp") <= end_s))
    if selected.is_empty():
        raise ExportError("No actions in the selected time range")
    return selected, duration


def reference_frame(dataset: Path, info: dict, episode: int, frame_index: int,
                    key: str = WRIST_VIDEO_KEY) -> np.ndarray:
    """Decode the wrist frame that belongs to ``frame_index`` of the episode."""
    import polars as pl

    prefix = f"videos/{key}/"
    row = None
    for path in sorted((dataset / "meta/episodes").glob("chunk-*/file-*.parquet")):
        matches = pl.read_parquet(path).filter(pl.col("episode_index") == episode)
        if not matches.is_empty():
            row = matches.row(0, named=True)
            break
    if row is None:
        raise ExportError(f"Episode {episode} is missing in meta/episodes")
    video = dataset / info["video_path"].format(video_key=key, chunk_index=row[prefix + "chunk_index"],
                                                file_index=row[prefix + "file_index"])
    if not video.is_file():
        raise ExportError(f"Video missing: {video}")
    # Several episodes can share one video file; the episode starts at from_timestamp.
    video_frame = round(float(row[prefix + "from_timestamp"]) * info["fps"]) + frame_index
    frame = read_video_frame(video, video_frame, float(info["fps"]))
    if frame is None:
        hint = "" if shutil.which("ffmpeg") else " (ffmpeg is not installed)"
        raise ExportError(f"Could not read frame {video_frame} from {video.name}{hint}")
    return frame


def read_video_frame(video: Path, frame_number: int, fps: float) -> np.ndarray | None:
    """Decode one frame with OpenCV, falling back to the ffmpeg command line.

    LeRobot records AV1. The OpenCV wheels for Linux/aarch64 (Raspberry Pi) bundle an
    FFmpeg without a software AV1 decoder, so ``capture.read()`` fails there. System
    ffmpeg (e.g. Debian's) decodes AV1 with libdav1d.
    """
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ok, frame = capture.read()
    capture.release()
    if ok and frame is not None:
        return frame
    if not shutil.which("ffmpeg"):
        return None
    # With -ss before -i, ffmpeg seeks to the previous keyframe and decodes up to
    # the exact timestamp, so this returns the same frame as a frame-index seek.
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{frame_number / fps:.6f}", "-i", str(video),
         "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"],
        capture_output=True, check=False,
    )
    if result.returncode != 0 or not result.stdout:
        return None
    return cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)


def export(dataset: Path, out: Path, *, episode: int, reference_s: float, end_s: float | None, prompt: str,
           with_frame: bool = False, force: bool = False, place_mode: str = "absolute",
           search_limits: dict[str, float] | None = None, arm: str | None = None,
           box: Sequence[float] | None = None, follow_object_until_s: float | None = None,
           fixed_place_from_s: float | None = None) -> dict:
    """Write the package. ``box`` (x0, y0, x1, y1 in pixels) shows YOLOE the object
    in the reference frame; ``prompt`` is then only its name.  ``arm`` ("left"/"right") exports one arm of a two-arm
    XLeRobot recording: its six joints and the wrist camera on the same side."""
    from backend.demos.datasets import arm_indices
    from backend.demos.replay import DemoAction, arm_segments, moving_arms, pick

    dataset = dataset.resolve()
    info = json.loads((dataset / "meta/info.json").read_text())
    if out.exists() and any(out.iterdir()) and not force:
        raise ExportError(f"Target folder {out} is not empty (--force overwrites)")
    rows, duration = load_episode_rows(dataset, episode, reference_s, end_s)
    both = rows
    video_key = WRIST_VIDEO_KEY if arm is None else f"observation.images.{arm}"
    action_index, state_index = arm_indices(info, arm, "action"), arm_indices(info, arm, "observation.state")

    def arm_rows(side: str):
        """The rows with the joints of one arm only."""
        import polars as pl

        columns = []
        for feature in ("action", "observation.state"):
            index = arm_indices(info, side, feature)
            columns.append(pl.Series(feature, [list(pick(v, index)) for v in both[feature]], dtype=pl.List(pl.Float32)))
        return both.with_columns(*columns)

    other = None  # The second arm, if it moves in this action too.
    moving: list[str] = []
    if arm is not None:
        rows = arm_rows(arm)
        opposite = "left" if arm == "right" else "right"
        if any(name.startswith(f"{opposite}_") for name in info["features"]["action"]["names"]):
            sides = {side: arm_rows(side) for side in (arm, opposite)}
            demo = {side: tuple(DemoAction(row["timestamp"], tuple(row["action"]), tuple(row["observation.state"]))
                                for row in table.iter_rows(named=True)) for side, table in sides.items()}
            moving = moving_arms(demo)
            if opposite in moving:
                other = opposite
                try:
                    arm_segments(demo)
                except ValueError as exc:
                    raise ExportError(str(exc)) from exc
    first = rows.row(0, named=True)

    frame = reference_frame(dataset, info, episode, int(first["frame_index"]), video_key)
    from backend.state import segmenter
    from backend.vision.analysis import analyze_box, analyze_reference

    if box is not None:
        try:
            analysis = analyze_box(frame, box, prompt)
        except ValueError as exc:
            raise ExportError(str(exc)) from exc
    else:
        analysis = analyze_reference(frame, prompt)
    visual = analysis["_visual"]
    # The frame and the box show YOLOE the object again when the package is loaded.
    with_frame = with_frame or visual is not None
    if analysis.get("object") is None:
        raise ExportError(f"YOLOE did not find '{prompt}' in the reference frame ({first['timestamp']:.2f} s)")

    marks = (follow_object_until_s, fixed_place_from_s)
    if any(mark is not None for mark in marks):
        if place_mode != "absolute" or None in marks:
            raise ExportError("'Object held from' and 'At the fixed place from' belong together (place mode absolute)")
        # Half a frame of tolerance: the marks come from rounded video times.
        if not reference_s - 0.02 <= marks[0] < marks[1] <= float(rows["timestamp"].max()) + 0.02:
            raise ExportError("The object must be held before the fixed place is reached, both within the action")
    (out / "reference").mkdir(parents=True, exist_ok=True)
    rows.select("timestamp", "frame_index", "action", "observation.state").write_parquet(out / "actions.parquet")
    for stale in out.glob("actions_*.parquet"):
        stale.unlink()  # From an overwritten two-arm package.
    if other is not None:
        arm_rows(other).select("timestamp", "frame_index", "action", "observation.state").write_parquet(
            out / f"actions_{other}.parquet")
    cv2.imwrite(str(out / "reference/mask.png"), analysis["_mask_array"])
    cv2.imwrite(str(out / "reference/object.png"), analysis["_normalized_array"])
    if with_frame:
        cv2.imwrite(str(out / "reference/frame.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])

    features = info.get("features", {})

    def names(feature: str, indices: list[int] | None) -> list[str] | None:
        found = (features.get(feature) or {}).get("names")
        if found is None or indices is None:
            return found
        return [found[index].removeprefix(f"{arm}_") for index in indices]

    manifest = {
        "format": "oneshot-action/1" if other is None else "oneshot-action/2",
        "exportedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"dataset": dataset.name, "episodeIndex": episode, "episodeDurationS": round(duration, 4),
                   "codebaseVersion": info.get("codebase_version"), "arm": arm, "camera": video_key},
        "robot": {"type": info.get("robot_type") if arm is None else "so_follower",
                  "jointNames": names("action", action_index),
                  "stateNames": names("observation.state", state_index)},
        "fps": info.get("fps"),
        "referenceS": float(first["timestamp"]),
        "endS": float(rows["timestamp"].max()),
        "actionCount": rows.height,
        "referenceJoints": [float(v) for v in first["observation.state"]],
        "prompt": prompt,
        "reference": {
            "width": analysis["width"], "height": analysis["height"],
            "object": analysis["object"],
            **({"box": list(visual.box), "boxFrom": "drawn" if visual.drawn else "text"} if visual is not None else {}),
            "segmentation": getattr(segmenter, "label", "YOLOE"),
            "files": {"mask": "reference/mask.png", "object": "reference/object.png",
                      **({"frame": "reference/frame.jpg"} if with_frame else {})},
        },
        "files": {"actions": "actions.parquet",
                  **({"actionsByArm": {arm: "actions.parquet", other: f"actions_{other}.parquet"}} if other else {})},
        # What must be connected: /dev/arm_<name> and /dev/camera_<name>. The search
        # arm comes first; only its wrist camera is needed.
        **({"requires": {"arms": [arm, *([other] if other else [])], "cameras": [video_key.rsplit(".", 1)[-1]]}}
           if arm is not None else {}),
        # absolute: the put-down after the grasp goes to the place of the demo;
        # relative: the whole action moves with the found object.
        # followObjectUntilS … fixedPlaceFromS: change-over (otherwise taken from the gripper).
        "replay": {"placeMode": place_mode,
                   **({"followObjectUntilS": marks[0], "fixedPlaceFromS": marks[1]} if None not in marks else {})},
    }
    limits = {key: value for key, value in (search_limits or {}).items() if value is not None}
    if limits:
        manifest["search"] = limits  # Otherwise the limits set in the app apply.
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", type=Path, help="LeRobot dataset folder (with data/, meta/, videos/)")
    parser.add_argument("out", type=Path, help="New target folder for the action package")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--reference-s", type=float, required=True,
                        help="Time of the reference frame in the episode (seconds)")
    parser.add_argument("--end-s", type=float, help="End of the action (seconds, default: end of episode)")
    parser.add_argument("--prompt", required=True, help="YOLOE object description, e.g. \"spray bottle\"")
    parser.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                        help="Show YOLOE the object as a box in the reference frame (pixels); --prompt is then only its name")
    parser.add_argument("--with-frame", action="store_true", help="Also store the reference frame as JPEG")
    parser.add_argument("--force", action="store_true", help="Overwrite a non-empty target folder")
    parser.add_argument("--place", choices=("absolute", "relative"), default="absolute",
                        help="absolute: after grasping, put down where the demo did (default); "
                             "relative: whole action relative to the found object")
    parser.add_argument("--follow-until", type=float, metavar="S",
                        help="Demo time (s) at which the object is held: the arm follows the found object until then")
    parser.add_argument("--fixed-from", type=float, metavar="S",
                        help="Demo time (s) at which the fixed place is reached; the arm changes over in between")
    parser.add_argument("--arm", choices=("left", "right"),
                        help="Two-arm XLeRobot recording: export this arm and its wrist camera")
    parser.add_argument("--max-lpips", type=float, help="Search limit LPIPS ≤ (otherwise the app's value applies)")
    parser.add_argument("--min-iou", type=float, help="Search limit mask IoU ≥, 0–1")
    parser.add_argument("--max-scale-error", type=float, help="Search limit size error ≤, 0–1")
    args = parser.parse_args(argv)

    try:
        manifest = export(args.dataset, args.out, episode=args.episode, reference_s=args.reference_s,
                          end_s=args.end_s, prompt=args.prompt, with_frame=args.with_frame, force=args.force,
                          place_mode=args.place, arm=args.arm, box=args.box,
                          follow_object_until_s=args.follow_until, fixed_place_from_s=args.fixed_from,
                          search_limits={"maxLpips": args.max_lpips, "minIou": args.min_iou,
                                         "maxScaleError": args.max_scale_error})
    except ExportError as exc:
        raise SystemExit(str(exc)) from exc
    confidence = manifest["reference"]["object"].get("confidence")
    size = sum(path.stat().st_size for path in args.out.rglob("*") if path.is_file())
    print(f"{manifest['actionCount']} actions ({manifest['referenceS']:.2f}–{manifest['endS']:.2f} s) "
          f"exported to {args.out}, {size / 1024:.0f} KB")
    print(f"Reference object: {manifest['reference']['object']['areaPercent']} % of the image, "
          f"YOLOE confidence {confidence if confidence is not None else '—'} ({manifest['reference']['segmentation']})")
    if confidence is not None and confidence < LOW_CONFIDENCE:
        print(f"Warning: confidence below {LOW_CONFIDENCE}; the prompt '{args.prompt}' probably does not fit well.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
