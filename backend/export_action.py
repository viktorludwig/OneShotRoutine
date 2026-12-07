"""Export one demonstrated action from a LeRobot dataset into a small package.

The package holds only what pose search and replay need, not the video:

    <out>/
      manifest.json         source, robot, joints, time range, prompt, reference object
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
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

# YOLOE confidence below which the prompt probably does not fit (as in the UI).
LOW_CONFIDENCE = 0.25


def load_episode_rows(dataset: Path, episode: int, start_s: float, end_s: float | None):
    """Rows of one episode from ``start_s`` to ``end_s`` (None: to the end)."""
    import polars as pl

    files = sorted((dataset / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise SystemExit(f"Keine Aktionsdaten unter {dataset / 'data'}")
    columns = ["episode_index", "frame_index", "timestamp", "action", "observation.state"]
    frames = pl.concat([pl.read_parquet(path, columns=columns) for path in files])
    episode_rows = frames.filter(pl.col("episode_index") == episode).sort("timestamp")
    if episode_rows.is_empty():
        raise SystemExit(f"Episode {episode} kommt im Datensatz nicht vor")
    duration = float(episode_rows["timestamp"].max())
    end_s = duration if end_s is None else end_s
    if not 0 <= start_s < end_s:
        raise SystemExit("Referenzzeitpunkt muss vor dem Aktionsende liegen")
    # The app's episode length counts frames (length / fps), one frame past the last timestamp.
    if end_s > duration + 0.05:
        raise SystemExit(f"Aktionsende {end_s:.2f} s liegt hinter dem Episodenende ({duration:.2f} s)")
    selected = episode_rows.filter((pl.col("timestamp") >= start_s) & (pl.col("timestamp") <= end_s))
    if selected.is_empty():
        raise SystemExit("Keine Aktionen im gewählten Zeitbereich")
    return selected, duration


def reference_frame(dataset: Path, info: dict, episode: int, frame_index: int) -> np.ndarray:
    """Decode the wrist frame that belongs to ``frame_index`` of the episode."""
    import polars as pl

    key = "observation.images.wrist"
    prefix = f"videos/{key}/"
    row = None
    for path in sorted((dataset / "meta/episodes").glob("chunk-*/file-*.parquet")):
        matches = pl.read_parquet(path).filter(pl.col("episode_index") == episode)
        if not matches.is_empty():
            row = matches.row(0, named=True)
            break
    if row is None:
        raise SystemExit(f"Episode {episode} fehlt in meta/episodes")
    video = dataset / info["video_path"].format(video_key=key, chunk_index=row[prefix + "chunk_index"],
                                                file_index=row[prefix + "file_index"])
    if not video.is_file():
        raise SystemExit(f"Video fehlt: {video}")
    # Several episodes can share one video file; the episode starts at from_timestamp.
    video_frame = round(float(row[prefix + "from_timestamp"]) * info["fps"]) + frame_index
    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_FRAMES, video_frame)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise SystemExit(f"Frame {video_frame} konnte nicht aus {video.name} gelesen werden")
    return frame


def export(dataset: Path, out: Path, *, episode: int, reference_s: float, end_s: float | None, prompt: str,
           with_frame: bool = False, force: bool = False) -> dict:
    dataset = dataset.resolve()
    info = json.loads((dataset / "meta/info.json").read_text())
    if out.exists() and any(out.iterdir()) and not force:
        raise SystemExit(f"Zielordner {out} ist nicht leer (--force überschreibt)")
    rows, duration = load_episode_rows(dataset, episode, reference_s, end_s)
    first = rows.row(0, named=True)

    frame = reference_frame(dataset, info, episode, int(first["frame_index"]))
    from backend.app import analyze, segmenter  # Same YOLOE / mask / crop code as the app.

    analysis = analyze(frame, True, prompt)
    if analysis.get("object") is None:
        raise SystemExit(f"YOLOE hat „{prompt}“ im Referenzframe ({first['timestamp']:.2f} s) nicht gefunden")
    confidence = analysis["object"].get("confidence")

    (out / "reference").mkdir(parents=True, exist_ok=True)
    rows.select("timestamp", "frame_index", "action", "observation.state").write_parquet(out / "actions.parquet")
    cv2.imwrite(str(out / "reference/mask.png"), analysis["_mask_array"])
    cv2.imwrite(str(out / "reference/object.png"), analysis["_normalized_array"])
    if with_frame:
        cv2.imwrite(str(out / "reference/frame.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])

    features = info.get("features", {})
    manifest = {
        "format": "oneshot-action/1",
        "exportedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"dataset": dataset.name, "episodeIndex": episode, "episodeDurationS": round(duration, 4),
                   "codebaseVersion": info.get("codebase_version")},
        "robot": {"type": info.get("robot_type"),
                  "jointNames": (features.get("action") or {}).get("names"),
                  "stateNames": (features.get("observation.state") or {}).get("names")},
        "fps": info.get("fps"),
        "referenceS": float(first["timestamp"]),
        "endS": float(rows["timestamp"].max()),
        "actionCount": rows.height,
        "referenceJoints": [float(v) for v in first["observation.state"]],
        "prompt": prompt,
        "reference": {
            "width": analysis["width"], "height": analysis["height"],
            "object": analysis["object"],
            "segmentation": getattr(segmenter, "label", "YOLOE"),
            "files": {"mask": "reference/mask.png", "object": "reference/object.png",
                      **({"frame": "reference/frame.jpg"} if with_frame else {})},
        },
        "files": {"actions": "actions.parquet"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", type=Path, help="LeRobot-Datensatzordner (mit data/, meta/, videos/)")
    parser.add_argument("out", type=Path, help="Neuer Zielordner für das Aktionspaket")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--reference-s", type=float, required=True,
                        help="Zeitpunkt des Referenzframes in der Episode (Sekunden)")
    parser.add_argument("--end-s", type=float, help="Ende der Aktion (Sekunden, Standard: Episodenende)")
    parser.add_argument("--prompt", required=True, help="YOLOE-Objektbeschreibung, z. B. \"spray bottle\"")
    parser.add_argument("--with-frame", action="store_true", help="Referenzframe als JPEG mitspeichern")
    parser.add_argument("--force", action="store_true", help="Nicht leeren Zielordner überschreiben")
    args = parser.parse_args(argv)

    manifest = export(args.dataset, args.out, episode=args.episode, reference_s=args.reference_s, end_s=args.end_s,
                      prompt=args.prompt, with_frame=args.with_frame, force=args.force)
    confidence = manifest["reference"]["object"].get("confidence")
    size = sum(path.stat().st_size for path in args.out.rglob("*") if path.is_file())
    print(f"{manifest['actionCount']} Aktionen ({manifest['referenceS']:.2f}–{manifest['endS']:.2f} s) "
          f"nach {args.out} exportiert, {size / 1024:.0f} KB")
    print(f"Referenzobjekt: {manifest['reference']['object']['areaPercent']} % der Bildfläche, "
          f"YOLOE-Konfidenz {confidence if confidence is not None else '—'} ({manifest['reference']['segmentation']})")
    if confidence is not None and confidence < LOW_CONFIDENCE:
        print(f"Warnung: Konfidenz unter {LOW_CONFIDENCE}; der Prompt „{args.prompt}“ passt vermutlich schlecht.",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
