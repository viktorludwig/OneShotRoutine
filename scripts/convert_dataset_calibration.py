"""Copy a LeRobot SO-101 dataset and convert its joint values to another follower calibration.

A recording stores calibrated joint values. After the arm is recalibrated, the same
physical pose has different values, so a replayed reference pose ends up shifted
(e.g. wrist_roll by ~60°). This script maps every recorded value back to the raw
servo position with the old calibration and forward again with the new one:

    body joints (degrees):  raw = deg * 4095 / 360 + mid_old + offset_old
                            deg_new = ((raw - offset_new) mod 4096 - mid_new) * 360 / 4095
    gripper (0-100):        raw = val / 100 * (max_old - min_old) + min_old + offset_old
                            val_new = clamp((raw - offset_new - min_new) / (max_new - min_new) * 100)

The source dataset is not modified. Videos are copied unchanged; `action`,
`observation.state`, meta/stats.json and the per-episode stats are rewritten.

    .app-venv/bin/python scripts/convert_dataset_calibration.py \
        tele-test/bottle1_20261130_001651 OLD.json NEW.json tele-test/bottle1_20261130_001651_newcal
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
JOINT_FEATURES = ("action", "observation.state")
MAX_RES = 4095
QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}


def load_calibration(path: Path) -> dict[str, dict]:
    calibration = json.loads(path.read_text())
    missing = [name for name in JOINTS if name not in calibration]
    if missing:
        raise SystemExit(f"{path}: joints missing: {', '.join(missing)}")
    for name in JOINTS:
        if calibration[name].get("drive_mode", 0) != 0:
            raise SystemExit(f"{path}: drive_mode != 0 for {name} is not supported")
    return calibration


def convert_values(values: np.ndarray, old: dict[str, dict], new: dict[str, dict]) -> np.ndarray:
    """Convert an (N, 6) array of calibrated joint values from `old` to `new`."""
    result = np.empty_like(values, dtype=np.float64)
    for index, name in enumerate(JOINTS):
        o, n = old[name], new[name]
        column = values[:, index].astype(np.float64)
        if name == "gripper":
            raw = column / 100 * (o["range_max"] - o["range_min"]) + o["range_min"] + o["homing_offset"]
            present = raw - n["homing_offset"]
            result[:, index] = np.clip((present - n["range_min"]) / (n["range_max"] - n["range_min"]) * 100, 0, 100)
        else:
            mid_old = (o["range_min"] + o["range_max"]) / 2
            mid_new = (n["range_min"] + n["range_max"]) / 2
            raw = column * MAX_RES / 360 + mid_old + o["homing_offset"]
            present = np.mod(raw - n["homing_offset"], MAX_RES + 1)
            result[:, index] = (present - mid_new) * 360 / MAX_RES
    return result.astype(values.dtype)


def feature_stats(values: np.ndarray) -> dict[str, list]:
    stats = {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
        "count": [int(values.shape[0])],
    }
    for key, q in QUANTILES.items():
        stats[key] = np.quantile(values, q, axis=0).tolist()
    return stats


def to_array(series: pl.Series) -> np.ndarray:
    return np.asarray(series.to_list(), dtype=np.float32)


def convert_dataset(source: Path, old: dict, new: dict, target: Path) -> dict[str, np.ndarray]:
    if target.exists():
        raise SystemExit(f"Target already exists: {target}")
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(".DS_Store"))

    frames: list[pl.DataFrame] = []
    for parquet in sorted((target / "data").rglob("*.parquet")):
        df = pl.read_parquet(parquet)
        for feature in JOINT_FEATURES:
            if feature in df.columns:
                converted = convert_values(to_array(df[feature]), old, new)
                df = df.with_columns(pl.Series(feature, converted.tolist(), dtype=df.schema[feature]))
        parquet.unlink()  # never write through to the source file
        df.write_parquet(parquet)
        frames.append(df)
    data = pl.concat(frames, how="diagonal_relaxed")

    stats_path = target / "meta/stats.json"
    if stats_path.is_file():
        stats = json.loads(stats_path.read_text())
        for feature in JOINT_FEATURES:
            if feature in stats and feature in data.columns:
                stats[feature] = feature_stats(to_array(data[feature]))
        stats_path.unlink()
        stats_path.write_text(json.dumps(stats, indent=4))

    for parquet in sorted((target / "meta/episodes").rglob("*.parquet")):
        episodes = pl.read_parquet(parquet)
        updates = {}
        for row_index, episode_index in enumerate(episodes["episode_index"].to_list()):
            rows = data.filter(pl.col("episode_index") == episode_index)
            for feature in JOINT_FEATURES:
                if feature not in rows.columns or rows.height == 0:
                    continue
                for key, value in feature_stats(to_array(rows[feature])).items():
                    column = f"stats/{feature}/{key}"
                    if column in episodes.columns:
                        updates.setdefault(column, episodes[column].to_list())[row_index] = value
        episodes = episodes.with_columns(
            [pl.Series(column, values, dtype=episodes.schema[column]) for column, values in updates.items()]
        )
        parquet.unlink()
        episodes.write_parquet(parquet)

    note = {
        "convertedFrom": str(source.resolve()),
        "convertedAtUtc": datetime.now(timezone.utc).isoformat(),
        "oldCalibration": old,
        "newCalibration": new,
    }
    (target / "meta/calibration_conversion.json").write_text(json.dumps(note, indent=4))
    return {feature: to_array(data[feature]) for feature in JOINT_FEATURES if feature in data.columns}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("old_calibration", type=Path)
    parser.add_argument("new_calibration", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()

    old, new = load_calibration(args.old_calibration), load_calibration(args.new_calibration)
    source_state = to_array(pl.concat(
        [pl.read_parquet(p) for p in sorted((args.source / "data").rglob("*.parquet"))], how="diagonal_relaxed"
    )["observation.state"])
    converted = convert_dataset(args.source, old, new, args.target)
    delta = converted["observation.state"] - source_state
    print(f"{args.target}: {len(source_state)} frames converted")
    for index, name in enumerate(JOINTS):
        print(f"  {name:14} change {delta[:, index].min():+7.1f} … {delta[:, index].max():+7.1f}   "
              f"new {converted['observation.state'][:, index].min():7.1f} … "
              f"{converted['observation.state'][:, index].max():7.1f}")


if __name__ == "__main__":
    main()
