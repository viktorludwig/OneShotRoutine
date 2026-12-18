"""Load action packages written by ``backend.export_action``.

A package replaces the LeRobot dataset for pose search and replay: the
reference object (mask, white-background crop, size) and the joint rows from
the reference time to the end of the action. Packages live in
``ACTION_PACKAGES_DIR`` (default ``<project>/exports``), one folder each.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.config import ACTION_PACKAGES_DIR
from backend.demos.replay import DemoAction
from backend.vision.segmentation import visual_prompt

PACKAGES_DIR = ACTION_PACKAGES_DIR
PACKAGE_FORMAT = "oneshot-action/1"
# Actions in which both arms move; a separate format, so that older readers refuse
# the package instead of playing only one arm.
TWO_ARM_FORMAT = "oneshot-action/2"
PACKAGE_KEY_PREFIX = "package:"
PLACE_MODES = ("absolute", "relative")
# Manifest key in "search" -> (key of the setting in the UI, allowed range).
SEARCH_LIMIT_KEYS = {
    "maxLpips": ("threshold", 0.001, 10.0),
    "minIou": ("minIou", 0.0, 1.0),
    "maxScaleError": ("maxScaleError", 0.0, 1.0),
    "radiusCm": ("radiusCm", 0.5, 30.0),
    "maxRollDeg": ("maxRollDeg", 0.0, 90.0),
}


def package_settings(manifest: dict[str, Any]) -> dict[str, Any]:
    """Optional replay mode and search limits; missing ones keep the app's settings."""
    replay = manifest.get("replay") or {}
    place = replay.get("placeMode")
    if place is not None and place not in PLACE_MODES:
        raise ValueError(f"Unknown placeMode {place!r} (allowed: {', '.join(PLACE_MODES)})")
    search = manifest.get("search") or {}
    limits = {}
    for key, (ui_key, low, high) in SEARCH_LIMIT_KEYS.items():
        if search.get(key) is not None:
            value = float(search[key])
            if not low <= value <= high:
                raise ValueError(f"Search limit {key}={value} is outside the allowed range")
            limits[ui_key] = value
    follow, fixed = (None if replay.get(key) is None else float(replay[key])
                     for key in ("followObjectUntilS", "fixedPlaceFromS"))
    if follow is not None and fixed is None:
        fixed = follow + 2.0  # Earlier packages with one mark: the change-over took 2 s.
    if fixed is not None and (follow is None or not 0 <= follow < fixed <= 3600):
        raise ValueError(f"followObjectUntilS={follow} must be before fixedPlaceFromS={fixed}")
    return {"placeMode": place, "followObjectUntilS": follow, "fixedPlaceFromS": fixed, "searchLimits": limits}


def package_dir(name: str, root: Path | None = None) -> Path:
    """The folder of package ``name``; refuses names that leave the packages folder."""
    root = (root or PACKAGES_DIR).resolve()
    path = (root / name).resolve()
    if path.parent != root or not (path / "manifest.json").is_file():
        raise FileNotFoundError(f"Action package '{name}' not found")
    return path


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("format") not in {PACKAGE_FORMAT, TWO_ARM_FORMAT}:
        raise ValueError(f"Unknown package format in {path.name}: {manifest.get('format')!r}")
    return manifest


def package_requires(manifest: dict[str, Any]) -> dict[str, list[str]]:
    """Arms and cameras the package needs. Older packages only name the source arm."""
    requires = manifest.get("requires")
    if requires is not None:
        return {"arms": list(requires.get("arms") or []), "cameras": list(requires.get("cameras") or [])}
    arm = manifest["source"].get("arm")
    return {"arms": [arm] if arm else [], "cameras": [arm] if arm else []}


def package_arms(path: Path) -> list[str]:
    return package_requires(load_manifest(path))["arms"]


def list_packages(root: Path | None = None) -> list[dict[str, Any]]:
    root = root or PACKAGES_DIR
    packages = []
    for path in sorted(root.iterdir()) if root.is_dir() else []:
        try:
            manifest = load_manifest(path)
        except (OSError, ValueError):
            continue
        packages.append({"name": path.name, "prompt": manifest["prompt"],
                         "dataset": manifest["source"]["dataset"], "episodeIndex": manifest["source"]["episodeIndex"],
                         "referenceS": manifest["referenceS"], "endS": manifest["endS"],
                         "actionCount": manifest["actionCount"], "robotType": manifest["robot"].get("type"),
                         "requires": package_requires(manifest),
                         **package_settings(manifest)})
    return packages


def load_reference(path: Path) -> dict[str, Any]:
    """Reference analysis as ``analyze()`` would return it, plus package data.

    Fields starting with ``_`` stay in the backend; images for the UI are
    added by the caller (it owns the JPEG/PNG encoders).
    """
    manifest = load_manifest(path)
    files = manifest["reference"]["files"]
    mask = cv2.imread(str(path / files["mask"]), cv2.IMREAD_GRAYSCALE)
    crop = cv2.imread(str(path / files["object"]), cv2.IMREAD_COLOR)
    if mask is None or crop is None:
        raise ValueError(f"Reference mask or object image missing in {path.name}")
    width, height = int(manifest["reference"]["width"]), int(manifest["reference"]["height"])
    if mask.shape != (height, width):
        raise ValueError(f"Reference mask in {path.name} does not match the image size {width}×{height}")
    frame = cv2.imread(str(path / files["frame"]), cv2.IMREAD_COLOR) if files.get("frame") else None
    box = manifest["reference"].get("box")
    if box is not None and frame is None:
        raise ValueError(f"{path.name} selects its object with a box but has no reference image")
    drawn = manifest["reference"].get("boxFrom", "drawn") == "drawn"
    visual = visual_prompt(frame, box, drawn) if box is not None else None
    return {
        "width": width, "height": height, "prompt": manifest["prompt"],
        "object": manifest["reference"]["object"], "source": f"Action package {path.name}",
        "datasetKey": PACKAGE_KEY_PREFIX + path.name, "episodeIndex": manifest["source"]["episodeIndex"],
        "demoStartS": float(manifest["referenceS"]), "packageEndS": float(manifest["endS"]),
        "packageName": path.name, "arm": manifest["source"].get("arm"),
        "requires": package_requires(manifest), **package_settings(manifest),
        "_mask_array": (mask > 127).astype(np.uint8) * 255, "_normalized_array": crop,
        "promptBox": list(visual.box) if visual and drawn else None, "embedding": visual is not None, "_visual": visual,
        "_frame_array": frame, "_package_dir": str(path),
    }


def load_actions(path: Path, start_s: float, end_s: float, arm: str | None = None) -> tuple[DemoAction, ...]:
    """Rows of the package between ``start_s`` and ``end_s`` (like ``load_demo_actions``).

    Without ``arm``: those of the arm that searches the object.
    """
    import polars as pl

    files = load_manifest(path).get("files") or {} if arm is not None else {}
    frames = pl.read_parquet(path / (files.get("actionsByArm") or {}).get(arm, "actions.parquet")).filter(
        (pl.col("timestamp") >= start_s) & (pl.col("timestamp") <= end_s)).sort("timestamp")
    actions = tuple(DemoAction(float(row["timestamp"]), tuple(float(v) for v in row["action"]),
                               tuple(float(v) for v in row["observation.state"]))
                    for row in frames.iter_rows(named=True))
    if not actions:
        raise ValueError("No actions in the selected time range of the package")
    return actions
