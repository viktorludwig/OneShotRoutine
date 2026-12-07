"""Load action packages written by ``backend.export_action``.

A package replaces the LeRobot dataset for pose search and replay: the
reference object (mask, white-background crop, size) and the joint rows from
the reference time to the end of the action. Packages live in
``ACTION_PACKAGES_DIR`` (default ``<project>/exports``), one folder each.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.pose_search import DemoAction

PACKAGES_DIR = Path(os.getenv("ACTION_PACKAGES_DIR", Path(__file__).resolve().parents[1] / "exports"))
PACKAGE_FORMAT = "oneshot-action/1"
PACKAGE_KEY_PREFIX = "package:"


def package_dir(name: str, root: Path | None = None) -> Path:
    """The folder of package ``name``; refuses names that leave the packages folder."""
    root = (root or PACKAGES_DIR).resolve()
    path = (root / name).resolve()
    if path.parent != root or not (path / "manifest.json").is_file():
        raise FileNotFoundError(f"Aktionspaket „{name}“ nicht gefunden")
    return path


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest.get("format") != PACKAGE_FORMAT:
        raise ValueError(f"Unbekanntes Paketformat in {path.name}: {manifest.get('format')!r}")
    return manifest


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
                         "actionCount": manifest["actionCount"], "robotType": manifest["robot"].get("type")})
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
        raise ValueError(f"Referenzmaske oder Objektbild fehlt in {path.name}")
    width, height = int(manifest["reference"]["width"]), int(manifest["reference"]["height"])
    if mask.shape != (height, width):
        raise ValueError(f"Referenzmaske in {path.name} passt nicht zur Bildgröße {width}×{height}")
    frame = cv2.imread(str(path / files["frame"]), cv2.IMREAD_COLOR) if files.get("frame") else None
    return {
        "width": width, "height": height, "prompt": manifest["prompt"],
        "object": manifest["reference"]["object"], "source": f"Aktionspaket {path.name}",
        "datasetKey": PACKAGE_KEY_PREFIX + path.name, "episodeIndex": manifest["source"]["episodeIndex"],
        "demoStartS": float(manifest["referenceS"]), "packageEndS": float(manifest["endS"]),
        "packageName": path.name,
        "_mask_array": (mask > 127).astype(np.uint8) * 255, "_normalized_array": crop,
        "_frame_array": frame, "_package_dir": str(path),
    }


def load_actions(path: Path, start_s: float, end_s: float) -> tuple[DemoAction, ...]:
    """Rows of the package between ``start_s`` and ``end_s`` (like ``load_demo_actions``)."""
    import polars as pl

    frames = pl.read_parquet(path / "actions.parquet").filter(
        (pl.col("timestamp") >= start_s) & (pl.col("timestamp") <= end_s)).sort("timestamp")
    actions = tuple(DemoAction(float(row["timestamp"]), tuple(float(v) for v in row["action"]),
                               tuple(float(v) for v in row["observation.state"]))
                    for row in frames.iter_rows(named=True))
    if not actions:
        raise ValueError("Keine Aktionen im gewählten Zeitbereich des Pakets")
    return actions
