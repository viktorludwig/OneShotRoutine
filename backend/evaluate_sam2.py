"""Evaluate SAM 2.1 Tiny on the recorded spray video at one frame per second."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import cv2
import numpy as np

from backend.app import CACHE_DIR, Segmentation
from backend.sam2_tracking import Sam2Tracker


ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "tele-test/test1_20261112_020002/videos/observation.images.wrist/chunk-000/file-000.mp4"
OUTPUT = ROOT / "reference_images"


def main() -> None:
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise RuntimeError(f"Video nicht lesbar: {VIDEO}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    tracker = Sam2Tracker(CACHE_DIR / "sam2.1_hiera_tiny.pt")
    detector = Segmentation()
    panels: list[np.ndarray] = []
    rows: list[dict[str, float | int]] = []
    try:
        for offset in range(27):
            second = 260 / fps + offset
            capture.set(cv2.CAP_PROP_POS_FRAMES, round(second * fps))
            ok, frame = capture.read()
            if not ok:
                break
            start = time.monotonic()
            if offset == 0:
                mask, _ = detector.mask(frame, "spray bottle")
                if mask is None:
                    raise RuntimeError("YOLOE fand im Startframe keinen Spray")
                mask = tracker.seed(frame, mask)
            else:
                mask = tracker.track(frame)
            elapsed = time.monotonic() - start
            area = int(np.count_nonzero(mask))
            percent = 100 * area / mask.size
            rows.append({"second": round(second, 3), "area_px": area, "area_percent": round(percent, 2), "inference_seconds": round(elapsed, 3)})
            overlay = frame.copy()
            overlay[mask > 0] = cv2.addWeighted(frame, 0.5, np.full_like(frame, (70, 220, 80)), 0.5, 0)[mask > 0]
            label = f"{second:.1f}s | {percent:.1f}% | {elapsed:.1f}s"
            cv2.putText(overlay, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
            cv2.putText(overlay, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            panels.append(cv2.resize(overlay, (320, 240)))
            print(label, flush=True)
    finally:
        capture.release()
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "sam2_1fps_metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["second", "area_px", "area_percent", "inference_seconds"])
        writer.writeheader()
        writer.writerows(rows)
    columns = 3
    blank = np.full_like(panels[0], 30)
    panels.extend([blank] * (-len(panels) % columns))
    sheet = np.vstack([np.hstack(panels[i:i + columns]) for i in range(0, len(panels), columns)])
    cv2.imwrite(str(OUTPUT / "sam2_1fps_contact_sheet.jpg"), sheet)


if __name__ == "__main__":
    main()
