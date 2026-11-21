"""Incremental, single-object SAM 2.1 tracking for sampled camera frames.

The official video predictor expects a finite video. We append one preprocessed
frame to its inference state at a time and propagate only that new frame.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


class Sam2Tracker:
    def __init__(self, checkpoint: Path, max_frames: int = 60) -> None:
        self.checkpoint = checkpoint
        self.max_frames = max_frames
        self.predictor: Any = None
        self.state: dict[str, Any] | None = None
        self.last_mask: np.ndarray | None = None
        self.last_frame: np.ndarray | None = None
        self.frame_shape: tuple[int, int] | None = None
        self.device = ""

    def reset(self) -> None:
        self.state = None
        self.last_mask = None
        self.last_frame = None
        self.frame_shape = None

    def _load_model(self) -> None:
        if self.predictor is not None:
            return
        if not self.checkpoint.is_file():
            import urllib.request

            self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.checkpoint.with_suffix(".download")
            try:
                urllib.request.urlretrieve(
                    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
                    temporary,
                )
                temporary.replace(self.checkpoint)
            except Exception as error:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"SAM 2.1 Tiny konnte nicht geladen werden: {error}") from error
        import torch
        from sam2.build_sam import build_sam2_video_predictor

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.predictor = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_t.yaml",
            str(self.checkpoint),
            device=self.device,
            apply_postprocessing=False,
        )

    def _seed(self, frame: np.ndarray, *, mask: np.ndarray | None = None, point: tuple[int, int] | None = None) -> np.ndarray:
        import torch

        self._load_model()
        self.reset()
        with tempfile.TemporaryDirectory(prefix="sam2-seed-") as directory:
            cv2.imwrite(str(Path(directory) / "00000.jpg"), frame)
            with torch.inference_mode():
                self.state = self.predictor.init_state(directory, offload_video_to_cpu=True)
                if mask is not None:
                    self.predictor.add_new_mask(self.state, 0, 1, mask > 0)
                elif point is not None:
                    self.predictor.add_new_points_or_box(
                        self.state, 0, 1, points=[[point[0], point[1]]], labels=[1]
                    )
                else:
                    raise ValueError("Startmaske oder Punkt erforderlich")
                _, _, logits = next(self.predictor.propagate_in_video(self.state, 0, 0))
        self.frame_shape = frame.shape[:2]
        self.last_frame = frame.copy()
        self.last_mask = (logits[0, 0].cpu().numpy() > 0).astype(np.uint8) * 255
        return self.last_mask

    def seed(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return self._seed(frame, mask=mask)

    def seed_point(self, frame: np.ndarray, x: int, y: int) -> np.ndarray:
        return self._seed(frame, point=(x, y))

    def track(self, frame: np.ndarray) -> np.ndarray:
        if self.state is None or self.last_mask is None:
            raise RuntimeError("SAM 2 benötigt zuerst eine Startmaske")
        if frame.shape[:2] != self.frame_shape:
            self.reset()
            raise RuntimeError("Kameraauflösung geändert; Tracking neu starten")
        if self.state["num_frames"] >= self.max_frames:
            self.seed(self.last_frame, self.last_mask)

        import torch

        size = self.predictor.image_size
        rgb = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
        std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
        tensor = (tensor - mean) / std
        with torch.inference_mode():
            self.state["images"] = torch.cat((self.state["images"], tensor[None]), dim=0)
            index = self.state["num_frames"]
            self.state["num_frames"] += 1
            _, _, logits = next(self.predictor.propagate_in_video(self.state, index, 0))
        self.last_mask = (logits[0, 0].cpu().numpy() > 0).astype(np.uint8) * 255
        self.last_frame = frame.copy()
        return self.last_mask
