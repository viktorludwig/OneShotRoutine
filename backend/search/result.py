"""Result of a pose search: the measured trials and the best (or matching) view."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Trial:
    position_m: tuple[float, float, float]
    distance: float  # e.g. LPIPS: smaller is more similar
    metrics: dict | None = None
    phase: str = ""
    roll_deg: float | None = None


@dataclass(frozen=True)
class SearchResult:
    matched: bool
    best: Trial
    trials: tuple[Trial, ...]
    best_joints: tuple[float, ...] | None = None
    stop_reason: str | None = None
