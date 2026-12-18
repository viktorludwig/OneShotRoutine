"""Small local JSONL trace of commanded and measured robot motion."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOG_PATH = Path(os.getenv("SO101_MOTION_LOG") or Path(__file__).resolve().parents[2] / ".runtime/motion-diagnostics.jsonl")
MAX_BYTES = 10_000_000


def record_motion(event: str, **details: Any) -> None:
    """Keep diagnostics out of the command path if the disk is unavailable."""
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        if LOG_PATH.exists() and LOG_PATH.stat().st_size > MAX_BYTES:
            LOG_PATH.replace(LOG_PATH.with_suffix(".previous.jsonl"))
        payload = {"timestampUtc": datetime.now(timezone.utc).isoformat(),
                   "pid": os.getpid(), "event": event, **details}
        line = (json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n").encode()
        handle = os.open(LOG_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(handle, line)
        finally:
            os.close(handle)
    except (OSError, TypeError, ValueError):
        pass
