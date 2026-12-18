"""SO-101 hardware process, run with the Python environment containing LeRobot.

JSON lines on stdin/stdout isolate LeRobot's Python 3.12 dependencies from the
FastAPI/image-model environment. Diagnostics go to stderr.

Protocol: every request is ``{"id": n, "method": ..., "params": {...}}`` and gets
exactly one reply ``{"id": n, "ok": ..., "result" | "error", "kind"}``. ``kind``
is the error's class name, so the bridge can raise the same type again.

A reader thread receives the requests. ``{"method": "stop"}`` is handled right
there, while a motion is still running: it sets the hardware's stop flag, which
every joint command checks, so a long move ends after its current step instead
of running to completion. Stop gets no reply.

Watchdog: if stdin closes (the backend crashed or was killed), the running
motion is stopped and the arm keeps holding its last goal instead of going limp.

Started by ``bridge.py`` as ``python -m backend.robots.so101.worker``.
"""

from __future__ import annotations

import json
import queue
import sys
import threading

from backend.errors import ERROR_TYPES
from backend.robots.motion_diagnostics import record_motion
from backend.robots.so101.hardware import SO101Hardware

METHODS = {
    "connect", "connect_gazebo", "configure_gazebo_profile", "disconnect", "current_joints",
    "sync_command_state", "lock_search_orientation", "clear_search_orientation", "pan_axis",
    "end_effector_position_m", "motion_state", "move_to_position_m", "move_to_roll_deg", "send_action",
    "plan_relative_actions", "commanded_joints", "settle_joints", "hold_position", "joint_limits",
    "allow_recorded_pose", "camera_axis", "move_to_joints", "move_to_view", "clear_stop",
}
_CLOSED = object()


def read_requests(stream, requests: queue.Queue, hardware: SO101Hardware) -> None:
    """Queue requests; act on Stop at once."""
    try:
        for line in stream:
            try:
                request = json.loads(line)
            except json.JSONDecodeError:
                print(f"Ignored invalid request: {line.strip()[:200]}", file=sys.stderr)
                continue
            if request.get("method") == "stop":
                hardware.request_stop()
                continue
            requests.put(request)
    finally:
        # Backend gone: nobody can send Stop any more.
        hardware.request_stop()
        requests.put(_CLOSED)


def reply(request_id, **fields) -> None:
    print(json.dumps({"id": request_id, **fields}), flush=True)


def main() -> None:
    hardware = SO101Hardware()
    requests: queue.Queue = queue.Queue()
    threading.Thread(target=read_requests, args=(sys.stdin, requests, hardware), daemon=True).start()
    keep_torque = False
    try:
        while True:
            request = requests.get()
            if request is _CLOSED:
                keep_torque = True
                record_motion("worker_input_closed")
                break
            request_id = request.get("id")
            try:
                method = request["method"]
                if method not in METHODS:
                    raise ValueError(f"Unknown robot command: {method}")
                result = getattr(hardware, method)(**request.get("params", {}))
                reply(request_id, ok=True, result=result)
            except BaseException as exc:  # noqa: BLE001 - every failure goes back to the caller
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                kind = type(exc).__name__
                reply(request_id, ok=False, error=str(exc) or kind,
                      kind=kind if kind in ERROR_TYPES else None)
    finally:
        hardware.disconnect(keep_torque=keep_torque)


if __name__ == "__main__":
    main()
