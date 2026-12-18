"""Typed errors shared by the backend and the robot worker process.

Callers decide by type, never by message text: a reworded message must not change
how the robot behaves. The worker sends the class name with each error, and the
bridge raises the same class again (see ``ERROR_TYPES``).
"""

from __future__ import annotations


class MotionStopped(Exception):
    """The user pressed Stop. Deliberately not a RuntimeError: handlers that retry
    a failed motion with a smaller step must not swallow it."""


class RobotError(RuntimeError):
    """Base class for robot failures."""


class MotionLimitError(RobotError):
    """A move was refused or ended early (limits, IK, path deviation, jump).
    A smaller step may still work, so the search may retry."""


class JointTargetNotReached(MotionLimitError):
    """The servos did not settle at the commanded joint goal."""


class RollLimitError(RobotError):
    """A wrist roll target is out of range or was not reached."""


class ServoOverloadError(RobotError):
    """A servo's load or temperature came close to its own protection limit.
    The arm holds its pose; continuing would risk the servo switching off."""


class WorkerError(RobotError):
    """The robot worker process failed, timed out or is out of sync. It is stopped."""


class NotSegmentedError(ValueError):
    """The object was not found in the camera image."""


ERROR_TYPES: dict[str, type[BaseException]] = {
    cls.__name__: cls for cls in (MotionStopped, RobotError, MotionLimitError, JointTargetNotReached,
                                  RollLimitError, ServoOverloadError, WorkerError, NotSegmentedError)
}
