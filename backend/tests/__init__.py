"""Backend tests: python -m unittest discover -s backend/tests -t ."""

import os
import tempfile

# Tests must not write into the robot's real motion log.
os.environ["SO101_MOTION_LOG"] = os.path.join(tempfile.mkdtemp(prefix="oneshot-tests-"), "motion-diagnostics.jsonl")
