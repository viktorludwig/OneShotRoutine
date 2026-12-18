# Contributing to OneShotRoutine

Thanks for your interest in improving OneShotRoutine! Bug reports, ideas, documentation fixes and code are all welcome.

## Reporting bugs

Please open an issue with:

- what you did, what you expected and what happened,
- your platform (e.g. Raspberry Pi 5, macOS), Python and LeRobot version,
- for search or motion problems, the relevant lines from `.runtime/motion-diagnostics.jsonl`. Searches start with a `search_measurement` event and end with `search_result`; actions start with `execute_start`.

Logs may contain your serial port names and file paths. Remove anything you do not want to publish.

## Development setup

Follow the [quick start](README.md#quick-start), then run the checks before opening a pull request:

```bash
.app-venv/bin/python -m unittest discover -s backend/tests -t .
cd frontend && npm run build
```

Some tests in `test_robot_api.py` and `test_vision_api.py` read recorded data and fail without it: the Gazebo example datasets in `examples/` (see [docs/simulation.md](docs/simulation.md)) and a LeRobot recording set as `LEROBOT_DATASET_DIR` in `.env`.

## Guidelines

- **Keep it general.** OneShotRoutine should work for many different objects and tasks. Avoid rules or constants tuned to one demonstration. Derive thresholds from the demonstration or the measurements where possible. Where a constant is needed, name it and explain where its value comes from.
- **English only.** UI text, log messages, error messages and documentation are in English.
- **Explain the why.** A short comment that records the observation behind a decision helps the next reader more than one that restates the code. For example: what happened in a logged run, and what changed after the fix. Add the dated entry to [docs/experiment-log.md](docs/experiment-log.md).
- **Named values.** Motion limits and step sizes live in `backend/robots/so101/constants.py`; search defaults in `SearchLimits`.
- **Typed errors.** Raise the error types from `backend/errors.py` and decide by type, never by message text.
- **Test what you change.** The search and the replay planner have simulated arms in `backend/tests/`, so most behaviour can be tested without hardware.
- **Safety first.** Changes that move the arm must not send a command before the whole motion has been checked. Never weaken a limit or a check to make a test pass.

## Pull requests

- Keep pull requests focused on one change.
- Describe what you changed, why, and how you tested it. Say whether you tested on hardware, in Gazebo, or only in unit tests.
- By submitting a contribution you agree that it is licensed under the [Apache License 2.0](LICENSE).
