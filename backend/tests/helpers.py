"""Test helpers."""

from __future__ import annotations

import sys
from contextlib import ExitStack, contextmanager
from unittest.mock import DEFAULT, MagicMock, patch


@contextmanager
def patch_everywhere(name: str, new=DEFAULT, **kwargs):
    """Patch ``name`` in every loaded backend module that imported the same object.

    A function such as ``record_motion`` is imported into several modules; patching
    only one of them would miss calls from the others. Yields the replacement.
    """
    modules = [m for key, m in list(sys.modules.items())
               if m is not None and key.startswith("backend.") and not key.startswith("backend.tests")
               and hasattr(m, name)]
    if not modules:
        raise AttributeError(f"no loaded backend module has {name!r}")
    original = getattr(modules[0], name)
    replacement = MagicMock(**kwargs) if new is DEFAULT else new
    with ExitStack() as stack:
        for module in modules:
            # Skip the defining module: only the imported copies are called.
            if getattr(module, name) is original and getattr(original, "__module__", None) != module.__name__:
                stack.enter_context(patch.object(module, name, replacement))
        yield replacement
