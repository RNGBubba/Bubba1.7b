"""Shared pytest setup.

Two jobs:

1. Put the repository root and ``TrainWebsite/`` on ``sys.path`` so the app
   tests can ``import app.jobs`` without a package install.
2. Refuse any read-write open of the owner's live memory store.

The old ``tiny_config`` fixture is gone with ``bubba.config.ModelConfig``: the
new base is loaded from Hugging Face, not built from a local geometry class.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAINWEBSITE = ROOT / "TrainWebsite"

# The repository root keeps priority; TrainWebsite/ is appended so a future
# top-level module inside it cannot shadow a real package of the project.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TRAINWEBSITE) not in sys.path:
    sys.path.append(str(TRAINWEBSITE))


@pytest.fixture(autouse=True, scope="session")
def _live_store_guard():
    """Fail loudly if any test opens the owner's live memory store read-write."""

    from bubba.cognition.memory import guard

    previous = os.environ.get(guard.GUARD_ENV)
    os.environ[guard.GUARD_ENV] = "1"
    guard.install()
    try:
        yield
    finally:
        guard.uninstall()
        if previous is None:
            os.environ.pop(guard.GUARD_ENV, None)
        else:
            os.environ[guard.GUARD_ENV] = previous


@pytest.fixture()
def repo_root() -> Path:
    return ROOT

