"""Import ``app`` from any working directory.

The CI job runs pytest from the repo root, and so does a full local run. Without
this, only the tests that ran after something else had added the folder to
``sys.path`` could find the site's package.
"""

from __future__ import annotations

import sys
from pathlib import Path

SITE = Path(__file__).resolve().parents[1]
if str(SITE) not in sys.path:
    sys.path.insert(0, str(SITE))
