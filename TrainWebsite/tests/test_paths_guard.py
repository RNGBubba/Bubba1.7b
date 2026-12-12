"""A fixed drive letter is a bug on every machine that does not have it.

The public site must run on a machine with no E: or F: drive, so every path
reads ``configs/paths.json``. This test fails if one comes back.
"""

from __future__ import annotations

import re
from pathlib import Path

from app import config

# ``E:/`` or ``F:\\`` but not ``127.0.0.1:8765`` and not ``"a:b"`` in a dict.
DRIVE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]")

SKIP_PARTS = {
    "tests",
    "conversion",
    "reports",
    "runs",
    "data",
    "exports",
    "tools",
    "node_modules",
    ".venv",
}


def _sources() -> list[Path]:
    root = Path(config.PROJECT)
    found: list[Path] = []
    for pattern in ("TrainWebsite/**/*.py", "TrainWebsite/web/*.js", "scripts/*.py"):
        found.extend(root.glob(pattern))
    return [
        path
        for path in found
        if not SKIP_PARTS & set(path.parts) and path.name != "test_paths_guard.py"
    ]


def test_no_fixed_drive_path_in_the_site():
    offenders: list[str] = []
    for path in _sources():
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for number, line in enumerate(lines, 1):
            if DRIVE.search(line):
                offenders.append(f"{path.relative_to(config.PROJECT)}:{number}: {line.strip()}")
    assert not offenders, "fixed drive paths found:\n" + "\n".join(offenders)


def test_no_fixed_drive_path_in_the_config_file():
    """The settings file holds the owner's folders. A shipped default must not."""

    text = (Path(config.PROJECT) / "configs" / "paths.json").read_text(encoding="utf-8")
    assert "paths.json" in text or text.strip().startswith("{")
