"""Run the S1 fusion and real-embedder evaluation.

    <S1 venv>/Scripts/python.exe scripts/eval_memory_s1.py

Every cache and temp path is resolved beside the project before FastEmbed is
imported. On this machine the project is on E:, so the model, HF home and temp
land on E:; the site's path guard sees no fixed drive letter in this script.
The Review agent found that ``setdefault`` left an inherited C: temp and the old
read-only HF home in place. These are assignments now, and a path outside the
allowed drives stops the run.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The cache sits beside the project. No drive literal: the project already
# fixes the drive, and the site's path guard must be able to scan this file.
CACHE_ROOT = ROOT.parent / "BubbaAIv2-cache"


def _pin(name: str, value: Path) -> None:
    path = Path(value).resolve()
    if str(path.drive).upper() not in {"E:", "F:"}:
        raise SystemExit(f"{name} must be on an allowed drive, not {path.drive!r}")
    path.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(path)


for _name, _path in {
    "FASTEMBED_CACHE_PATH": CACHE_ROOT / "fastembed",
    "HF_HOME": CACHE_ROOT / "hf",
    "HF_HUB_CACHE": CACHE_ROOT / "hf" / "hub",
    "HUGGINGFACE_HUB_CACHE": CACHE_ROOT / "hf" / "hub",
    "TMP": CACHE_ROOT / "tmp",
    "TEMP": CACHE_ROOT / "tmp",
    "TMPDIR": CACHE_ROOT / "tmp",
}.items():
    _pin(_name, _path)

from bubba.evaluation.memory_s1 import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
