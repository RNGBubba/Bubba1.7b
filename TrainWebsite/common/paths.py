"""Where the big folders live, read from the trainer side.

``app/config.py`` owns the settings for the site. The trainer runs as its own
process and must not import the app, so it reads the same one file here. A
relative path is read from the project folder, and a checkout without the file
keeps the folder inside the project.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# TrainWebsite/common/paths.py -> TrainWebsite -> project root, which is the
# folder that holds configs/paths.json.
ROOT = Path(__file__).resolve().parents[2]
PATHS_FILE = Path(os.environ.get("BUBBA_PATHS_FILE") or (ROOT / "configs" / "paths.json"))
DEFAULTS: dict[str, Any] = {
    "model_roots": ["exports"],
    "datasets_root": "TrainWebsite/data/datasets",
    "snapshots_root": "snapshots",
    "gguf_root": "cache/gguf",
    "token_cache_root": "cache/tokenized",
    "evalscope_root": "tools/evalscope",
}


def read() -> dict[str, Any]:
    try:
        payload = json.loads(PATHS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def resolve(key: str, default: str | None = None) -> Path:
    """One folder from ``configs/paths.json``, always absolute."""

    payload = read()
    value = payload.get(key) or default or DEFAULTS.get(key) or ""
    if isinstance(value, (list, tuple)):
        # A list of model roots answers with the first one: the folder a new
        # model is made in, and the one the site reports as Models.
        value = value[0] if value else ""
    raw = str(value).strip()
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (ROOT / path)


def folder(key: str, default: str | os.PathLike[str]) -> Path:
    """The same folder, with a caller's own default when nothing is set."""

    return resolve(key, str(default))
