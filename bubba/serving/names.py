"""Display names and request ids for the model folders on disk.

The folder names stay as they are, because many scripts, exports and docs point
at them. This module only maps a folder to two things: the name a person reads,
and the id a request sends. ``configs/model-names.json`` holds the one copy of
that table, and the console reads the same file.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

# The default answer length. A 256k context holds the prompt *and* the answer;
# it does not mean a 256k answer. 1024 leaves room to explain a decision.
DEFAULT_MAX_TOKENS = 1024

_TABLE = Path(__file__).resolve().parents[2] / "configs" / "model-names.json"


@lru_cache(maxsize=1)
def table() -> dict[str, dict[str, str]]:
    """Folder name -> ``{"id": ..., "name": ...}``. An absent file is not fatal."""

    try:
        data = json.loads(_TABLE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, dict):
        return {}
    clean: dict[str, dict[str, str]] = {}
    for folder, entry in models.items():
        if not isinstance(entry, dict):
            continue
        clean[str(folder)] = {
            "id": str(entry.get("id") or folder),
            "name": str(entry.get("name") or folder),
        }
    return clean


def entry_for(folder: str) -> dict[str, str]:
    """The id and display name for a folder, or the folder name for both."""

    found = table().get(str(folder))
    if found:
        return dict(found)
    return {"id": str(folder), "name": str(folder)}


def canonical_id(folder: str) -> str:
    return entry_for(folder)["id"]


def display_name(folder: str) -> str:
    return entry_for(folder)["name"]


def aliases_for(folder: str) -> list[str]:
    """Every string a request may send for this model: id, folder, display name."""

    entry = entry_for(folder)
    seen = [entry["id"], str(folder), entry["name"]]
    out: list[str] = []
    for value in seen:
        if value and value not in out:
            out.append(value)
    return out


def accepts(model: object, folder: str) -> bool:
    """True when a request's ``model`` names this folder, by any accepted name."""

    if model is None:
        return True
    return str(model) in aliases_for(folder)


def display_for(value: str) -> str | None:
    """The display name for any accepted name, used when a page shows a server id."""

    text = str(value or "")
    if not text:
        return None
    for folder, entry in table().items():
        if text in {entry["id"], entry["name"], folder}:
            return entry["name"]
    return None
