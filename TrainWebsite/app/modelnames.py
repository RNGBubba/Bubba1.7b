"""The display names and request ids the console shows.

The table itself lives in ``configs/model-names.json`` at the repo root, so the
server and the console read one copy. This module reads it without importing
``bubba``: the console runs from ``TrainWebsite/``, where that package is not on
the path.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_TABLE = Path(__file__).resolve().parents[2] / "configs" / "model-names.json"


@lru_cache(maxsize=1)
def active_counts() -> dict[str, int]:
    """Folder name -> the parameters one token touches, when the model routes."""

    try:
        data = json.loads(_TABLE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    counts = data.get("active_parameter_counts") if isinstance(data, dict) else None
    if not isinstance(counts, dict):
        return {}
    clean: dict[str, int] = {}
    for folder, value in counts.items():
        try:
            clean[str(folder)] = int(value)
        except (TypeError, ValueError):
            continue
    return clean


@lru_cache(maxsize=1)
def parameter_counts() -> dict[str, int]:
    """Folder name -> the total parameters, measured from the weights."""

    try:
        data = json.loads(_TABLE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    counts = data.get("parameter_counts") if isinstance(data, dict) else None
    if not isinstance(counts, dict):
        return {}
    clean: dict[str, int] = {}
    for folder, value in counts.items():
        try:
            clean[str(folder)] = int(value)
        except (TypeError, ValueError):
            continue
    return clean


def parameter_count(folder: str) -> int | None:
    """The measured total for a folder the export record does not count."""

    return parameter_counts().get(resolve(folder))


def active_count(folder: str) -> int | None:
    """The active count for a routed model, or None for a dense one."""

    return active_counts().get(resolve(folder))


@lru_cache(maxsize=1)
def aliases() -> dict[str, str]:
    """A vendor name a run recorded -> the folder under ``exports/``.

    Older runs store their base as the Hugging Face repo name. The alias keeps
    those runs reading as the same model, so one model never shows two names.
    """

    try:
        data = json.loads(_TABLE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    found = data.get("aliases") if isinstance(data, dict) else None
    if not isinstance(found, dict):
        return {}
    return {str(key): str(value) for key, value in found.items()}


def resolve(folder: str) -> str:
    """The folder name, with a vendor alias folded to the export folder."""

    text = str(folder or "")
    return aliases().get(text, text)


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


def display_name(folder: str) -> str:
    found = table().get(resolve(folder))
    return found["name"] if found else str(folder)


def canonical_id(folder: str) -> str:
    found = table().get(resolve(folder))
    return found["id"] if found else str(folder)


def accepts(key: str, folder: str) -> bool:
    """True when ``key`` is the id, the folder name, an alias or the display name."""

    text = str(key or "")
    names = {canonical_id(folder), str(folder), display_name(folder), resolve(folder)}
    names.update(alias for alias, target in aliases().items() if target == resolve(folder))
    return text in names


def display_for(value: str) -> str | None:
    """The display name for any accepted name, used when a page shows a server id."""

    text = str(value or "")
    if not text:
        return None
    if text in aliases():
        text = aliases()[text]
    for folder, entry in table().items():
        if text in {entry["id"], entry["name"], folder}:
            return entry["name"]
    return None
