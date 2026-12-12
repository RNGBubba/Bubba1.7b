"""Hash the frozen base before and after a run, and fail when it moved.

The trainer only ever writes the adapter. If a base weight file changes, the
run is not reproducible, so the hash is taken before the load and again after
the last checkpoint, and a difference stops the run with the file names.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

# The files the loader reads. A ``.gguf`` copy in the same folder is another
# export, not part of this base, and hashing 3 GB of it would only slow the run.
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")
CHUNK = 8 * 1024 * 1024


class BaseChanged(RuntimeError):
    """A base weight file changed during the run."""


def weight_files(folder: Path) -> list[Path]:
    folder = Path(folder)
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in WEIGHT_SUFFIXES
    )


def hash_folder(folder: Path) -> dict[str, dict[str, Any]]:
    """``{file name: {size, sha256}}`` for every weight file in ``folder``."""

    out: dict[str, dict[str, Any]] = {}
    for path in weight_files(folder):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                block = handle.read(CHUNK)
                if not block:
                    break
                digest.update(block)
        out[path.name] = {"size": path.stat().st_size, "sha256": digest.hexdigest()}
    return out


def combined(results: dict[str, dict[str, Any]]) -> str:
    """One hash for the whole base, stable across folders with the same files."""

    digest = hashlib.sha256()
    for name in sorted(results):
        digest.update(f"{name}:{results[name]['sha256']}\n".encode())
    return digest.hexdigest()


def compare(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """The files that changed, appeared or vanished between two snapshots."""

    changed = [
        name
        for name in sorted(set(before) & set(after))
        if before[name]["sha256"] != after[name]["sha256"]
    ]
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    return {"changed": changed, "added": added, "removed": removed}


def check_unchanged(
    before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]
) -> dict[str, list[str]]:
    """Return the differences, or raise :class:`BaseChanged` when there are any."""

    diff = compare(before, after)
    if diff["changed"] or diff["added"] or diff["removed"]:
        parts = []
        for label, names in diff.items():
            if names:
                parts.append(f"{label}: {', '.join(names)}")
        raise BaseChanged(
            "the frozen base changed during the run ("
            + "; ".join(parts)
            + "). The run is not reproducible. Stop here and restore the base from its source."
        )
    return diff
