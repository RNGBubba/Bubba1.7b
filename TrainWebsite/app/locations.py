"""Where the big folders are, and how the page changes one safely.

One entry per setting in ``configs/paths.json``: models, datasets, snapshots and
the GGUF cache. Each entry reports the folder, whether it is there, how much it
holds and how much free space the drive has, so the page can say what is wrong
in plain words and ask for a new folder instead of failing.
"""

from __future__ import annotations

import os
import stat
import string
import threading
import time
from pathlib import Path
from typing import Any

from . import config

_TTL = 30.0
_CACHE: dict[str, tuple[float, tuple[int, int]]] = {}
_CACHE_LOCK = threading.Lock()


def _path_for(key: str) -> Path:
    if key == "model_roots":
        return config.MODEL_ROOTS[0]
    return {
        "datasets_root": config.DATASETS,
        "snapshots_root": config.SNAPSHOTS,
        "gguf_root": config.GGUF,
        "token_cache_root": config.TOKEN_CACHE,
        "evalscope_root": config.EVALSCOPE,
        "backup_root": config.BACKUP,
    }[key]


def _readable(path: Path) -> tuple[bool, str | None]:
    if not path.is_dir():
        return False, None
    try:
        with os.scandir(path) as entries:
            next(entries, None)
    except PermissionError:
        return False, "This folder cannot be read: permission denied."
    except OSError as exc:
        return False, f"This folder cannot be read: {exc}"
    return True, None


def _used(path: Path) -> tuple[int, int]:
    """Bytes and file count under one folder, cached for 30 s.

    A 100 GB folder of a few thousand files takes a second or two to walk, and
    the page asks on every visit, so the answer is kept briefly.
    """

    key = str(path)
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None and now - cached[0] < _TTL:
            return cached[1]
    size = 0
    files = 0
    try:
        for root, _dirs, names in os.walk(path):
            for name in names:
                try:
                    size += os.stat(os.path.join(root, name)).st_size
                    files += 1
                except OSError:
                    continue
    except OSError:
        pass
    with _CACHE_LOCK:
        _CACHE[key] = (now, (size, files))
    return size, files


def _free_for(path: Path) -> int:
    """Free space on the drive that holds ``path``, or its nearest parent."""

    probe = path
    for _ in range(6):
        if probe.exists():
            return config.free_bytes(probe)
        if probe.parent == probe:
            break
        probe = probe.parent
    return 0


def entry(key: str) -> dict[str, Any]:
    path = _path_for(key)
    exists = path.is_dir()
    readable, error = _readable(path)
    if not exists:
        error = f"This folder is missing: {path}. Pick a new one."
    size, files = _used(path) if readable else (0, 0)
    return {
        "key": key,
        "label": config.PATH_LABELS.get(key, key),
        "note": config.PATH_NOTES.get(key, ""),
        "path": str(path),
        "drive": path.drive or str(path),
        "exists": exists,
        "readable": readable,
        "files": files,
        "bytes": size,
        "free": _free_for(path),
        "error": error,
        "extra_roots": [str(item) for item in config.MODEL_ROOTS[1:]]
        if key == "model_roots"
        else [],
    }


def drives() -> list[str]:
    """The drives this machine has, so the page can offer them and not guess."""

    found: list[str] = []
    if os.name == "nt":
        for letter in string.ascii_uppercase:
            root = Path(f"{letter}:/")
            try:
                if root.is_dir():
                    found.append(str(root))
            except OSError:
                continue
    else:
        found.append("/")
        home = Path.home()
        if home.is_dir():
            found.append(str(home))
    return found


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def status() -> dict[str, Any]:
    return {
        "items": [entry(key) for key in config.PATHS_KEYS],
        "drives": drives(),
        "project": str(config.PROJECT),
        "file": str(config.PATHS_FILE),
    }


def _writable_parent(path: Path) -> str | None:
    """A complaint when a new folder cannot be made here, else None."""

    parent = path.parent
    for _ in range(6):
        if parent.is_dir():
            try:
                mode = parent.stat().st_mode
                if not os.access(parent, os.W_OK) or not mode & stat.S_IWRITE:
                    return f"There is no write permission in {parent}."
            except OSError as exc:
                return f"This folder cannot be used: {exc}"
            return None
        if parent.parent == parent:
            break
        parent = parent.parent
    return f"This folder does not exist and cannot be made: {path}"


def set_path(key: str, raw: str) -> dict[str, Any]:
    """Point one setting at a new folder. Missing folders are made when allowed."""

    if key not in config.PATHS_KEYS:
        raise ValueError(f"unknown path setting: {key}")
    text = str(raw or "").strip().strip('"')
    if not text:
        raise ValueError("Give a folder path.")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = config.PROJECT / path
    if path.exists() and not path.is_dir():
        raise ValueError(f"This is a file, not a folder: {path}")
    if not path.is_dir():
        complaint = _writable_parent(path)
        if complaint:
            raise ValueError(complaint)
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise ValueError(f"This folder cannot be made: {exc}") from exc
    if key == "model_roots":
        roots = [str(item) for item in config.MODEL_ROOTS[1:]]
        config.save_paths(
            {"model_roots": [str(path), *[item for item in roots if item != str(path)]]}
        )
    else:
        config.save_paths({key: str(path)})
    clear_cache()
    return entry(key)
