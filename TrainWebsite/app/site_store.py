"""Shared storage, settings and errors for the rebuilt site.

The rebuilt pages never read a page's private file shape.  They read the small
records defined here and in the sibling ``site_*`` modules.  Everything this
module writes stays under ``TrainWebsite/data/site``; the old site's data and
`data/eval` are not touched.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config

SITE_DATA_NAME = "site"
LEGACY_STATES = {
    "completed": "finished",
    "cancelled": "stopped",
    "canceled": "stopped",
    "error": "failed",
}
STATES = (
    "queued",
    "starting",
    "running",
    "stopping",
    "stopped",
    "failed",
    "interrupted",
    "finished",
    "adopted",
)
TERMINAL = frozenset({"stopped", "failed", "interrupted", "finished"})
LIVE = frozenset({"starting", "running", "stopping", "adopted"})
JOB_KINDS = frozenset(
    {"train", "export", "download", "eval", "dashboard", "capture", "code_task", "doctor", "serve"}
)
_LOCK = threading.RLock()


class SiteError(Exception):
    """An error with one shape, a plain sentence and a next action."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        action: str = "",
        field: str | None = None,
        details: dict[str, Any] | None = None,
        reason: str = "",
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = code
        self.message = message
        self.action = action
        self.field = field
        self.details = details or {}
        self.reason = reason

    def payload(self, request_id: str) -> dict[str, Any]:
        error = {
            "code": self.code,
            "message": self.message,
            "action": self.action,
            "field": self.field,
            "details": self.details,
        }
        if self.reason:
            # The export route uses this short code so the page can choose the
            # right sentence without parsing a long message.
            error["reason"] = self.reason
        return {"error": error, "request_id": request_id}


def request_id() -> str:
    return "req-" + uuid.uuid4().hex[:10]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _as_path(value: str | os.PathLike[str] | None, default: Path) -> Path:
    if value is None or str(value).strip() == "":
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else config.PROJECT / path


def site_root() -> Path:
    """The one writable folder for rebuilt-site records."""

    return _as_path(os.environ.get("BUBBA_SITE_DATA"), config.DATA / SITE_DATA_NAME)


def data_dir(*parts: str) -> Path:
    path = site_root().joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> None:
    """Atomic JSON write; a reader never sees half a record."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()


def slug(value: str, limit: int = 80) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip()).strip(".-_")
    return (text[:limit] or "item").lower()


def token() -> str:
    return uuid.uuid4().hex[:8]


def settings_path() -> Path:
    return site_root() / "settings.json"


DEFAULT_SETTINGS: dict[str, Any] = {
    "schema": 1,
    "ui": {"theme": "dark"},
    "training": {
        "context": 8192,
        "context_max": 32768,
        "batch_size": 1,
        "grad_accum": 1,
        "merge_policy": "finished_only",
    },
    "code": {"max_edit_bytes": 200_000, "max_view_bytes": 2_000_000},
    "chat": {"tools": True, "tool_folder": "toolbox"},
    "server": {"host": "127.0.0.1", "port": 8765, "model_port": 8000},
}


def _merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    result = json.loads(json.dumps(base))
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def settings() -> dict[str, Any]:
    stored = read_json(settings_path(), {})
    if not isinstance(stored, dict):
        stored = {}
    payload = _merge(DEFAULT_SETTINGS, stored)
    payload["paths"] = config.paths_payload()
    payload["server"]["host"] = "127.0.0.1"
    payload["training"]["merge_policy"] = "finished_only"
    # A page may ask; it may never widen the two decisions this pass fixed.
    payload["training"]["context_max"] = 32768
    return payload


def update_settings(update: dict[str, Any]) -> dict[str, Any]:
    for key in ("training", "code", "ui"):
        if key in update and not isinstance(update[key], dict):
            raise SiteError(400, "invalid_setting", f"{key} must be an object", field=key)
    if "training" in update:
        training = update["training"]
        context = training.get("context")
        if context is not None:
            try:
                number = int(context)
            except (TypeError, ValueError):
                raise SiteError(
                    400, "invalid_context", "Training context must be a whole number.",
                    field="training.context", action="Use 4096 to 32768.",
                ) from None
            if number < 4096 or number > 32768:
                raise SiteError(
                    400, "invalid_context",
                    "Training context must be between 4,096 and 32,768.",
                    field="training.context", action="Use 8,192 unless the card has spare memory.",
                    details={"min": 4096, "max": 32768},
                )
            training["context"] = number
    stored = read_json(settings_path(), {})
    if not isinstance(stored, dict):
        stored = {}
    merged = _merge(_merge(DEFAULT_SETTINGS, stored), update)
    # These are not settings: they are decisions for this rebuild.
    merged.setdefault("training", {})
    merged["training"]["merge_policy"] = "finished_only"
    merged["training"]["context_max"] = 32768
    merged.setdefault("server", {})["host"] = "127.0.0.1"
    write_json(settings_path(), merged)
    return settings()


def set_folder(key: str, value: str) -> dict[str, Any]:
    from . import config as cfg

    if key == "model_roots":
        raw = str(value or "").split(os.pathsep)
        roots = [item.strip() for item in raw if item.strip()]
        if not roots:
            raise SiteError(400, "invalid_folder", "Give at least one model folder.", field=key)
        try:
            updated = cfg.save_paths({"model_roots": roots})
        except (OSError, ValueError) as exc:
            raise SiteError(400, "invalid_folder", str(exc), field=key) from None
    else:
        if key not in cfg.PATHS_KEYS:
            raise SiteError(400, "unknown_folder", f"Unknown folder setting: {key}", field=key)
        try:
            updated = cfg.save_paths({key: value})
        except (OSError, ValueError) as exc:
            raise SiteError(400, "invalid_folder", str(exc), field=key) from None
    payload = settings()
    payload["paths"] = updated
    return payload


def project_protected(path: Path | str) -> tuple[bool, str]:
    """True when a path may never be deleted or registered as a source.

    The guard is deliberately broader than the dataset root: the whole app
    install, every runtime folder and every configured model/tool root.  A
    candidate that is an ancestor of any of them is refused too.  It is used
    before a registry entry is written and again before a delete.
    """

    try:
        candidate = Path(path).resolve()
        project = config.PROJECT.resolve()
    except OSError as exc:
        return True, f"the path cannot be resolved: {exc}"
    if candidate == candidate.anchor or candidate.parent == candidate:
        return True, "a drive root is never a dataset"
    if candidate == project or candidate.is_relative_to(project):
        return True, f"{candidate} is inside the site install; use a folder outside it"
    if project.is_relative_to(candidate):
        return True, f"{candidate} contains the site install"
    runtime = [
        config.DATA,
        config.RUNS,
        config.OUT_EXPORTS,
        config.LOGS,
        config.PROJECT / "store",
        config.PROJECT / "snapshots",
        config.PROJECT / "reports",
        config.PROJECT / "tools",
    ]
    for root in runtime:
        try:
            root = root.resolve()
        except OSError:
            continue
        if candidate == root or candidate.is_relative_to(root):
            return True, f"{candidate} is inside a site runtime folder ({root})"
        if root.is_relative_to(candidate):
            return True, f"{candidate} contains a site runtime folder ({root})"
    for root in [*config.MODEL_ROOTS, config.SNAPSHOTS, config.GGUF, config.TOKEN_CACHE, config.EVALSCOPE]:
        try:
            root = root.resolve()
        except OSError:
            continue
        if candidate == root or candidate.is_relative_to(root):
            return True, f"{candidate} is inside a model or tool folder ({root})"
    return False, ""


def file_sha256(path: Path, chunk: int = 1024 * 1024) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def human_bytes(value: int | float | None) -> str:
    number = float(value or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(number) < 1000 or unit == "TB":
            return f"{number:.1f} {unit}" if unit != "B" else f"{int(number)} B"
        number /= 1000
    return f"{number:.1f} TB"
