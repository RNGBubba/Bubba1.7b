"""Dataset registry, format check and the one delete guard.

A dataset is a reference to a folder the owner already has, or a managed copy
under ``datasets_root/managed``.  A reference is never deleted from disk.  The
guard is run when the source is registered and again immediately before a
delete, so no exception path reaches ``rmtree``.
"""

from __future__ import annotations

import csv
import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Iterator

from . import config
from .site_store import (
    SiteError,
    append_jsonl,
    file_sha256,
    now_iso,
    project_protected,
    read_json,
    site_root,
    slug,
    token,
    write_json,
)

_DATA_SUFFIXES = {".parquet", ".jsonl", ".json", ".txt", ".csv", ".arrow"}
_TEXT_FIELDS = ("text", "content", "completion")
_MESSAGE_FIELDS = ("messages", "conversation", "conversations")


def _registry_path() -> Path:
    return site_root() / "datasets.json"


def _load() -> list[dict[str, Any]]:
    payload = read_json(_registry_path(), {"items": []})
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict) and isinstance(payload.get("items"), list):
        return [item for item in payload["items"] if isinstance(item, dict)]
    return []


def _save(items: list[dict[str, Any]]) -> None:
    write_json(_registry_path(), {"schema": 1, "items": items, "updated_at": now_iso()})


def _files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []
    found: list[Path] = []
    try:
        for item in sorted(path.rglob("*")):
            try:
                if item.is_file() and item.suffix.lower() in _DATA_SUFFIXES:
                    found.append(item)
            except OSError:
                continue
    except OSError:
        return []
    return found


def _text_of(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return " ".join(parts)
    return ""


def normalise(row: Any) -> tuple[dict[str, Any] | None, str, list[str]]:
    """Return (row, format, issues) for one raw record."""

    if not isinstance(row, dict):
        return None, "unknown", ["a row is not an object"]
    for field in _MESSAGE_FIELDS:
        messages = row.get(field)
        if isinstance(messages, list) and messages:
            cleaned = []
            issues = []
            for message in messages:
                if not isinstance(message, dict):
                    issues.append("a message is not an object")
                    continue
                role = str(message.get("role") or "user")
                content = _text_of(message.get("content"))
                if content:
                    cleaned.append({"role": role, "content": content})
            if cleaned:
                return {"messages": cleaned}, "chat", issues
    for field in _TEXT_FIELDS:
        text = _text_of(row.get(field))
        if text.strip():
            return {"text": text}, "text", []
    if isinstance(row.get("prompt"), str) and isinstance(row.get("completion"), str):
        return {"text": f"{row['prompt']}\n{row['completion']}"}, "text", []
    return None, "unknown", ["no text or messages field"]


def _iter_rows(path: Path, limit: int = 20) -> Iterator[Any]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for index, line in enumerate(handle):
                if index >= limit:
                    break
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    reason = getattr(exc, "msg", str(exc))
                    yield {"__parse_error__": f"data line {index + 1} is not valid JSON ({reason})"}
    elif suffix == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            return
        if isinstance(payload, list):
            for row in payload[:limit]:
                yield row
        elif isinstance(payload, dict):
            for key in ("rows", "data", "items", "records"):
                if isinstance(payload.get(key), list):
                    for row in payload[key][:limit]:
                        yield row
                    return
            yield payload
    elif suffix == ".txt":
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for index, line in enumerate(handle):
                if index >= limit:
                    break
                if line.strip():
                    yield {"text": line.rstrip("\n")}
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            for index, row in enumerate(reader):
                if index >= limit:
                    break
                yield row
    elif suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore
        except ImportError:
            return
        table = pq.read_table(path)
        for row in table.slice(0, limit).to_pylist():
            yield row
    elif suffix == ".arrow":
        try:
            import pyarrow as pa  # type: ignore
        except ImportError:
            return
        with pa.memory_map(str(path), "r") as source:
            for row in pa.ipc.open_file(source).read_all().slice(0, limit).to_pylist():
                yield row


def inspect_source(path: Path, limit: int = 20) -> dict[str, Any]:
    if not path.exists():
        raise SiteError(
            404, "dataset_missing", f"The dataset folder is not there: {path}",
            action="Check the path, or import it again."
        )
    files = _files(path)
    if not files:
        raise SiteError(
            400, "dataset_format",
            f"No supported data file is in {path}. Supported: .parquet, .jsonl, .json, .txt, .csv, .arrow.",
            action="Add a supported file to the folder.",
        )
    rows: list[dict[str, Any]] = []
    fields: list[str] = []
    issues: list[str] = []
    detected = "unknown"
    chars = 0
    for file in files:
        for raw in _iter_rows(file, limit=limit):
            if isinstance(raw, dict) and "__parse_error__" in raw:
                issues.append(f"{file.name}: {raw['__parse_error__']}")
                continue
            row, kind, row_issues = normalise(raw)
            issues.extend(f"{file.name}: {issue}" for issue in row_issues)
            if row is None:
                continue
            if detected == "unknown":
                detected = kind
            rows.append(row)
            chars += sum(len(value) for value in row.values() if isinstance(value, str))
            if len(rows) >= limit:
                break
        if len(rows) >= limit:
            break
    if not rows:
        detail = issues[0] if issues else "the first row is not usable"
        raise SiteError(
            400, "dataset_format",
            f"The data cannot be used: {detail}.",
            action="Use a 'text' column or a 'messages' list with role and content.",
            details={"files": [item.name for item in files[:5]], "issues": issues[:5]},
        )
    return {
        "format": detected,
        "fields": sorted({key for row in rows for key in row}),
        "rows": rows[:limit],
        "sampled_rows": len(rows),
        "sample_chars": chars,
        "estimated_tokens": int(chars / 4),
        "token_estimate_source": "estimated from a character sample; not a tokenizer count",
        "issues": issues[:20],
        "files": [item.relative_to(path).as_posix() if path.is_dir() else item.name for item in files[:20]],
        "file_count": len(files),
        "bytes": sum(item.stat().st_size for item in files if item.exists()),
    }


def _find(dataset_id: str) -> dict[str, Any]:
    for item in _load():
        if item.get("id") == dataset_id:
            return item
    raise SiteError(404, "unknown_dataset", f"No dataset named {dataset_id!r}.", field="dataset_id")


def list_datasets(q: str = "") -> list[dict[str, Any]]:
    rows = _load()
    needle = q.strip().lower()
    if needle:
        rows = [
            row
            for row in rows
            if needle in str(row.get("name", "")).lower() or needle in str(row.get("path", "")).lower()
        ]
    return rows


def _source_for(item: dict[str, Any]) -> Path:
    raw = str(item.get("path") or "")
    if not raw:
        raise SiteError(400, "dataset_path", "This dataset has no path.", field="path")
    return Path(raw)


def preview(source: dict[str, Any] | None, dataset_id: str | None, limit: int = 20) -> dict[str, Any]:
    if dataset_id:
        item = _find(dataset_id)
        path = _source_for(item)
    elif source:
        raw = source.get("path")
        if not raw:
            raise SiteError(400, "dataset_path", "Give a dataset path.", field="source.path")
        path = Path(str(raw)).expanduser()
    else:
        raise SiteError(400, "dataset_source", "Choose a dataset or give a path.", field="source")
    limit = max(1, min(int(limit or 20), 20))
    return inspect_source(path, limit)


def import_source(
    path_value: str,
    *,
    mode: str = "reference",
    name: str | None = None,
    fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if mode not in {"reference", "copy"}:
        raise SiteError(400, "invalid_mode", "Import mode must be 'reference' or 'copy'.", field="mode")
    path = Path(str(path_value or "")).expanduser()
    if not path.is_absolute():
        path = (config.PROJECT / path).resolve()
    if not path.exists():
        raise SiteError(404, "dataset_missing", f"The folder is not there: {path}", field="path")
    protected, reason = project_protected(path)
    if protected:
        raise SiteError(403, "unsafe_path", f"The dataset was refused: {reason}.", field="path")
    inspected = inspect_source(path, limit=5)
    dataset_id = slug(f"{name or path.name}-{token()[:5]}")
    record: dict[str, Any] = {
        "id": dataset_id,
        "name": str(name or path.name),
        "path": str(path.resolve()),
        "format": inspected["format"],
        "fields": inspected["fields"],
        "bytes": inspected["bytes"],
        "sampled_rows": inspected["sampled_rows"],
        "estimated_tokens": inspected["estimated_tokens"],
        "token_estimate_source": inspected["token_estimate_source"],
        "managed": mode == "copy",
        "files": inspected["files"],
        "issues": inspected["issues"],
        "created_at": now_iso(),
        "sha256": file_sha256(path) if path.is_file() else None,
        "fields_override": fields or {},
    }
    if mode == "copy":
        target_root = (config.DATASETS / "managed").resolve()
        target = target_root / dataset_id
        source_bytes = record["bytes"] or 1
        free = config.free_bytes(config.DATASETS)
        if free and free < source_bytes + 100_000_000:
            raise SiteError(
                507, "not_enough_space",
                f"The copy needs about {source_bytes / 1e9:.2f} GB; {config.DATASETS} has {free / 1e9:.2f} GB free.",
                action="Free space, or import the folder by reference.",
                details={"needed_bytes": source_bytes, "free_bytes": free},
            )
        target_root.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(target)
        if path.is_dir():
            shutil.copytree(path, target)
        else:
            target.mkdir(parents=True)
            shutil.copy2(path, target / path.name)
        record["path"] = str(target)
        record["source_path"] = str(path.resolve())
        record["managed"] = True
        # The managed copy is now the thing a later delete may touch.  Run the
        # same guard again on the destination before writing the record.
        protected, reason = project_protected(target)
        if protected:
            shutil.rmtree(target, ignore_errors=True)
            raise SiteError(403, "unsafe_path", f"The managed copy was refused: {reason}.")
    items = _load()
    items.append(record)
    _save(items)
    return record


def delete(dataset_id: str, *, delete_files: bool = False, confirm: bool = False) -> dict[str, Any]:
    if not confirm:
        raise SiteError(400, "confirm_required", "Confirm the delete first.", field="confirm")
    items = _load()
    item = next((row for row in items if row.get("id") == dataset_id), None)
    if item is None:
        raise SiteError(404, "unknown_dataset", f"No dataset named {dataset_id!r}.")
    path = _source_for(item)
    managed = bool(item.get("managed"))
    if delete_files and not managed:
        raise SiteError(
            409, "delete_requires_managed",
            "This is a reference dataset. Its folder is not the site's; only the registry entry can be forgotten.",
            action="Delete without removing files, or import a managed copy.",
        )
    protected, reason = project_protected(path)
    if managed and protected:
        raise SiteError(403, "unsafe_path", f"The delete was refused: {reason}.")
    deleted = 0
    if delete_files:
        managed_root = (config.DATASETS / "managed").resolve()
        try:
            resolved = path.resolve()
        except OSError as exc:
            raise SiteError(403, "unsafe_path", f"The delete was refused: {exc}") from None
        if not (resolved == managed_root or resolved.is_relative_to(managed_root)):
            raise SiteError(
                409, "delete_requires_managed",
                "The managed copy is not inside datasets_root/managed; it was not deleted.",
            )
        # Own folder only: a hand-edited registry entry may not point at another
        # managed dataset's folder and delete it.
        expected = (managed_root / str(item.get("id"))).resolve()
        if resolved != expected:
            raise SiteError(
                403, "not_own_folder",
                "The registry entry does not point at its own managed folder; nothing was deleted.",
                action="Forget the entry, or import the dataset again.",
            )
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            deleted = 1
    items = [row for row in items if row.get("id") != dataset_id]
    _save(items)
    append_jsonl(
        site_root() / "audit" / "deletes.jsonl",
        {
            "id": dataset_id,
            "path": str(path),
            "bytes": int(item.get("bytes") or 0),
            "time": now_iso(),
            "delete_files": bool(delete_files),
            "result": "removed" if deleted else "forgotten",
        },
    )
    return {"removed": dataset_id, "files_deleted": bool(deleted), "forgotten": not deleted}


def search(q: str, limit: int = 20) -> dict[str, Any]:
    query = q.strip()
    if not query:
        raise SiteError(400, "missing_query", "Type a dataset name to search.", field="q")
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise SiteError(503, "hub_missing", "The Hugging Face client is not installed.") from None
    try:
        api = HfApi()
        found = api.list_datasets(search=query, limit=max(1, min(int(limit), 50)))
        items = []
        for item in found:
            items.append(
                {
                    "repo": getattr(item, "id", ""),
                    "downloads": getattr(item, "downloads", 0) or 0,
                    "likes": getattr(item, "likes", 0) or 0,
                    "updated_at": str(getattr(item, "last_modified", "") or ""),
                }
            )
    except Exception as exc:  # noqa: BLE001 - network and hub errors are one plain 502
        raise SiteError(
            502, "upstream_failed", f"Hugging Face search failed: {type(exc).__name__}: {exc}",
            action="Check the network and try again.",
        ) from None
    return {"items": items}


def info(repo: str) -> dict[str, Any]:
    if not repo.strip():
        raise SiteError(400, "missing_repo", "Give a Hugging Face dataset name.", field="repo")
    try:
        from huggingface_hub import HfApi
    except ImportError:
        raise SiteError(503, "hub_missing", "The Hugging Face client is not installed.") from None
    try:
        card = HfApi().dataset_info(repo)
    except Exception as exc:  # noqa: BLE001
        raise SiteError(
            502, "upstream_failed", f"Hugging Face information failed: {type(exc).__name__}: {exc}",
        ) from None
    return {
        "repo": repo,
        "downloads": getattr(card, "downloads", 0) or 0,
        "likes": getattr(card, "likes", 0) or 0,
        "tags": list(getattr(card, "tags", []) or []),
        "siblings": [getattr(item, "rfilename", "") for item in (getattr(card, "siblings", []) or [])][:50],
    }


def download(payload: dict[str, Any]) -> None:
    """The download worker is not built this pass; say so plainly."""

    raise SiteError(
        503,
        "download_not_built",
        "Download from Hugging Face is not built in this pass. Nothing was downloaded.",
        action="Download the dataset with its own tool, then use Import folder.",
    )


def cleanup_stale_jobs() -> None:
    """The registry has no worker state, so there is nothing to clean."""

    return None
