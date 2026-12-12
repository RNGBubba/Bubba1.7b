"""Read a dataset folder the owner already has, in place.

A downloaded dataset is zstd parquet shards in ``<id>/shards``. A folder the
owner already has is anything else: nested ``.jsonl``, ``.json``, ``.csv`` or
``.parquet`` files under any folder name, on any drive. This module is the one
place that knows both layouts, so the scan on the dataset page and the trainer
see the same rows in the same order.

Nothing here writes: the folder stays where it is and nothing is copied.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

PARQUET = ".parquet"
TEXT_SUFFIXES = {".jsonl", ".json", ".csv", ".tsv"}
SUFFIXES = {PARQUET} | TEXT_SUFFIXES
# Caches hold copies, not rows: a Hugging Face cache can be 60 GB of blobs that
# duplicate the files beside it, and an assets folder holds images.
SKIP_DIRS = {"_cache", ".cache", "cache", "__pycache__", ".git", ".hg", "node_modules", "assets"}
# A 60 GB jsonl folder cannot be counted line by line on every page load, so a
# scan reads at most this much of the whole folder and works out the rest from
# the bytes it read. Parquet never needs a read: its footer holds the count.
COUNT_BUDGET_BYTES = 256 * 1024 * 1024
# A .json file is read into memory whole, so it is only accepted below this size.
# A larger one is refused with plain words instead of a MemoryError mid-run.
JSON_MAX_BYTES = 512 * 1024 * 1024
PREVIEW_CHARS = 400
PREVIEW_ROWS = 3

CHAT_KEYS = ("messages", "conversations", "conversation")
TEXT_KEYS = (
    "text",
    "content",
    "story",
    "document",
    "article",
    "body",
    "raw_content",
    "transcript",
    "passage",
    "abstract",
    "code",
    "problem",
)
PROMPT_KEYS = ("instruction", "question", "query", "prompt", "input", "problem", "task")
OUTPUT_KEYS = ("output", "answer", "response", "completion", "solution", "response_a")


def data_files(folder: str | Path) -> list[Path]:
    """Every row file under one folder, in a stable order.

    A downloaded dataset keeps its shards in ``shards/``; that folder wins so an
    imported copy of a download is not read twice through ``_cache``.
    """

    root = Path(folder)
    if not root.is_dir():
        return []
    shards = root / "shards"
    if shards.is_dir():
        found = sorted(shards.glob("*.parquet"))
        if found:
            return found
    files: list[Path] = []
    # ``os.walk`` with ``followlinks=False``: a junction or a symbolic link is a
    # door out of the chosen folder. A folder that links to itself once read the
    # same rows 32 times and took 32 s; a link to another drive read a folder the
    # owner never chose. Neither is a dataset row.
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [
            name
            for name in dirnames
            if name not in SKIP_DIRS and not _link_like(os.path.join(dirpath, name))
        ]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() not in SUFFIXES or _link_like(path):
                continue
            files.append(path)
    return sorted(files)


def _link_like(path: str | Path) -> bool:
    """True for a symbolic link, a Windows junction, or anything that resolves away."""

    try:
        if os.path.islink(path):
            return True
        is_junction = getattr(os.path, "isjunction", None)
        if is_junction is not None and is_junction(path):
            return True
        return os.path.realpath(path) != os.path.abspath(path)
    except OSError:
        return True


def format_of(files: list[Path]) -> str:
    kinds = sorted({path.suffix.lower().lstrip(".") for path in files})
    if not kinds:
        return "none"
    return kinds[0] if len(kinds) == 1 else "mixed"


def _chat_messages(value: Any) -> list[dict[str, str]] | None:
    if not value:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, list):
        return None
    out: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or item.get("from") or "user")
        content = item.get("content", item.get("value", ""))
        if isinstance(content, list):
            content = " ".join(
                str(part.get("text", part)) if isinstance(part, dict) else str(part)
                for part in content
            )
        out.append({"role": role, "content": str(content)})
    return out or None


def _first_text(row: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list) and value and isinstance(value[0], str):
            return "\n".join(str(item) for item in value if isinstance(item, str))
    return None


def normalise(row: Any, text_field: str | None = None) -> dict[str, Any] | None:
    """One row of any folder as the two columns the trainer reads.

    Chat columns win, then the named text field, then a known text column, then
    an instruction/answer pair. A row that gives none of these is skipped, so a
    labels-only record cannot be trained on as if it were prose.
    """

    if not isinstance(row, dict):
        return None
    for key in CHAT_KEYS:
        messages = _chat_messages(row.get(key))
        if messages:
            tools = row.get("tools")
            return {
                "text": None,
                "messages": messages,
                "tools": json.dumps(tools) if isinstance(tools, (dict, list)) else tools,
            }
    if text_field:
        value = row.get(text_field)
        if isinstance(value, str) and value.strip():
            return {"text": value, "messages": None, "tools": None}
    text = _first_text(row, TEXT_KEYS)
    if text:
        return {"text": text, "messages": None, "tools": None}
    prompt = _first_text(row, PROMPT_KEYS)
    answer = _first_text(row, OUTPUT_KEYS)
    if prompt and answer:
        return {
            "text": f"{prompt.strip()}\n\n{answer.strip()}",
            "messages": None,
            "tools": None,
        }
    return None


def _json_records(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        # A wrapper such as {"data": [...]} is common; the first list of dicts wins.
        for item in value.values():
            if isinstance(item, list) and item and isinstance(item[0], dict):
                return [row for row in item if isinstance(row, dict)]
    return []


def iter_records(path: str | Path, limit: int | None = None) -> Iterator[dict[str, Any]]:
    """Yield the raw records of one file, whatever its format."""

    path = Path(path)
    suffix = path.suffix.lower()
    produced = 0
    if suffix == PARQUET:
        reader = pq.ParquetFile(path)
        for batch in reader.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                yield row
                produced += 1
                if limit is not None and produced >= limit:
                    return
        return
    if suffix in {".jsonl", ".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            if suffix == ".jsonl":
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    yield row
                    produced += 1
                    if limit is not None and produced >= limit:
                        return
            else:
                for row in csv.DictReader(handle, delimiter=delimiter):
                    yield dict(row)
                    produced += 1
                    if limit is not None and produced >= limit:
                        return
        return
    if suffix == ".json":
        try:
            if path.stat().st_size > JSON_MAX_BYTES:
                return
            payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            return
        for row in _json_records(payload)[: limit if limit is not None else None]:
            yield row


def known_rows(path: str | Path) -> int | None:
    """The row count straight from a parquet footer, with no read of the data."""

    path = Path(path)
    if path.suffix.lower() != PARQUET:
        return None
    try:
        return pq.ParquetFile(path).metadata.num_rows
    except Exception:  # noqa: BLE001 - one bad file must not stop a scan
        return None


def count_rows(path: str | Path, budget: int = COUNT_BUDGET_BYTES) -> tuple[int, bool, int]:
    """Rows in one file, whether that is exact, and the bytes read to know it.

    Parquet carries the count in its footer, so that is exact and instant. A
    text file is counted line by line up to ``budget``; past that the rest is
    worked out from the bytes read, and the caller says it is estimated.
    """

    path = Path(path)
    exact = known_rows(path)
    if exact is not None:
        return exact, True, 0
    suffix = path.suffix.lower()
    try:
        size = path.stat().st_size
    except OSError:
        return 0, False, 0
    if size == 0:
        return 0, True, 0
    if suffix == ".json":
        # A pretty-printed array has one field a line: a line count called 3
        # records 11 rows and was marked exact. Parse it, or say it is unknown.
        if size > JSON_MAX_BYTES:
            return 0, False, 0
        try:
            payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            return 0, False, size
        return len(_json_records(payload)), True, size
    if suffix in {".csv", ".tsv"}:
        counted, read = _count_csv(path, min(size, max(1, int(budget))))
        if counted is None:
            return 0, False, read
        rows, read = counted
        if read >= size:
            return rows, True, read
        return max(rows, int(round(rows * size / read))), False, read
    read = 0
    rows = 0
    limit = min(size, max(0, int(budget)))
    if limit <= 0:
        # The folder budget is spent: one quick pass over the head still gives
        # a real bytes-per-row for the caller to extrapolate with.
        limit = min(size, 4 * 1024 * 1024)
    try:
        with path.open("rb") as handle:
            for line in handle:
                read += len(line)
                if line.strip():
                    rows += 1
                if read >= limit:
                    break
    except OSError:
        return 0, False, 0
    if read >= size or rows == 0:
        return rows, True, read
    return max(rows, int(round(rows * size / read))), False, read


def _count_csv(path: Path, limit: int) -> tuple[tuple[int, int] | None, int]:
    """CSV records inside ``limit`` bytes, with the header not counted as a row."""

    read = 0
    lines: list[str] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            for line in handle:
                lines.append(line)
                read += len(line.encode("utf-8", errors="replace"))
                if read >= limit:
                    break
    except OSError:
        return None, read
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    reader = csv.reader(lines, delimiter=delimiter)
    rows = -1  # the header line is not a row
    try:
        for _row in reader:
            rows += 1
    except csv.Error:
        return None, read
    return (max(rows, 0), read), read


def scan(folder: str | Path, preview_rows: int = PREVIEW_ROWS) -> dict[str, Any]:
    """What the folder holds: files, size, format, rows and a first-line preview.

    Never raises for a missing, empty or unreadable folder: it says what is
    wrong in ``error`` so the page can show plain words.
    """

    path = Path(str(folder or "")).expanduser()
    result: dict[str, Any] = {
        "path": str(path),
        "name": path.name,
        "exists": path.is_dir(),
        "readable": False,
        "files": 0,
        "bytes": 0,
        "format": "none",
        "rows": 0,
        "rows_exact": True,
        "preview": [],
        "text_field": None,
        "error": None,
    }
    if not str(folder or "").strip():
        result["error"] = "No folder given."
        return result
    if not path.is_dir():
        result["error"] = f"This folder does not exist: {path}"
        return result
    try:
        files = data_files(path)
    except OSError as exc:
        result["error"] = f"This folder cannot be read: {exc}"
        return result
    if not files:
        result["error"] = "No .parquet, .jsonl, .json or .csv files are in this folder or under it."
        return result
    result["readable"] = True
    result["files"] = len(files)
    result["format"] = format_of(files)
    sizes = 0
    rows = 0
    exact = True
    budget = COUNT_BUDGET_BYTES
    # One budget for the whole folder, not one per file: a 60 GB folder of 500
    # jsonl files would otherwise read every byte before it could answer.
    sampled_bytes = 0
    sampled_rows = 0
    unsampled: list[int] = []
    for path_one in files:
        try:
            size_one = path_one.stat().st_size
        except OSError:
            continue
        sizes += size_one
        known = known_rows(path_one)
        if known is not None:
            rows += known
            sampled_bytes += size_one
            sampled_rows += known
            continue
        if budget <= 0:
            unsampled.append(size_one)
            exact = False
            continue
        counted, one_exact, read = count_rows(path_one, budget)
        budget -= read
        rows += counted
        sampled_bytes += size_one
        sampled_rows += counted
        exact = exact and one_exact
    if unsampled:
        if sampled_rows > 0 and sampled_bytes > 0:
            per_byte = sampled_rows / sampled_bytes
            rows += int(round(sum(unsampled) * per_byte))
        exact = False
    result["bytes"] = sizes
    result["rows"] = max(rows, 0)
    result["rows_exact"] = exact
    preview: list[str] = []
    for path_one in files:
        if len(preview) >= preview_rows:
            break
        for record in iter_records(path_one, limit=preview_rows - len(preview) + 1):
            row = normalise(record)
            if row is None:
                continue
            text = row.get("text")
            if not text:
                messages = row.get("messages") or []
                text = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages)
            preview.append(str(text)[:PREVIEW_CHARS])
            if len(preview) >= preview_rows:
                break
    result["preview"] = preview
    if not preview:
        # A file that holds no text, chat or instruction row is not a dataset.
        result["readable"] = False
        result["error"] = (
            "No usable rows: the files have no text, chat or instruction/answer field."
        )
    return result
