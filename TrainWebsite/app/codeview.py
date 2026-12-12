"""The Code page backend: file tree, windowed viewer, change log, save, revert.

The page is three panes: a tree, a viewer/editor and an AI panel. This module is
the only thing the routes call. Every path goes through :mod:`.codeguard`, so a
write can never land outside the chosen folder, on a binary file, on a link, or
in a folder this feature does not touch.

The viewer is windowed: a request asks for a range of lines and gets only that
range, so a 5,000-line file costs 300 lines on the wire and the page renders what
is on screen. The change log merges two sources: the write steps of every agent
task in ``data/code-log/<task>.json``, and the owner's own editor saves, which
live in ``data/code-log/edits.json``. A revert is a real write: it goes through
the same guard, and it is written to the same log as a change of its own.
"""

from __future__ import annotations

import difflib
import logging
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from . import codeguard, codetask, config

LOG = logging.getLogger("trainwebsite.codeview")

# One window of the viewer.
VIEW_LINES = 300
# A viewer that will read a bigger file than this is a viewer that freezes: say
# no in plain words instead.
MAX_VIEW_BYTES = 4_000_000
# Same ceiling as a task write, so the editor cannot do what the agent cannot.
MAX_EDIT_BYTES = codeguard.MAX_WRITE_BYTES
# A whole file inside a JSON string is a long answer. The agent loop's budget
# (140 tokens) is one small action, and using it here cut every proposal short
# before its closing brace, which the page then showed as "no complete JSON".
PROPOSE_TOKENS = 3072
PROPOSE_ROOM = 320
# A revert needs the old text. An entry that would hold more than this keeps no
# copy, and the revert says so instead of guessing.
MAX_STORED_BEFORE = 40_000
MAX_EDITS = 200
MAX_INSTRUCTION = 2_000
MAX_DIFF_CHARS = 60_000
EDIT_KINDS = ("you", "agent", "revert")
HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")

PROPOSE_PROMPT = """You edit ONE file. Answer with the whole new file text and nothing else.
Start the answer with this exact line:
---8<--- FILE
Then write the whole file, exactly as it must be saved, with every newline real.
End it with this exact line:
---8<--- END
Rules:
- Write the whole file, not a patch.
- Change only what the request asks for. Keep every other line as it is.
- No JSON, no prose, no Markdown fences, nothing before the first marker or after the last one.
"""
# The marker form needs no escaping, so a small model that cannot escape quotes
# inside a JSON string still answers. The JSON object is the second try.
MARK_BEGIN = "---8<--- FILE"
MARK_END = "---8<--- END"
PROPOSE_JSON_PROMPT = """You edit ONE file. Answer with ONE JSON object and nothing else.
{"action": "write", "path": "<the same path you were given>", "content": "<the whole new file text>"}
Rules:
- Write the whole file, not a patch.
- Change only what the request asks for. Keep the rest byte for byte.
- No prose, no Markdown fences, no other action.
"""


# ------------------------------------------------------------------- the folder
def root_of(folder: str) -> Path:
    """The chosen folder as a real path, or a plain 400."""

    try:
        return codeguard.resolve_root(folder)
    except codeguard.GuardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def marked_text(reply: str) -> str | None:
    """The file text between the two marker lines, or None when they are absent."""

    body = str(reply or "").replace("\r\n", "\n").replace("\r", "\n")
    start = body.find(MARK_BEGIN)
    if start < 0:
        return None
    rest = body[start + len(MARK_BEGIN) :]
    end = rest.rfind(MARK_END)
    if end < 0:
        return None
    text = rest[:end]
    if text.startswith("\n"):
        text = text[1:]
    if text.endswith("\n"):
        text = text[:-1]
    return text if text.strip() else None


def _clip(text: Any, limit: int) -> str:
    value = str(text or "")
    return value if len(value) <= limit else value[:limit] + "…"


def _same_folder(left: Any, right: Path) -> bool:
    text = str(left or "").strip()
    if not text:
        return False
    try:
        return Path(text).resolve() == right
    except OSError:
        return False


# ------------------------------------------------------------------ the viewer
def _is_text(data: bytes) -> bool:
    return b"\x00" not in data[: codeguard.TEXT_SNIFF_BYTES]


def read_window(root: Path, raw: str, start: int = 0, count: int = VIEW_LINES) -> dict[str, Any]:
    """Lines ``start`` .. ``start+count`` of one text file, and the line count.

    The whole file is read once to know how many lines it has, but only the
    requested range is returned. A binary file and a file past the viewer's
    ceiling are refused with a sentence the page can show.
    """

    try:
        path = codeguard.resolve_inside(root, raw)
    except codeguard.GuardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if not path.is_file():
        raise HTTPException(status_code=400, detail=f"{codeguard.display(raw)} is not a file")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise HTTPException(
            status_code=400, detail=f"cannot read {codeguard.display(raw)}: {exc}"
        ) from None
    if size > MAX_VIEW_BYTES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{codeguard.display(raw)} is {size:,} bytes. This viewer stops at "
                f"{MAX_VIEW_BYTES:,} bytes; open it in another editor."
            ),
        )
    try:
        with path.open("rb") as handle:
            if not _is_text(handle.read(codeguard.TEXT_SNIFF_BYTES)):
                raise HTTPException(
                    status_code=400,
                    detail=f"{codeguard.display(raw)} looks like a binary file; this page edits text only",
                )
    except OSError as exc:
        raise HTTPException(
            status_code=400, detail=f"cannot read {codeguard.display(raw)}: {exc}"
        ) from None
    first = max(0, int(start))
    want = max(1, min(int(count), 2_000))
    lines: list[str] = []
    total = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            for index, line in enumerate(handle):
                total = index + 1
                if first <= index < first + want:
                    lines.append(line.rstrip("\r\n"))
    except OSError as exc:
        raise HTTPException(
            status_code=400, detail=f"cannot read {codeguard.display(raw)}: {exc}"
        ) from None
    if total == 0:
        lines = []
    return {
        "path": codeguard.display(path.relative_to(root)),
        "start": first,
        "count": len(lines),
        "lines": lines,
        "total": total,
        "bytes": size,
        "more": first + len(lines) < total,
    }


def tree(root: Path, raw: str = ".") -> dict[str, Any]:
    """One folder level, folders first, blocked names left out."""

    try:
        found = codeguard.list_folder(root, raw)
    except codeguard.GuardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {"path": found["path"], "entries": found["entries"]}


# -------------------------------------------------------------------- the diff
def _lf(text: str) -> str:
    """Line endings are not a change: a diff compares text, not CRLF."""

    return text.replace("\r\n", "\n").replace("\r", "\n")


def unified(before: str, after: str, path: str) -> str:
    text = "".join(
        difflib.unified_diff(
            _lf(before).splitlines(keepends=True),
            _lf(after).splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )
    return _clip(text, MAX_DIFF_CHARS)


def counts(before: str, after: str) -> tuple[int, int]:
    """Lines added and removed, the numbers a change row shows."""

    added = removed = 0
    for line in difflib.unified_diff(
        _lf(before).splitlines(), _lf(after).splitlines(), lineterm=""
    ):
        if line.startswith(("+++", "---")):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def diff_counts(diff_text: str) -> tuple[int, int]:
    """Added and removed line counts read back from a stored diff."""

    added = removed = 0
    for line in str(diff_text or "").splitlines():
        if line.startswith(("+++", "---")):
            continue
        if line.startswith("+"):
            added += 1
        elif line.startswith("-"):
            removed += 1
    return added, removed


def hunks(diff_text: str) -> list[dict[str, Any]]:
    """The diff as rows for the page: one hunk at a time, with its start lines."""

    rows: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in str(diff_text or "").splitlines():
        if line.startswith(("+++", "---")):
            continue
        match = HUNK.match(line)
        if match:
            current = {
                "header": line,
                "old_start": int(match.group(1)),
                "new_start": int(match.group(2)),
                "lines": [],
            }
            rows.append(current)
            continue
        if current is None:
            continue
        if line.startswith("+"):
            current["lines"].append({"kind": "add", "text": line[1:]})
        elif line.startswith("-"):
            current["lines"].append({"kind": "del", "text": line[1:]})
        else:
            current["lines"].append({"kind": "same", "text": line[1:] if line[:1] == " " else line})
    return rows


# ------------------------------------------------------------------- the edits
def _edits_path() -> Path:
    return Path(codetask.LOG_DIR) / "edits.json"


def _read_edits() -> list[dict[str, Any]]:
    data = config.read_json(_edits_path(), {}) or {}
    items = data.get("items") if isinstance(data, dict) else None
    return [item for item in items or [] if isinstance(item, dict)]


def _write_edits(items: list[dict[str, Any]]) -> None:
    path = _edits_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    config.write_json(path, {"items": items[:MAX_EDITS]})


def _log_edit(entry: dict[str, Any]) -> dict[str, Any]:
    items = _read_edits()
    items.insert(0, entry)
    _write_edits(items)
    return entry


def save_text(
    root: Path, raw: str, text: Any, *, by: str = "you", reason: str | None = None
) -> dict[str, Any]:
    """Write one text file after the guard, and record the change.

    ``by`` says who wrote it: ``you`` for the editor, ``agent`` for an applied
    proposal, ``revert`` for a revert. No write happens without one of these
    calls, and a call happens only on a click.
    """

    if not isinstance(text, str):
        raise HTTPException(status_code=400, detail="the text must be a string")
    if len(text.encode("utf-8")) > MAX_EDIT_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"the text is larger than {MAX_EDIT_BYTES:,} bytes; this page saves smaller files",
        )
    try:
        target = codeguard.resolve_inside(root, raw, write=True)
    except codeguard.GuardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    before = ""
    if target.exists():
        try:
            raw_before = target.read_bytes()
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"cannot read {raw}: {exc}") from None
        if not _is_text(raw_before[: codeguard.TEXT_SNIFF_BYTES]):
            raise HTTPException(
                status_code=400,
                detail=f"{codeguard.display(raw)} is binary; this page writes text only",
            )
        before = raw_before.decode("utf-8", errors="replace")
    # Keep the file's own line endings: a Windows checkout is CRLF, and writing
    # LF would turn every line into a change in the diff.
    written = text
    if "\r\n" in before and "\r" not in text:
        written = text.replace("\n", "\r\n")
    try:
        result = codeguard.write_file(root, raw, written)
    except codeguard.GuardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    added, removed = counts(before, written)
    diff = unified(before, written, result["path"])
    kept = len(before) <= MAX_STORED_BEFORE
    entry = {
        "id": f"edit-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}",
        "at": _now(),
        "folder": str(root),
        "path": result["path"],
        "by": by if by in EDIT_KINDS else "you",
        "reason": _clip(
            reason or ("you saved it" if by == "you" else "applied in the AI panel"), 200
        ),
        "added": added,
        "removed": removed,
        "bytes_before": result["bytes_before"],
        "bytes_after": result["bytes_after"],
        "created": bool(result["created"]),
        "diff": diff,
        "before": before if kept else "",
        "before_kept": kept,
    }
    _log_edit(entry)
    return {
        "path": result["path"],
        "created": bool(result["created"]),
        "bytes_before": result["bytes_before"],
        "bytes_after": result["bytes_after"],
        "added": added,
        "removed": removed,
        "diff": diff,
        "rows": result["bytes_after"] - result["bytes_before"],
        "id": entry["id"],
    }


# --------------------------------------------------------------- the change log
def _task_items(root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    log_dir = Path(codetask.LOG_DIR)
    if not log_dir.is_dir():
        return items
    for path in log_dir.glob("*.json"):
        if path.name == "edits.json":
            continue
        record = config.read_json(path, None)
        if not isinstance(record, dict) or not _same_folder(record.get("folder"), root):
            continue
        task_id = str(record.get("id") or path.stem)
        goal = _clip(record.get("goal") or "(no goal)", 120)
        for step in record.get("steps") or []:
            if not isinstance(step, dict) or step.get("kind") != "write":
                continue
            if step.get("state") != "ok":
                continue
            added, removed = diff_counts(str(step.get("diff") or ""))
            items.append(
                {
                    "key": f"{task_id}:{step.get('index')}",
                    "task": task_id,
                    "step": int(step.get("index") or 0),
                    "edit": None,
                    "at": step.get("started_at") or record.get("created_at"),
                    "path": step.get("path"),
                    "reason": goal,
                    "added": added,
                    "removed": removed,
                    "created": bool(step.get("created")),
                    "by": "agent",
                    "diff": str(step.get("diff") or ""),
                    "bytes_before": step.get("bytes_before"),
                    "bytes_after": step.get("bytes_after"),
                }
            )
    return items


def _edit_items(root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for entry in _read_edits():
        if not _same_folder(entry.get("folder"), root):
            continue
        items.append(
            {
                "key": str(entry.get("id")),
                "task": None,
                "step": None,
                "edit": entry.get("id"),
                "at": entry.get("at"),
                "path": entry.get("path"),
                "reason": entry.get("reason"),
                "added": int(entry.get("added") or 0),
                "removed": int(entry.get("removed") or 0),
                "created": bool(entry.get("created")),
                "by": entry.get("by") or "you",
                "diff": str(entry.get("diff") or ""),
                "bytes_before": entry.get("bytes_before"),
                "bytes_after": entry.get("bytes_after"),
            }
        )
    return items


def changes(folder: str, limit: int = 100) -> dict[str, Any]:
    """Every change in this folder, newest first.

    A change is one agent write step or one saved edit; a revert is a change of
    its own, so the log never hides one.
    """

    root = root_of(folder)
    items = _task_items(root) + _edit_items(root)
    items.sort(key=lambda item: str(item.get("at") or ""), reverse=True)
    total = len(items)
    return {
        "folder": str(root),
        "total": total,
        "items": items[: max(1, int(limit))],
        "log": str(Path(codetask.LOG_DIR)),
    }


def _find_change(
    root: Path, task: str | None, step: int | None, edit: str | None
) -> dict[str, Any]:
    if edit:
        for entry in _read_edits():
            if str(entry.get("id")) == str(edit) and _same_folder(entry.get("folder"), root):
                return {
                    "path": entry.get("path"),
                    "diff": str(entry.get("diff") or ""),
                    "created": bool(entry.get("created")),
                    "by": entry.get("by") or "you",
                    "reason": entry.get("reason"),
                    "task": None,
                    "step": None,
                    "edit": entry.get("id"),
                    "before_kept": bool(entry.get("before_kept")),
                }
        raise HTTPException(status_code=404, detail="no such saved change")
    if not task:
        raise HTTPException(status_code=400, detail="give a task and a step, or a saved change")
    record = config.read_json(Path(codetask.LOG_DIR) / f"{task}.json", None)
    if not isinstance(record, dict) or not _same_folder(record.get("folder"), root):
        raise HTTPException(status_code=404, detail="no such task in this folder")
    for item in record.get("steps") or []:
        if not isinstance(item, dict) or item.get("kind") != "write":
            continue
        if int(item.get("index") or 0) != int(step or 0):
            continue
        return {
            "path": item.get("path"),
            "diff": str(item.get("diff") or ""),
            "created": bool(item.get("created")),
            "by": "agent",
            "reason": _clip(record.get("goal") or "", 200),
            "task": task,
            "step": int(item.get("index") or 0),
            "edit": None,
            "before_kept": True,
        }
    raise HTTPException(status_code=404, detail="no such write step")


def change(folder: str, task: str | None = None, step: int | None = None, edit: str | None = None):
    """One change with its diff rows, for the panel under the row."""

    root = root_of(folder)
    found = _find_change(root, task, step, edit)
    found["hunks"] = hunks(found["diff"])
    found["added"], found["removed"] = diff_counts(found["diff"])
    return found


def revert(
    folder: str, task: str | None = None, step: int | None = None, edit: str | None = None
) -> dict[str, Any]:
    """Put the text from before one change back. A real write, and a new entry.

    The old text comes from the task snapshot for an agent write, and from the
    stored copy for a saved edit. A change that created the file cannot be
    reverted: the revert would be a delete, and this page does not delete.
    """

    root = root_of(folder)
    found = _find_change(root, task, step, edit)
    rel = str(found.get("path") or "")
    if not rel:
        raise HTTPException(status_code=400, detail="that change names no file")
    if found.get("created"):
        raise HTTPException(
            status_code=400,
            detail=(
                f"{rel} did not exist before that change, so a revert would delete it. "
                "This page does not delete files; remove it yourself."
            ),
        )
    before: str | None = None
    if found.get("task"):
        source = Path(codetask.SNAPSHOT_DIR) / str(found["task"]) / "files" / rel
        if not source.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"the copy of {rel} from before that change is gone, so it cannot be put back",
            )
        before = source.read_bytes().decode("utf-8", errors="replace")
    else:
        for entry in _read_edits():
            if str(entry.get("id")) == str(found.get("edit")):
                if not entry.get("before_kept"):
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"{rel} was larger than {MAX_STORED_BEFORE:,} characters, so no copy "
                            "of the earlier text was kept. It cannot be put back from here."
                        ),
                    )
                before = str(entry.get("before") or "")
                break
    if before is None:
        raise HTTPException(status_code=404, detail="that change has no earlier text to put back")
    result = save_text(
        root,
        rel,
        before,
        by="revert",
        reason=f"put back to how it was before: {_clip(found.get('reason') or 'that change', 120)}",
    )
    return {
        "path": rel,
        "restored": before,
        "added": result["added"],
        "removed": result["removed"],
        "diff": result["diff"],
        "entry": result["id"],
    }


# ---------------------------------------------------------------- the AI panel
def _server() -> dict[str, Any]:
    from .chat import store as chat_store

    return chat_store.server()


def propose(folder: str, path: str, instruction: str) -> dict[str, Any]:
    """Ask the model for a new whole file, and write nothing.

    The reply becomes a diff the page shows. The only way it reaches the disk is
    ``POST /api/code/apply``, which the Apply button calls.
    """

    root = root_of(folder)
    wanted = " ".join(str(instruction or "").split())
    if not wanted:
        raise HTTPException(status_code=400, detail="say what to change in the open file")
    if len(wanted) > MAX_INSTRUCTION:
        raise HTTPException(status_code=400, detail=f"the request is longer than {MAX_INSTRUCTION}")
    try:
        found = codeguard.read_file(root, path)
    except codeguard.GuardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    if found["truncated"]:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{found['path']} is larger than {codeguard.MAX_READ_BYTES:,} bytes, so the model "
                "would see only the start of it. This panel edits smaller files."
            ),
        )
    server = _server()
    if not server.get("running"):
        raise HTTPException(
            status_code=409,
            detail="no inference server is running. Start one on the Server page.",
        )
    # The format is repeated at the end of the user turn: a small model follows
    # the last lines it reads, and the system prompt alone was often ignored.
    ask = (
        f"Path: {found['path']}\nThe change to make: {wanted}\n\n"
        f"The file as it is now:\n{found['text']}\n\n"
        f"Now answer with the whole new file only, in this form:\n"
        f"{MARK_BEGIN}\n<the whole file, every line>\n{MARK_END}"
    )
    messages = [
        {"role": "system", "content": PROPOSE_PROMPT},
        {"role": "user", "content": ask},
    ]
    # Room for the file, its JSON escaping and the closing brace. The server's
    # own context is the hard ceiling; below 256 tokens there is no point asking.
    estimate = int(len(found["text"]) / 3.0) + PROPOSE_ROOM
    budget = max(512, min(PROPOSE_TOKENS, estimate))
    limit = int(server.get("context_limit") or 0)
    if limit:
        room = limit - estimate - 64
        if room < 256:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"{found['path']} needs about {estimate:,} tokens and the server's "
                    f"limit is {limit:,}. Open a smaller file, or start the server with a "
                    "larger context limit."
                ),
            )
        budget = min(budget, room)
    try:
        reply, finish = codetask.ask_json(
            server["base_url"], server["model"], messages, max_tokens=budget
        )
    except Exception as exc:  # noqa: BLE001 - the reason goes on the page
        text = str(exc)
        limit = re.search(r"prompt has (\d+) tokens; the exact limit is (\d+)", text)
        if limit:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"{found['path']} needs about {int(limit.group(1)):,} tokens and the "
                    f"server's limit is {int(limit.group(2)):,}. Open a smaller file, or start "
                    "the server with a larger context limit."
                ),
            ) from None
        raise HTTPException(status_code=502, detail=f"the model call failed: {text}") from None
    summary_text = wanted
    content = marked_text(reply)
    if content is None:
        # Second try: the same request as one JSON object. Some models answer
        # this shape and not the other, and a second 2-second call is cheap.
        json_messages = [
            {"role": "system", "content": PROPOSE_JSON_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Path: {found['path']}\nThe change to make: {wanted}\n\n"
                    f"The file as it is now:\n{found['text']}\n\n"
                    'Answer with one JSON object: {"action": "write", "path": '
                    f'"{found["path"]}", "content": "<the whole file>"}}'
                ),
            },
        ]
        try:
            reply, finish = codetask.ask_json(
                server["base_url"], server["model"], json_messages, max_tokens=budget
            )
        except Exception as exc:  # noqa: BLE001 - the reason goes on the page
            raise HTTPException(status_code=502, detail=f"the model call failed: {exc}") from None
        action, error = codetask.parse_action(reply)
        if action is None:
            cut = str(finish or "").lower() == "length"
            if cut:
                reason = (
                    f"the answer stopped at the {budget:,}-token limit before it finished. "
                    f"This file needs about {estimate:,} tokens: ask for a smaller change, "
                    "or open a smaller file."
                )
            else:
                reason = (
                    "the model answered neither the marked file form nor a complete JSON "
                    f"object ({error}). Try a smaller change."
                )
            LOG.info("propose stopped: finish=%s budget=%s %s", finish, budget, error or "cut")
            return {
                "ok": False,
                "reason": reason,
                "raw": _clip(reply, 2000),
                "finish": finish,
                "budget": budget,
            }
        if action.get("action") != "write":
            return {
                "ok": False,
                "reason": f"the model chose {action.get('action')!r} instead of a whole-file write",
                "raw": _clip(reply, 2000),
            }
        named = codeguard.display(str(action.get("path") or found["path"]))
        if named.lower().replace("\\", "/") != found["path"].lower():
            return {
                "ok": False,
                "reason": (
                    f"the model named {named}, not the open file. This panel applies only the "
                    "open file."
                ),
                "raw": _clip(reply, 2000),
            }
        content = action.get("content")
        summary_text = str(action.get("summary") or wanted)
    if not isinstance(content, str) or not content.strip():
        return {"ok": False, "reason": "the model returned no file text", "raw": _clip(reply, 2000)}
    if len(content.encode("utf-8")) > MAX_EDIT_BYTES:
        return {"ok": False, "reason": f"the new text is larger than {MAX_EDIT_BYTES:,} bytes"}
    before = found["text"]
    added, removed = counts(before, content)
    # A small model often "edits" by rewriting what it remembers, which drops
    # lines the request never mentioned. The diff still shows, with a warning.
    kept = len([line for line in before.splitlines() if line.strip()])
    warning = None
    if kept >= 10 and removed > 0.4 * kept:
        warning = (
            f"the model removed {removed} of {kept} non-blank lines. Check the diff "
            "before you apply: a change this size is often not what you asked for."
        )
    return {
        "ok": True,
        "warning": warning,
        "path": found["path"],
        "before": before,
        "after": content,
        "diff": unified(before, content, found["path"]),
        "added": added,
        "removed": removed,
        "summary": _clip(summary_text, 200),
    }


def apply(folder: str, path: str, text: Any, *, reason: str | None = None) -> dict[str, Any]:
    """Write the text the model proposed, and only after a click."""

    root = root_of(folder)
    return save_text(root, path, text, by="agent", reason=reason or "applied in the AI panel")
