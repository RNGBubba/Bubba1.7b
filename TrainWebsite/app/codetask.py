"""The Code tab: one agent loop over one folder, on a small local model.

The model gets a short system prompt (rules, the folder tree) and the last three
results, and answers with one JSON action: ``list``, ``read``, ``write``, ``run``
or ``done``. Every path goes through :mod:`.codeguard`; every command comes from
its allowlist and can wait for the owner's yes. A task is capped at 25 steps and
8 minutes, and the owner can stop it at once.

Before the first write the files a task touches are copied to
``data/code-snapshots/<task>/`` so Undo works. Every step is written to
``data/code-log/<task>.json`` as it happens.
"""

from __future__ import annotations

import copy
import difflib
import json
import logging
import re
import secrets
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException

from . import codeguard, config

LOG = logging.getLogger("trainwebsite.codetask")

SNAPSHOT_DIR = config.DATA / "code-snapshots"
LOG_DIR = config.DATA / "code-log"
DEFAULT_MAX_STEPS = 25
DEFAULT_MAX_SECONDS = 8 * 60
DEFAULT_COMMAND_TIMEOUT_S = 60
MODEL_TIMEOUT_S = 180
MAX_ACTION_TOKENS = 140
APPROVAL_WAIT_S = 300
MAX_OUTPUT = 2000
MAX_TEXT_IN_STEP = 20_000
MAX_DIFF_IN_STEP = 20_000
MAX_GOAL = 2000
KINDS = ("list", "read", "write", "run", "done")

SYSTEM_PROMPT = """You are a careful coding helper working inside one folder.
Answer with ONE JSON object and nothing else. No prose, no Markdown fences.

Actions:
{"action": "list", "path": "."}
{"action": "read", "path": "file.py"}
{"action": "write", "path": "file.py", "content": "the whole new file text"}
{"action": "run", "command": ["pytest", "-q"]}
{"action": "done", "summary": "what you changed"}

Rules:
- A path is relative to the open folder, and never repeats its name. The folder
  is "code-audit", so write {"action": "write", "path": "hello.py"}, and never
  "code-audit/hello.py". No .., no absolute paths.
- Never delete or move a file. That is not built.
- Read-only folders: .git .venv __pycache__ store vault checkpoints runs exports audit
- Commands: python, py, pytest, ruff, npm, node, git status, git diff, git log.
  No pipes, no redirects, no chaining.
- Write the whole file, not a patch.
- List and read before you write, and finish with "done".
"""


# --------------------------------------------------------------------- the model
def ask_json(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = MAX_ACTION_TOKENS,
    timeout: float = MODEL_TIMEOUT_S,
) -> tuple[str, str | None]:
    """One blocking chat call, and why it stopped (``length`` means it was cut).

    ``max_tokens`` is a real limit, not a suggestion: a whole file in a JSON
    string needs much more room than one small action, so the caller sets it.
    ``finish_reason`` is returned because a cut answer is a different problem
    from a wrong one, and the page says which it was.
    """

    with httpx.Client(timeout=max(1.0, timeout)) as client:
        reply = client.post(
            f"{base_url}/chat/completions",
            json={
                "model": model,
                "messages": messages,
                "max_tokens": max(16, int(max_tokens)),
                "temperature": 0.0,
                "stream": False,
            },
        )
    if reply.status_code != 200:
        raise RuntimeError(f"the server answered HTTP {reply.status_code}: {reply.text[:300]}")
    payload = reply.json()
    choice = (payload.get("choices") or [{}])[0]
    finish = choice.get("finish_reason")
    text = str((choice.get("message") or {}).get("content") or "")
    return text, (str(finish) if finish else None)


def ask_action(
    base_url: str, model: str, messages: list[dict[str, str]], timeout: float = MODEL_TIMEOUT_S
) -> str:
    """One blocking chat call to the server piece 3 started."""

    text, _finish = ask_json(base_url, model, messages, timeout=timeout)
    return text


def _balanced_from(body: str, start: int) -> str | None:
    """The object that opens at ``start``, or None when it never closes.

    Braces inside a JSON string do not count, so a file's text that holds ``{``
    or ``}`` cannot end the object early. An escape ends at the next character.
    """

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(body)):
        char = body[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return body[start : index + 1]
    return None


_JSON_ESCAPES = set('"\\/bfnrt')


def _hex4(body: str, start: int) -> bool:
    """Whether ``body[start:start + 4]`` is four hex digits (a real \\u escape)."""

    chunk = body[start : start + 4]
    return len(chunk) == 4 and all(char in "0123456789abcdefABCDEF" for char in chunk)


def _repair_escapes(span: str) -> tuple[str, list[str]]:
    """Read a JSON escape that JSON does not allow, and say what was read.

    A small model writes ``\\'`` for a quote inside file text, and that is not a
    JSON escape, so ``json.loads`` refuses a reply that is otherwise fine. One
    leniency is granted: ``\\'`` becomes a plain ``'``, and any other unknown
    escape keeps its backslash as literal text. Every other refusal is unchanged;
    this changes what a file may contain, never where a file may go.
    """

    out: list[str] = []
    seen: list[str] = []
    index = 0
    in_string = False
    while index < len(span):
        char = span[index]
        if not in_string:
            out.append(char)
            if char == '"':
                in_string = True
            index += 1
            continue
        if char != "\\":
            if char == '"':
                in_string = False
            out.append(char)
            index += 1
            continue
        nxt = span[index + 1] if index + 1 < len(span) else ""
        if nxt == "'":
            out.append("'")
            seen.append("\\'")
            index += 2
            continue
        if nxt in _JSON_ESCAPES:
            out.append(char)
            out.append(nxt)
            index += 2
            continue
        if nxt == "u" and _hex4(span, index + 2):
            out.append(span[index : index + 6])
            index += 6
            continue
        # An unknown escape keeps the backslash as literal text, so the JSON
        # text needs an escaped backslash (two characters) to say so.
        out.append("\\\\")
        if nxt:
            out.append(nxt)
        seen.append(f"\\{nxt}" if nxt else "\\")
        index += 2
    return "".join(out), seen


def parse_action(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """The first complete JSON action in a reply, or a reason there is none.

    A small model sometimes answers with two objects, or wraps one in a fence.
    The first complete object decides the step and the rest is ignored; a
    task that answers ``done`` first still ends.
    """

    body = str(text or "")
    span = None
    start = body.find("{")
    while start >= 0:
        span = _balanced_from(body, start)
        if span is not None:
            break
        start = body.find("{", start + 1)
    if span is None:
        return None, "the reply holds no complete JSON object"
    span, repaired = _repair_escapes(span)
    if repaired:
        LOG.warning(
            "the reply used an escape JSON does not allow, read as literal text: %s",
            ", ".join(sorted(set(repaired))),
        )
    try:
        payload = json.loads(span)
    except json.JSONDecodeError as exc:
        return None, f"the JSON did not parse: {exc.msg} at position {exc.pos}"
    if not isinstance(payload, dict):
        return None, "the reply is not a JSON object"
    kind = str(payload.get("action") or "").strip().lower()
    if kind not in KINDS:
        return None, f"action must be one of {', '.join(KINDS)}"
    payload["action"] = kind
    return payload, None


# ------------------------------------------------------------------ small helpers
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clip(text: Any, limit: int) -> str:
    value = str(text or "")
    if len(value) <= limit:
        return value
    return value[:limit] + f"\n… {len(value) - limit} more characters"


def _tail(text: Any, limit: int) -> str:
    """The END of a command's output: a traceback lives there, not the banner."""

    value = str(text or "")
    if len(value) <= limit:
        return value
    return f"… {len(value) - limit} characters before this\n" + value[-limit:]


ID_PATTERN = r"code-\d{8}-\d{6}-[0-9a-f]{4}"


def check_id(task_id: str) -> str:
    """A task id as this module writes it, or a 404. Ids become file names."""

    if not re.fullmatch(ID_PATTERN, str(task_id or "")):
        raise HTTPException(status_code=404, detail="no such task")
    return task_id


def _new_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"code-{stamp}-{secrets.token_hex(2)}"


def _diff(before: str, after: str, path: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


def _brief(step: dict[str, Any]) -> str:
    kind = step.get("kind")
    if kind == "run":
        argv = " ".join(step.get("argv") or [])
        return f"{step['index']}. run {argv} -> exit {step.get('exit_code')}"
    if kind == "write":
        return f"{step['index']}. write {step.get('path')} -> {step.get('state')}"
    if kind == "read":
        return f"{step['index']}. read {step.get('path')} -> {step.get('state')}"
    if kind == "list":
        return f"{step['index']}. list {step.get('path')} -> {step.get('state')}"
    return f"{step['index']}. {kind} -> {step.get('state')}"


def _git_state(root: Path) -> dict[str, Any]:
    """Whether the folder is a git repo, and its diff before the task."""

    if not (root / ".git").exists():
        return {"repo": False, "status": "", "diff": ""}
    state: dict[str, Any] = {"repo": True, "status": "", "diff": ""}
    for name, argv in (("status", ["git", "status", "--porcelain"]), ("diff", ["git", "diff"])):
        try:
            done = subprocess.run(
                argv,
                cwd=str(root),
                capture_output=True,
                text=True,
                errors="replace",
                timeout=20,
                check=False,
            )
            state[name] = _clip(done.stdout, 20_000)
        except (OSError, subprocess.SubprocessError) as exc:
            state[name] = f"git {name} failed: {exc}"
    return state


def run_command(
    root: Path, argv: list[str], timeout_s: int, on_start: Any = None
) -> dict[str, Any]:
    """Run one allowlisted command in the folder, with a time limit.

    ``on_start`` receives the process so Stop can kill it from another thread.
    """

    started = time.perf_counter()
    try:
        process = subprocess.Popen(
            codeguard.command_program(argv),
            cwd=str(root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            shell=False,
        )
    except OSError as exc:
        return {
            "exit_code": None,
            "timed_out": False,
            "output": f"could not start the command: {exc}",
            "ms": 0,
        }
    if on_start is not None:
        on_start(process)
    timed_out = False
    try:
        output, _ = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        config.kill_tree(process.pid)
        try:
            output, _ = process.communicate(timeout=10)
        except (subprocess.TimeoutExpired, OSError):
            output = "the command did not stop within 10 more seconds"
    except OSError as exc:
        output = f"the command failed: {exc}"
    return {
        "exit_code": None if timed_out else process.returncode,
        "timed_out": timed_out,
        "output": _tail(output, MAX_OUTPUT),
        "ms": round((time.perf_counter() - started) * 1000.0, 1),
    }


# ------------------------------------------------------------------------- tasks
class _Task:
    def __init__(self, record: dict[str, Any]) -> None:
        self.record = record
        self.stop = threading.Event()
        self.approvals: dict[int, dict[str, Any]] = {}
        self.thread: threading.Thread | None = None
        self.process: subprocess.Popen[str] | None = None


class CodeTaskManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, _Task] = {}
        # Injected by the time-cap test; the loop asks it for the clock so a
        # test never has to wait eight real minutes.
        self.clock = time.monotonic

    # ------------------------------------------------------------- public view
    def get(self, task_id: str) -> dict[str, Any]:
        check_id(task_id)
        with self._lock:
            task = self._tasks.get(task_id)
            # Deep copy: a step may be appended while the reply is encoded.
            record = copy.deepcopy(task.record) if task is not None else None
        if record is not None:
            return record
        data = config.read_json(LOG_DIR / f"{task_id}.json", None)
        if not isinstance(data, dict):
            raise HTTPException(status_code=404, detail="no such task")
        if data.get("state") in {"running", "waiting"}:
            data["state"] = "interrupted"
            data["end_reason"] = "the console restarted while this task was running"
        return data

    def list(self, folder: str | None = None, limit: int = 100) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        wanted = (folder or "").strip().replace("/", "\\").rstrip("\\").lower()
        with self._lock:
            live = set(self._tasks)
        if LOG_DIR.is_dir():
            for path in LOG_DIR.glob("*.json"):
                data = config.read_json(path, None)
                if not isinstance(data, dict):
                    continue
                task_id = str(data.get("id") or path.stem)
                done_folder = str(data.get("folder") or "").replace("/", "\\").rstrip("\\")
                if wanted and done_folder.lower() != wanted:
                    continue
                state = data.get("state")
                if state in {"running", "waiting"} and task_id not in live:
                    state = "interrupted"
                items.append(
                    {
                        "id": task_id,
                        "folder": data.get("folder"),
                        "goal": data.get("goal"),
                        "state": state,
                        "end_reason": data.get("end_reason"),
                        "created_at": data.get("created_at"),
                        "steps": len(data.get("steps") or []),
                        "files": len(data.get("files") or []),
                        "commands": len(data.get("commands") or []),
                    }
                )
        items.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        return {"items": items[:limit]}

    # ------------------------------------------------------------------ start
    def start(self, folder: str, goal: str, settings: dict[str, Any]) -> dict[str, Any]:
        goal_text = " ".join(str(goal or "").split())
        if not goal_text:
            raise HTTPException(status_code=400, detail="write what you want the model to do")
        if len(goal_text) > MAX_GOAL:
            raise HTTPException(status_code=400, detail=f"the goal is longer than {MAX_GOAL}")
        try:
            root = codeguard.resolve_root(folder)
        except codeguard.GuardError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        server = self._server()
        if not server["running"]:
            raise HTTPException(
                status_code=409,
                detail="no inference server is running. Start one on the Server page.",
            )
        with self._lock:
            for other in self._tasks.values():
                if other.record.get("state") in {"running", "waiting"}:
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            "another code task is still running; stop it first (one task at a time)"
                        ),
                    )
            record = {
                "id": _new_id(),
                "folder": str(root),
                "goal": goal_text,
                "model": server["model"],
                "server": server,
                "state": "running",
                "created_at": _now(),
                "started_at": _now(),
                "ended_at": None,
                "end_reason": None,
                "settings": {
                    "auto_safe": bool(settings.get("auto_safe", True)),
                    "command_timeout_s": int(settings.get("command_timeout_s") or 0)
                    or DEFAULT_COMMAND_TIMEOUT_S,
                    "max_steps": int(settings.get("max_steps") or 0) or DEFAULT_MAX_STEPS,
                    "max_seconds": int(settings.get("max_minutes") or 0) * 60
                    or DEFAULT_MAX_SECONDS,
                },
                "steps": [],
                "files": [],
                "commands": [],
                "snapshot": {"taken": False, "files": [], "git": None},
                "raw_text": None,
            }
            # The owner's caps are a ceiling, never a way past it: a setting can
            # ask for fewer steps or less time, not more.
            record["settings"]["command_timeout_s"] = max(
                1, min(record["settings"]["command_timeout_s"], DEFAULT_COMMAND_TIMEOUT_S)
            )
            record["settings"]["max_steps"] = max(
                1, min(record["settings"]["max_steps"], DEFAULT_MAX_STEPS)
            )
            record["settings"]["max_seconds"] = max(
                30, min(record["settings"]["max_seconds"], DEFAULT_MAX_SECONDS)
            )
            task = _Task(record)
            self._tasks[record["id"]] = task
        self._save(record)
        task.thread = threading.Thread(
            target=self._run, args=(task,), name=f"code-{record['id']}", daemon=True
        )
        task.thread.start()
        return record

    def _server(self) -> dict[str, Any]:
        # The Chat page already reports the server the same way; one reader, one
        # answer if the two pages ever disagree.
        from .chat import store as chat_store

        return chat_store.server()

    # ------------------------------------------------------------------- stop
    def stop(self, task_id: str) -> dict[str, Any]:
        task = self._task(task_id)
        task.stop.set()
        for pending in list(task.approvals.values()):
            pending["approve"] = False
            pending["event"].set()
        if task.process is not None:
            config.kill_tree(task.process.pid)
        if task.record.get("state") in {"running", "waiting"}:
            self._end(task, "stopped", "stopped by the owner")
        return task.record

    def approve(self, task_id: str, index: int, approve: bool) -> dict[str, Any]:
        task = self._task(task_id)
        pending = task.approvals.get(int(index))
        if pending is None:
            raise HTTPException(status_code=409, detail="that command is not waiting for a yes")
        pending["approve"] = bool(approve)
        pending["event"].set()
        return task.record

    def _task(self, task_id: str) -> _Task:
        check_id(task_id)
        with self._lock:
            task = self._tasks.get(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="no such task")
        return task

    # -------------------------------------------------------------------- undo
    def undo(self, task_id: str) -> dict[str, Any]:
        # Undo works after the task ended too: the snapshot and the log are on
        # disk, so the record comes from either the live task or the log.
        check_id(task_id)
        with self._lock:
            live = self._tasks.get(task_id)
        record = live.record if live is not None else None
        if record is None:
            stored = config.read_json(LOG_DIR / f"{task_id}.json", None)
            if not isinstance(stored, dict):
                raise HTTPException(status_code=404, detail="no such task")
            record = stored
        folder = Path(record["folder"])
        meta = config.read_json(SNAPSHOT_DIR / task_id / "meta.json", {}) or {}
        restored: list[str] = []
        created: list[str] = []
        for item in meta.get("files") or []:
            rel = str(item.get("path") or "")
            if not rel:
                continue
            try:
                target = codeguard.resolve_inside(folder, rel, write=True)
            except codeguard.GuardError:
                continue
            if not item.get("existed"):
                created.append(codeguard.display(rel))
                continue
            source = SNAPSHOT_DIR / task_id / "files" / rel
            try:
                target.write_bytes(source.read_bytes())
                restored.append(codeguard.display(rel))
            except OSError:
                continue
        return {
            "task": record["id"],
            "restored": restored,
            "created": created,
            "git": (meta.get("git") or {}).get("diff") or "",
            "note": (
                "files this task created are listed but not deleted; remove them "
                "yourself if you do not want them"
            ),
        }

    # -------------------------------------------------------------------- loop
    def _run(self, task: _Task) -> None:
        record = task.record
        root = Path(record["folder"])
        clock = self.clock
        deadline = clock() + float(record["settings"]["max_seconds"])
        tree = codeguard.tree_summary(root)
        try:
            while True:
                if task.stop.is_set():
                    return self._end(task, "stopped", "stopped by the owner")
                if len(record["steps"]) >= record["settings"]["max_steps"]:
                    return self._end(
                        task,
                        "step_cap",
                        f"stopped at the {record['settings']['max_steps']}-step cap",
                    )
                if clock() > deadline:
                    return self._end(task, "time_cap", "stopped at the time limit")
                messages = self._messages(record, tree)
                remaining = max(1.0, deadline - clock())
                try:
                    text = ask_action(
                        record["server"]["base_url"],
                        record["model"],
                        messages,
                        timeout=min(float(MODEL_TIMEOUT_S), remaining),
                    )
                except Exception as exc:  # noqa: BLE001 - the reason goes on the page
                    return self._end(task, "failed", f"the model call failed: {exc}")
                if task.stop.is_set():
                    # Stop already ended the task; do not add a step after it.
                    return
                action, error = parse_action(text)
                if action is None:
                    # One retry with the error; a second failure ends the task
                    # rather than spending the whole budget on prose.
                    retry = messages + [
                        {"role": "assistant", "content": _clip(text, 2000)},
                        {
                            "role": "user",
                            "content": (
                                f"That was not a valid action: {error}. "
                                "Reply with ONE JSON object only, nothing else."
                            ),
                        },
                    ]
                    try:
                        text = ask_action(
                            record["server"]["base_url"],
                            record["model"],
                            retry,
                            timeout=min(float(MODEL_TIMEOUT_S), max(1.0, deadline - clock())),
                        )
                    except Exception as exc:  # noqa: BLE001
                        return self._end(task, "failed", f"the retry failed: {exc}")
                    if task.stop.is_set():
                        return
                    action, error = parse_action(text)
                if action is None:
                    record["raw_text"] = _clip(text, 4000)
                    self._save(record)
                    return self._end(task, "bad_json", f"the model did not return JSON: {error}")
                if action["action"] == "done":
                    step = self._step(
                        record, "done", {"summary": _clip(action.get("summary"), 2000)}
                    )
                    step["state"] = "done"
                    step["ms"] = 0.0
                    self._save(record)
                    return self._end(
                        task,
                        "done",
                        _clip(action.get("summary") or "the model said it was done", 2000),
                    )
                try:
                    self._execute(task, action)
                except Exception as exc:
                    # A step that raised is not left saying "running" for ever.
                    last = record["steps"][-1] if record["steps"] else None
                    if last is not None and last.get("state") == "running":
                        last["state"] = "failed"
                        last["error"] = f"{type(exc).__name__}: {exc}"
                    raise
                if task.stop.is_set():
                    return self._end(task, "stopped", "stopped by the owner")
        except Exception as exc:  # noqa: BLE001 - a crash must show on the page
            self._end(task, "failed", f"the task failed: {type(exc).__name__}: {exc}")

    def _messages(self, record: dict[str, Any], tree: str) -> list[dict[str, str]]:
        name = Path(record["folder"]).name
        system = (
            f"{SYSTEM_PROMPT}\nFolder: {name}\n"
            f'Paths start inside it: "hello.py", never "{name}/hello.py".\n'
            f"Tree (two levels, some folders hidden):\n{tree}"
        )
        recent = record["steps"][-3:]
        user = f"Goal: {record['goal']}\n"
        if recent:
            user += "Last results:\n" + "\n".join(_brief(step) for step in recent) + "\n"
        user += "Reply with one JSON action."
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def _step(self, record: dict[str, Any], kind: str, args: dict[str, Any]) -> dict[str, Any]:
        step = {
            "index": len(record["steps"]),
            "kind": kind,
            "args": args,
            "state": "running",
            "started_at": _now(),
            "ms": None,
            "error": None,
        }
        record["steps"].append(step)
        return step

    # --------------------------------------------------------------- execute
    def _execute(self, task: _Task, action: dict[str, Any]) -> None:
        record = task.record
        root = Path(record["folder"])
        kind = action["action"]
        started = time.perf_counter()
        if kind == "list":
            path = str(action.get("path") or ".")
            step = self._step(record, "list", {"path": path})
            try:
                found = codeguard.list_folder(root, path)
            except codeguard.GuardError as exc:
                step["state"] = "refused"
                step["error"] = str(exc)
            else:
                step["state"] = "ok"
                step["path"] = found["path"]
                step["entries"] = found["entries"][:100]
                step["entries_total"] = len(found["entries"])
        elif kind == "read":
            path = str(action.get("path") or "")
            step = self._step(record, "read", {"path": path})
            try:
                found = codeguard.read_file(root, path)
            except codeguard.GuardError as exc:
                step["state"] = "refused"
                step["error"] = str(exc)
            else:
                step["state"] = "ok"
                step["path"] = found["path"]
                step["bytes"] = found["bytes"]
                step["truncated"] = found["truncated"]
                step["text"] = _clip(found["text"], MAX_TEXT_IN_STEP)
        elif kind == "write":
            self._write_step(task, action)
            record["steps"][-1]["ms"] = round((time.perf_counter() - started) * 1000.0, 1)
            self._save(record)
            return
        elif kind == "run":
            self._run_step(task, action, started)
            return
        else:  # pragma: no cover - parse_action already refused anything else
            step = self._step(record, str(kind), {})
            step["state"] = "refused"
            step["error"] = f"unknown action {kind}"
        step["ms"] = round((time.perf_counter() - started) * 1000.0, 1)
        self._save(record)

    def _write_step(self, task: _Task, action: dict[str, Any]) -> None:
        record = task.record
        root = Path(record["folder"])
        path = str(action.get("path") or "")
        step = self._step(record, "write", {"path": path})
        try:
            # Snapshot before the bytes change: the copy on disk is still the
            # file as it was, so Undo has something to restore.
            target = codeguard.resolve_inside(root, path, write=True)
            rel = codeguard.display(target.relative_to(root.resolve()))
            self._snapshot(task, rel, existed=target.exists())
            result = codeguard.write_file(root, path, action.get("content"))
        except codeguard.GuardError as exc:
            step["state"] = "refused"
            step["error"] = str(exc)
            step["ms"] = 0
            return
        diff = _diff(result["before"], result["after"], result["path"])
        step["state"] = "ok"
        step["path"] = result["path"]
        step["bytes_before"] = result["bytes_before"]
        step["bytes_after"] = result["bytes_after"]
        step["created"] = result["created"]
        step["diff"] = _clip(diff, MAX_DIFF_IN_STEP)
        record["files"].append(
            {
                "path": result["path"],
                "created": result["created"],
                "bytes_before": result["bytes_before"],
                "bytes_after": result["bytes_after"],
                "diff": _clip(diff, MAX_DIFF_IN_STEP),
                "at": _now(),
            }
        )

    def _run_step(self, task: _Task, action: dict[str, Any], started: float) -> None:
        record = task.record
        root = Path(record["folder"])
        raw = action.get("command")
        step = self._step(record, "run", {"command": raw})
        try:
            argv, kind = codeguard.check_command(raw)
        except codeguard.GuardError as exc:
            step["state"] = "refused"
            step["error"] = str(exc)
            step["ms"] = round((time.perf_counter() - started) * 1000.0, 1)
            self._save(record)
            return
        step["argv"] = argv
        step["safe"] = kind == "safe"
        # Every command asks, except a read-only one when the owner turned on
        # "run safe checks without asking".
        needs_yes = kind != "safe" or not record["settings"]["auto_safe"]
        if needs_yes:
            decision = self._wait_for_approval(task, step)
            if decision is None:
                step["state"] = "refused"
                step["error"] = "nobody approved the command in time"
                step["ms"] = round((time.perf_counter() - started) * 1000.0, 1)
                self._save(record)
                return
            if not decision:
                step["state"] = "refused"
                step["error"] = "the owner said no to that command"
                step["ms"] = round((time.perf_counter() - started) * 1000.0, 1)
                self._save(record)
                return
            step["approved"] = True
        step["state"] = "running"
        self._save(record)
        try:
            result = run_command(
                root,
                argv,
                min(
                    int(record["settings"]["command_timeout_s"]),
                    max(1, int(record["settings"]["max_seconds"])),
                ),
                on_start=lambda process: setattr(task, "process", process),
            )
        finally:
            task.process = None
        step["exit_code"] = result["exit_code"]
        step["timed_out"] = result["timed_out"]
        step["output"] = result["output"]
        step["ms"] = round((time.perf_counter() - started) * 1000.0, 1)
        step["state"] = "timeout" if result["timed_out"] else "ok"
        if (root / ".git").exists():
            # A command can change files that no ``write`` step touched; the
            # log keeps what git says changed so nothing is silent.
            try:
                changed = subprocess.run(
                    ["git", "status", "--porcelain"],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=10,
                    check=False,
                )
                step["git_status"] = _clip(changed.stdout, 4000)
            except (OSError, subprocess.SubprocessError):
                pass
        record["commands"].append(
            {
                "argv": argv,
                "exit_code": result["exit_code"],
                "timed_out": result["timed_out"],
                "output": result["output"],
                "ms": result["ms"],
                "safe": step.get("safe"),
                "approved": step.get("approved"),
                "at": _now(),
            }
        )

    def _wait_for_approval(self, task: _Task, step: dict[str, Any]) -> bool | None:
        pending = {"event": threading.Event(), "approve": None}
        task.approvals[step["index"]] = pending
        step["state"] = "waiting"
        record = task.record
        record["state"] = "waiting"
        self._save(record)
        try:
            pending["event"].wait(timeout=APPROVAL_WAIT_S)
            return pending["approve"]
        finally:
            task.approvals.pop(step["index"], None)
            record["state"] = "running"

    # -------------------------------------------------------------- snapshot
    def _snapshot(self, task: _Task, rel: str, *, existed: bool) -> None:
        record = task.record
        folder = SNAPSHOT_DIR / record["id"]
        meta_path = folder / "meta.json"
        meta = config.read_json(meta_path, None)
        if not isinstance(meta, dict):
            # The git commands can take 20 s; they run before any lock is taken
            # so a poll or a Stop never waits behind them.
            meta = {
                "task": record["id"],
                "folder": record["folder"],
                "files": [],
                "git": _git_state(Path(record["folder"])),
            }
        files = meta.setdefault("files", [])
        if any(str(item.get("path")) == rel for item in files):
            return
        if existed:
            source = Path(record["folder"]) / rel
            target = folder / "files" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copyfile(source, target)
            except OSError:
                return
        files.append({"path": rel, "existed": existed})
        config.write_json(meta_path, meta)
        with self._lock:
            record["snapshot"] = {
                "taken": True,
                "files": list(files),
                "git": _clip((meta.get("git") or {}).get("diff") or "", MAX_DIFF_IN_STEP),
            }

    # ------------------------------------------------------------------- end
    def _end(self, task: _Task, state: str, reason: str) -> None:
        record = task.record
        record["state"] = state
        record["end_reason"] = reason
        record["ended_at"] = _now()
        self._save(record)
        with self._lock:
            self._tasks.pop(record["id"], None)

    def _save(self, record: dict[str, Any]) -> None:
        # One writer at a time: the loop, Stop and Approve all save, and the
        # temp name is fixed, so two writers could mix a file.
        try:
            with self._lock:
                config.write_json(LOG_DIR / f"{record['id']}.json", record)
        except OSError:
            LOG.warning("could not write the code log for %s", record.get("id"), exc_info=True)


manager = CodeTaskManager()
