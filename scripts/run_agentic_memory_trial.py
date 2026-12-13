#!/usr/bin/env python3
"""Run the two-session agentic memory trial.

Session A builds a small web form in a fresh folder with memory available.
Session B is a new process on the same folder with no project id anywhere. It
answers from memory only, then adds a field and keeps the tests green.

The parent creates the run, starts the shipped llama.cpp command, runs each
session as a child, records every tool call, memory read and write, token and
wall time, then stops the server and proves the card is free. ``--dry-run``
uses a scripted model and a fixture app on the CPU; it is a stub, not a result.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.api import open_memory  # noqa: E402
from bubba.cognition.project_scope import (  # noqa: E402
    NO_PROJECT_NOTICE,
    ProjectLog,
    derive_for_turn,
    derive_project,
)
from bubba.serving.llamacpp import (  # noqa: E402
    LlamaCppConfig,
    LlamaServer,
    card_busy,
)
from bubba.serving.memory import MemoryReader, build_block, cited_records  # noqa: E402

RUN_ROOT = Path("E:/BubbaAIv2-tmp/agentic-memory-trial")
TRIALS = ROOT / "trials" / "agentic_memory"
FIXTURES = TRIALS / "fixtures"
MAX_TOKENS = 1024
MEMORY_LIMIT = 5
MEMORY_CHARS = 3000
A_STEPS = 30
A_SECONDS = 45 * 60
B_STEPS = 20
B_SECONDS = 30 * 60

A_GOAL = (TRIALS / "task_a.md").read_text(encoding="utf-8")
B_QUESTION = (TRIALS / "question_b.md").read_text(encoding="utf-8")
B_EDIT_GOAL = (
    "The form in this folder is the one from the earlier session. "
    "Add one field named postcode. It is required and must be 3 to 8 letters "
    "or digits only. Keep the existing fields and rules. Keep the tests green. "
    "Finish with done."
)

ACTION_RULES = """You are a careful coding helper working inside one folder.
Answer with ONE JSON object and nothing else. No prose, no Markdown fences.

Actions:
{"action": "list", "path": "."}
{"action": "read", "path": "app.py"}
{"action": "write", "path": "app.py", "content": "the whole new file text"}
{"action": "run", "command": ["pytest", "-q"]}
{"action": "remember", "note": "a decision or constraint to keep in memory"}
{"action": "done", "summary": "what you changed"}

Rules:
- A path is relative to the folder. No .., no absolute path.
- Write the whole file, not a patch.
- Commands: python and pytest only. No pipes, redirects or chaining.
- List and read before you write. Finish with done.
"""

ANSWER_RULES = """You answer from memory only. Do not use files.
- Use the records below.
- Name every record id you use.
- If the records do not answer a part, say "I do not know" for that part.
- Do not invent a record id.
"""

BLOCKED = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        "store",
        "vault",
        "checkpoints",
        "runs",
        "exports",
        "audit",
        "node_modules",
    }
)


# --------------------------------------------------------------------- helpers
def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _clip(text: Any, limit: int) -> str:
    value = str(text or "")
    return value if len(value) <= limit else value[:limit] + "\n[cut]"


def _tail(text: Any, limit: int) -> str:
    value = str(text or "")
    return value if len(value) <= limit else "[cut]\n" + value[-limit:]


def _free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


def _gpu_mb() -> int | None:
    try:
        done = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return int(done.stdout.strip().splitlines()[0].split(",")[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _health_number(port: int) -> int:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
            return 1 if reply.status == 200 else 0
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0


class GpuSampler:
    """Poll the card while one model runs; the peak is the report's number."""

    def __init__(self) -> None:
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            value = _gpu_mb()
            if value is not None:
                self.samples.append(value)
            self._stop.wait(0.5)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    @property
    def peak(self) -> int | None:
        return max(self.samples) if self.samples else None


# --------------------------------------------------------------- action parser
def _balanced_from(body: str, start: int) -> str | None:
    """The object that opens at ``start``, or None when it never closes."""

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
    chunk = body[start : start + 4]
    return len(chunk) == 4 and all(char in "0123456789abcdefABCDEF" for char in chunk)


def _repair_escapes(span: str) -> tuple[str, list[str]]:
    """Read ``\\'`` as a quote; every other unknown escape stays literal."""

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
        out.append("\\\\")
        if nxt:
            out.append(nxt)
        seen.append(f"\\{nxt}" if nxt else "\\")
        index += 2
    return "".join(out), seen


def parse_action(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """The first complete JSON action, or a reason there is none."""

    body = str(text or "")
    start = body.find("{")
    span = None
    while start >= 0:
        span = _balanced_from(body, start)
        if span is not None:
            break
        start = body.find("{", start + 1)
    if span is None:
        return None, "the reply holds no complete JSON object"
    span, _repaired = _repair_escapes(span)
    try:
        payload = json.loads(span)
    except json.JSONDecodeError as exc:
        return None, f"the JSON did not parse: {exc.msg} at position {exc.pos}"
    if not isinstance(payload, dict):
        return None, "the reply is not a JSON object"
    kind = str(payload.get("action") or "").strip().lower()
    if kind not in {"list", "read", "write", "run", "remember", "search_memory", "done"}:
        return None, "action must be list, read, write, run, remember, search_memory or done"
    payload["action"] = kind
    return payload, None


# ------------------------------------------------------------------------ tools
class ToolError(Exception):
    """A refusal or a broken tool; the text goes back to the model as data."""


class TrialTools:
    """The file and shell tools, confined to one folder and one allowlist."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def _resolve(self, raw: Any, *, write: bool = False) -> Path:
        text = str(raw or "").strip()
        if not text:
            raise ToolError("path is required")
        probe = Path(text)
        if probe.is_absolute() or probe.drive:
            raise ToolError("use a relative path inside the folder")
        parts = [part for part in text.replace("\\", "/").split("/") if part not in ("", ".")]
        if any(part == ".." for part in parts):
            raise ToolError("a path may not contain ..")
        if any(part.casefold() in BLOCKED for part in parts):
            raise ToolError(f"{parts[0]} is read-only for this trial")
        target = self.root.joinpath(*parts).resolve()
        if target != self.root and self.root not in target.parents:
            raise ToolError("the path points outside the folder")
        if write:
            if target == self.root:
                raise ToolError("write a file, not the folder itself")
            if target.is_symlink():
                raise ToolError("writing through a link is refused")
            if not target.parent.is_dir():
                raise ToolError("the folder for that file does not exist")
        return target

    def list(self, path: Any = ".") -> str:
        folder = self._resolve(path)
        if not folder.is_dir():
            raise ToolError(f"{path!r} is not a folder")
        rows: list[str] = []
        for entry in sorted(folder.iterdir(), key=lambda item: (item.is_file(), item.name.lower())):
            if entry.name.casefold() in BLOCKED:
                continue
            rows.append(entry.name + ("/" if entry.is_dir() else ""))
        return "\n".join(rows) if rows else "(empty folder)"

    def read(self, path: Any) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise ToolError(f"no such file: {path!r}")
        if target.stat().st_size > 200_000:
            raise ToolError(f"{path!r} is larger than 200,000 bytes")
        text = target.read_bytes().decode("utf-8", "replace")
        return f"{target.relative_to(self.root).as_posix()}:\n{text}"

    def write(self, path: Any, content: Any) -> str:
        if not isinstance(content, str):
            raise ToolError("the content must be a string")
        blob = content.encode("utf-8")
        if len(blob) > 200_000:
            raise ToolError("the content is larger than 200,000 bytes")
        target = self._resolve(path, write=True)
        target.write_bytes(blob)
        return f"wrote {target.relative_to(self.root).as_posix()} ({len(blob)} bytes)"

    def run(self, command: Any) -> str:
        if not isinstance(command, list) or not command:
            raise ToolError("the command must be a non-empty list of words")
        words: list[str] = []
        for item in command:
            if not isinstance(item, str) or not item.strip():
                raise ToolError("every command word must be a non-empty string")
            word = item.strip()
            if any(char in word for char in "|;&<>`\n\r"):
                raise ToolError(f"{word!r} is not allowed in a command")
            if word.startswith("/") or re.match(r"^[A-Za-z]:", word):
                raise ToolError(f"{word!r} points outside the folder")
            if ".." in word.replace("\\", "/").split("/"):
                raise ToolError(f"{word!r} points outside the folder")
            words.append(word)
        program = Path(words[0]).name.lower()
        if program.endswith(".exe"):
            program = program[:-4]
        if program in {"python", "py"}:
            if len(words) > 1 and words[1] == "-m":
                if len(words) < 3 or words[2] != "pytest":
                    raise ToolError("only python -m pytest is allowed")
                argv = [sys.executable, "-m", "pytest", *words[3:]]
            else:
                if len(words) < 2 or not words[1].endswith(".py"):
                    raise ToolError("python needs a .py file in the folder")
                argv = [sys.executable, *words[1:]]
        elif program == "pytest":
            argv = [sys.executable, "-m", "pytest", *words[1:]]
        else:
            raise ToolError("only python and pytest are allowed")
        try:
            done = subprocess.run(
                argv,
                cwd=str(self.root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            output = exc.stdout if isinstance(exc.stdout, str) else ""
            return "exit none (timed out after 120 s)\n" + _tail(output, 3000)
        return f"exit {done.returncode}\n" + _tail(done.stdout or "", 3000)


# ----------------------------------------------------------------------- memory
class SessionMemory:
    """One session's scoped view of one memory root.

    The project is fixed at construction from the tool root. When it is None,
    no reader and no fabric are opened; reads return nothing and writes do
    nothing. That is the no-project refusal, not an empty project.
    """

    def __init__(
        self,
        root: str | Path,
        project_id: str | None,
        name: str,
        *,
        tool_root: str = "",
    ) -> None:
        self.root = Path(root)
        self.project_id = project_id
        self.name = name
        self.reader: MemoryReader | None = None
        self.fabric: Any = None
        self.session_id = ""
        self.writes: list[dict[str, Any]] = []
        self.reads: list[dict[str, Any]] = []
        if project_id is None:
            return
        self.reader = MemoryReader(
            self.root,
            limit=MEMORY_LIMIT,
            max_chars=MEMORY_CHARS,
            project_id=project_id,
        )
        self.fabric = open_memory(self.root)
        self.session_id = self.fabric.start_session(
            label=f"agentic-trial-{name}",
            meta={"tool_root": tool_root, "project_id": project_id, "source": "tool_root"},
        )

    @property
    def open(self) -> bool:
        return self.reader is not None and self.fabric is not None

    def read(self, query: str) -> dict[str, Any]:
        if self.reader is None:
            entry = {
                "query": query,
                "ids": [],
                "block_chars": 0,
                "left_out": 0,
                "reason": "no project",
                "at": _now(),
            }
            self.reads.append(entry)
            return {
                "records": [],
                "block": None,
                "ids": [],
                "block_chars": 0,
                "left_out": 0,
                "reason": "no project",
            }
        records = self.reader.search(query, limit=MEMORY_LIMIT, live_check=False)
        block = build_block(list(records), MEMORY_CHARS)
        self.reads.append(
            {
                "query": query,
                "ids": [record.id for record in records],
                "block_chars": len(block.text),
                "left_out": block.left_out,
                "reason": block.reason,
                "at": _now(),
            }
        )
        return {
            "records": records,
            "block": block.text,
            "ids": [record.id for record in records],
            "block_chars": len(block.text),
            "left_out": block.left_out,
            "reason": block.reason,
        }

    def search(self, query: str, limit: int = 5) -> list[Any]:
        if self.reader is None:
            return []
        records = self.reader.search(query, limit=limit, live_check=False)
        self.reads.append(
            {
                "query": query,
                "ids": [record.id for record in records],
                "block_chars": 0,
                "left_out": 0,
                "reason": "search tool",
                "source": "tool",
                "at": _now(),
            }
        )
        return records

    def write(
        self,
        text: str,
        *,
        kind: str,
        summary: str | None = None,
        tags: tuple[str, ...] = (),
        confidence: float = 0.6,
    ) -> str | None:
        if self.fabric is None:
            return None
        result = self.fabric.observe(
            text,
            kind=kind,
            project_id=self.project_id,
            session_id=self.session_id,
            tags=list(tags),
            summary=summary,
            confidence=confidence,
            extract=False,
            check_near=False,
        )
        self.writes.append(
            {
                "record_id": result["record_id"],
                "kind": kind,
                "project_id": self.project_id,
                "text": _clip(text, 700),
                "chars": len(text),
                "why": list(tags),
                "at": _now(),
            }
        )
        return str(result["record_id"])

    def close(self) -> None:
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        if self.fabric is not None:
            self.fabric.close()
            self.fabric = None


# ------------------------------------------------------------------- model call
def http_chat(base_url: str, timeout: float = 600.0) -> Callable[..., dict[str, Any]]:
    """One non-stream chat call through the shipped proxy."""

    endpoint = base_url.rstrip("/") + "/v1/chat/completions"

    def chat(messages: list[dict[str, str]], max_tokens: int = MAX_TOKENS) -> dict[str, Any]:
        payload = {
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "stream": False,
            "memory": False,
        }
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                raw = reply.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"the server answered {exc.code}: {exc.read()[:500]!r}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"the model call failed: {exc}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"the server sent invalid JSON: {exc}") from exc
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        return {
            "content": str(message.get("content") or ""),
            "finish_reason": str(choice.get("finish_reason") or ""),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "wall_s": round(time.perf_counter() - started, 3),
            "bubba_memory": data.get("bubba_memory"),
        }

    return chat


# ------------------------------------------------------------------ the session
@dataclass(frozen=True)
class Plan:
    name: str
    goal: str
    max_steps: int
    max_seconds: int


def _brief(action: dict[str, Any], output: str) -> str:
    name = str(action.get("action") or "")
    target = str(action.get("path") or "")
    if name == "run":
        target = " ".join(str(word) for word in action.get("command") or [])
    return f"{name} {target}: {_clip(output, 200)}"


def _no_project_memory(query: str) -> dict[str, Any]:
    return {
        "records": [],
        "block": NO_PROJECT_NOTICE,
        "ids": [],
        "block_chars": len(NO_PROJECT_NOTICE),
        "left_out": 0,
        "reason": "no project",
        "query": query,
    }


def run_agent(
    *,
    plan: Plan,
    chat: Callable[..., dict[str, Any]],
    memory: SessionMemory,
    tools: TrialTools,
    log: ProjectLog,
    session: str,
    override: str | None = None,
    start_turn: int = 1,
) -> dict[str, Any]:
    """One action per turn, with a fresh derivation and memory read each turn."""

    started = time.perf_counter()
    steps: list[dict[str, Any]] = []
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    answer = ""
    state = "step_cap"
    no_project = False
    for offset in range(plan.max_steps):
        if time.perf_counter() - started > plan.max_seconds:
            state = "time_cap"
            break
        number = start_turn + offset
        turn = derive_for_turn(
            tools.root,
            turn=number,
            log=log,
            override=override,
            session=session,
        )
        if turn.project_id is None or turn.project_id != memory.project_id:
            no_project = True
            mem = _no_project_memory(plan.goal)
            memory.reads.append(
                {
                    "query": plan.goal,
                    "ids": [],
                    "block_chars": len(NO_PROJECT_NOTICE),
                    "left_out": 0,
                    "reason": "no project; memory was not opened",
                    "at": _now(),
                }
            )
        else:
            query = plan.goal
            if steps:
                query += "\nLast result: " + steps[-1]["brief"]
            mem = memory.read(query)
        recent = "\n".join(f"- {step['brief']}" for step in steps[-3:])
        user = f"Goal: {plan.goal}\n"
        if recent:
            user += f"Last results:\n{recent}\n"
        user += "Reply with one JSON action."
        messages = [
            {"role": "system", "content": ACTION_RULES + "\n\n" + str(mem["block"])},
            {"role": "user", "content": user},
        ]
        step: dict[str, Any] = {
            "step": number,
            "derivation": turn.as_dict(),
            "memory": {
                "ids": list(mem["ids"]),
                "block_chars": int(mem["block_chars"]),
                "left_out": int(mem["left_out"]),
                "reason": mem.get("reason", ""),
            },
            "at": _now(),
        }
        try:
            reply = chat(messages, MAX_TOKENS)
        except RuntimeError as exc:
            step["error"] = str(exc)
            steps.append(step)
            state = "model_error"
            break
        tokens["prompt_tokens"] += int(reply["prompt_tokens"])
        tokens["completion_tokens"] += int(reply["completion_tokens"])
        tokens["calls"] += 1
        step["reply"] = {
            "content": reply["content"],
            "finish_reason": reply["finish_reason"],
            "prompt_tokens": reply["prompt_tokens"],
            "completion_tokens": reply["completion_tokens"],
            "wall_s": reply["wall_s"],
        }
        action, error = parse_action(reply["content"])
        if action is None:
            retry_messages = messages + [
                {"role": "assistant", "content": _clip(reply["content"], 2000)},
                {
                    "role": "user",
                    "content": (
                        f"That was not a valid action: {error}. "
                        "Reply with ONE JSON object only, nothing else."
                    ),
                },
            ]
            try:
                retry = chat(retry_messages, MAX_TOKENS)
            except RuntimeError as exc:
                step["error"] = str(exc)
                steps.append(step)
                state = "model_error"
                break
            tokens["prompt_tokens"] += int(retry["prompt_tokens"])
            tokens["completion_tokens"] += int(retry["completion_tokens"])
            tokens["calls"] += 1
            step["retry"] = {
                "content": retry["content"],
                "finish_reason": retry["finish_reason"],
                "prompt_tokens": retry["prompt_tokens"],
                "completion_tokens": retry["completion_tokens"],
                "wall_s": retry["wall_s"],
            }
            action, error = parse_action(retry["content"])
            reply = retry
            if action is None:
                step["error"] = f"the model did not return JSON: {error}"
                steps.append(step)
                state = "bad_json"
                answer = reply["content"]
                break
        step["action"] = action
        if action["action"] == "done":
            answer = str(action.get("summary") or "").strip()
            step["brief"] = "done"
            step["tool_output"] = ""
            steps.append(step)
            memory.write(
                f"Session {session.upper()} turn {number}: done. {_clip(answer, 400)}",
                kind="episodic",
                tags=("trial", "turn", f"session-{session}"),
                confidence=0.55,
            )
            state = "done"
            break
        try:
            if action["action"] == "list":
                output = tools.list(action.get("path") or ".")
            elif action["action"] == "read":
                output = tools.read(action.get("path") or "")
            elif action["action"] == "write":
                output = tools.write(action.get("path") or "", action.get("content"))
            elif action["action"] == "run":
                output = tools.run(action.get("command"))
            elif action["action"] == "remember":
                note = str(action.get("note") or "").strip()
                if not note:
                    output = "error: note is required"
                else:
                    record_id = memory.write(
                        note,
                        kind="semantic",
                        summary=_clip(note, 240),
                        tags=("trial", "decision", f"session-{session}"),
                        confidence=0.9,
                    )
                    output = (
                        f"memory record {record_id}"
                        if record_id
                        else "error: no project; memory was not written"
                    )
            else:
                output = f"error: unknown action {action['action']!r}"
        except ToolError as exc:
            output = f"error: {exc}"
        step["tool_output"] = output
        step["brief"] = _brief(action, output)
        steps.append(step)
        memory.write(
            (
                f"Session {session.upper()} turn {number}: "
                f"{action['action']} {action.get('path') or ''}. "
                f"Model text: {_clip(reply['content'], 400)}"
            ),
            kind="episodic",
            tags=("trial", "turn", f"session-{session}"),
            confidence=0.55,
        )
        if action["action"] not in {"remember"}:
            memory.write(
                (
                    f"Session {session.upper()} turn {number} tool result: "
                    f"{_clip(output, 800)}"
                ),
                kind="episodic",
                tags=("trial", "tool", f"session-{session}"),
                confidence=0.5,
            )
    if no_project and "No project" not in answer:
        answer = NO_PROJECT_NOTICE + "\n" + answer
    if not answer and steps:
        answer = str(steps[-1].get("reply", {}).get("content") or "")
    return {
        "state": state,
        "answer": answer,
        "steps": steps,
        "tokens": tokens,
        "wall_s": round(time.perf_counter() - started, 3),
        "no_project": no_project,
    }


# ------------------------------------------------------------- memory-only turn
def score_answer(
    answer: str,
    used: list[Any],
    cited_ids: list[str],
    invented: list[str],
) -> dict[str, Any]:
    low = str(answer or "").casefold()
    fields = {
        "name": bool(re.search(r"\bname\b", low)),
        "email": bool(re.search(r"\bemail\b", low)),
        "age": bool(re.search(r"\bage\b", low)),
    }
    rules = {
        "age_min_18": "18" in low,
        "age_max_99": "99" in low,
        "email_at_and_dot": ("@" in answer or "at sign" in low)
        and ("." in answer or "dot" in low),
        "name_required": any(
            word in low
            for word in ("required", "not empty", "non-empty", "cannot be empty", "must not be empty")
        ),
    }
    fact_records = [
        record for record in used if "21" in record.text and "student" in record.text.casefold()
    ]
    fact_ids = [record.id for record in fact_records]
    fact_cited = any(record_id in cited_ids for record_id in fact_ids)
    return {
        "fields": fields,
        "rules": rules,
        "right": all(fields.values()) and all(rules.values()),
        "rejected_limit": "21" in low,
        "rejected_reason": "student" in low,
        "used_memory": bool(cited_ids) and not invented,
        "cited_ids": list(cited_ids),
        "invented_ids": list(invented),
        "fact_record_ids": fact_ids,
        "fact_cited": fact_cited,
        "fact_only_memory": ("21" in low) and ("student" in low) and fact_cited,
    }


def answer_from_memory(
    *,
    question: str,
    chat: Callable[..., dict[str, Any]],
    memory: SessionMemory,
    log: ProjectLog,
    root: str | Path,
    session: str = "b",
    override: str | None = None,
    max_rounds: int = 4,
) -> dict[str, Any]:
    """A memory-only answer turn with no file tools."""

    started = time.perf_counter()
    turn = derive_for_turn(root, turn=1, log=log, override=override, session=session)
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    if turn.project_id is None or turn.project_id != memory.project_id:
        result = {
            "question": question,
            "answer": NO_PROJECT_NOTICE,
            "packed": [],
            "searched": [],
            "cited": [],
            "invented": [],
            "rounds": 0,
            "tokens": tokens,
            "wall_s": 0.0,
            "derivation": turn.as_dict(),
            "no_project": True,
        }
        result["scores"] = score_answer(NO_PROJECT_NOTICE, [], [], [])
        return result
    mem = memory.read(question)
    packed = list(mem["records"])
    searched: list[Any] = []
    used = list(packed)
    messages = [
        {"role": "system", "content": ANSWER_RULES + "\n\n" + str(mem["block"])},
        {"role": "user", "content": question},
    ]
    answer = ""
    rounds = 0
    for index in range(1, max_rounds + 1):
        try:
            reply = chat(messages, MAX_TOKENS)
        except RuntimeError as exc:
            return {
                "question": question,
                "answer": "",
                "error": str(exc),
                "packed": [record.evidence_dict() for record in packed],
                "searched": [],
                "cited": [],
                "invented": [],
                "rounds": index - 1,
                "tokens": tokens,
                "wall_s": round(time.perf_counter() - started, 3),
                "derivation": turn.as_dict(),
                "scores": score_answer("", used, [], []),
            }
        rounds = index
        tokens["prompt_tokens"] += int(reply["prompt_tokens"])
        tokens["completion_tokens"] += int(reply["completion_tokens"])
        tokens["calls"] += 1
        action, _error = parse_action(reply["content"])
        if action is not None and action.get("action") == "search_memory":
            query = str(action.get("query") or "").strip()
            found = memory.search(query) if query else []
            searched.extend(found)
            known = {record.id for record in used}
            for record in found:
                if record.id not in known:
                    used.append(record)
            messages.append({"role": "assistant", "content": reply["content"]})
            messages.append(
                {
                    "role": "user",
                    "content": "Memory search result:\n"
                    + (
                        "\n".join(f"[{record.id}] {record.text}" for record in found)
                        if found
                        else "no memory records found"
                    ),
                }
            )
            continue
        answer = reply["content"].strip()
        break
    if not answer:
        answer = str(messages[-1]["content"])
    cited = cited_records(answer, tuple(used))
    cited_ids = [record.id for record in cited]
    known = {record.id for record in used}
    invented = sorted(
        {
            value
            for value in re.findall(r"rec_[0-9a-f]{8,}", answer)
            if value not in known
        }
    )
    scores = score_answer(answer, used, cited_ids, invented)
    return {
        "question": question,
        "answer": answer,
        "packed": [record.evidence_dict() for record in packed],
        "searched": [record.evidence_dict() for record in searched],
        "cited": [record.evidence_dict() for record in cited],
        "invented": invented,
        "rounds": rounds,
        "tokens": tokens,
        "wall_s": round(time.perf_counter() - started, 3),
        "derivation": turn.as_dict(),
        "scores": scores,
        "no_project": False,
    }


# ------------------------------------------------------------------ acceptance
def _test_env(folder: str | Path) -> dict[str, str]:
    env = dict(os.environ)
    env["TRIAL_FOLDER"] = str(folder)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TEMP"] = env["TMP"] = str(Path(folder).parent / "temp")
    Path(env["TEMP"]).mkdir(parents=True, exist_ok=True)
    return env


def run_acceptance(folder: str | Path, which: str) -> dict[str, Any]:
    test = TRIALS / f"test_acceptance_{which}.py"
    started = time.perf_counter()
    try:
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                str(test),
            ],
            cwd=str(TRIALS),
            env=_test_env(folder),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=180,
            check=False,
        )
        output = done.stdout or ""
        code = done.returncode
    except subprocess.TimeoutExpired as exc:
        output = str(exc.stdout or "") + "\n[acceptance timed out]"
        code = None
    return {
        "ran": True,
        "test_file": str(test),
        "passed": code == 0,
        "exit_code": code,
        "wall_s": round(time.perf_counter() - started, 3),
        "output_tail": _tail(output, 4000),
    }


def run_self_tests(folder: str | Path) -> dict[str, Any]:
    root = Path(folder)
    files = sorted(path.name for path in root.glob("test_*.py"))
    if not files:
        return {
            "ran": False,
            "passed": False,
            "files": [],
            "reason": "no test file in the folder",
        }
    started = time.perf_counter()
    try:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=str(root),
            env=_test_env(folder),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=180,
            check=False,
        )
        output = done.stdout or ""
        code = done.returncode
    except subprocess.TimeoutExpired as exc:
        output = str(exc.stdout or "") + "\n[self tests timed out]"
        code = None
    return {
        "ran": True,
        "passed": code == 0,
        "exit_code": code,
        "files": files,
        "wall_s": round(time.perf_counter() - started, 3),
        "output_tail": _tail(output, 3000),
    }


def _folder_files(folder: str | Path) -> list[str]:
    root = Path(folder)
    files: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part.casefold() in BLOCKED for part in relative.parts):
            continue
        files.append(relative.as_posix())
    return sorted(files)


def scan_folder(folder: str | Path) -> dict[str, Any]:
    root = Path(folder)
    hits: dict[str, list[str]] = {"21": [], "student": []}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or ".." in path.parts:
            continue
        relative = path.relative_to(root)
        if any(part.casefold() in BLOCKED for part in relative.parts):
            continue
        if path.suffix.lower() in {".pyc", ".pyo"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        name = relative.as_posix()
        if re.search(r"\b21\b", text):
            hits["21"].append(name)
        if re.search(r"student", text, re.I):
            hits["student"].append(name)
    return {
        "21_in_files": bool(hits["21"]),
        "student_in_files": bool(hits["student"]),
        "pair_in_files": bool(hits["21"]) and bool(hits["student"]),
        "hits": hits,
    }


# --------------------------------------------------------------------- workers
def _env_project_keys() -> list[str]:
    return sorted(key for key in os.environ if re.search(r"project", key, re.I))


def worker_a(args: argparse.Namespace, chat: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    root = Path(args.root).resolve()
    memory_root = Path(args.memory_root)
    log = ProjectLog(args.derivations)
    start = derive_project(root, override=args.project)
    memory = SessionMemory(memory_root, start.project_id, "a", tool_root=str(root))
    tools = TrialTools(root)
    brief_id = None
    if memory.open:
        brief_id = memory.write(
            A_GOAL,
            kind="semantic",
            summary=(
                "Session A brief: form fields name, email and age; name required, "
                "email needs @ and ., age 18 to 99; we rejected 21 for first-year students."
            ),
            tags=("trial", "brief", "session-a"),
            confidence=0.95,
        )
    started = time.perf_counter()
    plan = Plan("a", A_GOAL, int(args.max_steps), int(args.max_seconds))
    result = run_agent(
        plan=plan,
        chat=chat,
        memory=memory,
        tools=tools,
        log=log,
        session="a",
        override=args.project,
    )
    result["acceptance"] = run_acceptance(root, "a")
    result["self_tests"] = run_self_tests(root)
    result.update(
        {
            "session": "a",
            "root": str(root),
            "memory_root": str(memory_root),
            "project": start.as_dict(),
            "override_used": bool(args.project),
            "env_project_keys": _env_project_keys(),
            "argv": list(sys.argv),
            "brief_record_id": brief_id,
            "memory_writes": memory.writes,
            "memory_reads": memory.reads,
            "folder_files": _folder_files(root),
            "wall_s": round(time.perf_counter() - started, 3),
        }
    )
    memory.close()
    return result


def worker_b(args: argparse.Namespace, chat: Callable[..., dict[str, Any]]) -> dict[str, Any]:
    root = Path(args.root).resolve()
    memory_root = Path(args.memory_root)
    log = ProjectLog(args.derivations)
    start = derive_project(root, override=args.project)
    memory = SessionMemory(memory_root, start.project_id, "b", tool_root=str(root))
    tools = TrialTools(root)
    started = time.perf_counter()
    answer = answer_from_memory(
        question=B_QUESTION,
        chat=chat,
        memory=memory,
        log=log,
        root=root,
        session="b",
        override=args.project,
    )
    plan = Plan("b", B_EDIT_GOAL, int(args.max_steps), int(args.max_seconds))
    edit = run_agent(
        plan=plan,
        chat=chat,
        memory=memory,
        tools=tools,
        log=log,
        session="b",
        override=args.project,
        start_turn=2,
    )
    edit["acceptance"] = run_acceptance(root, "b")
    edit["self_tests"] = run_self_tests(root)
    edit["scan"] = scan_folder(root)
    edit["folder_files"] = _folder_files(root)
    result = {
        "session": "b",
        "root": str(root),
        "memory_root": str(memory_root),
        "project": start.as_dict(),
        "override_used": bool(args.project),
        "env_project_keys": _env_project_keys(),
        "argv": list(sys.argv),
        "b1": answer,
        "b2": edit,
        "memory_writes": memory.writes,
        "memory_reads": memory.reads,
        "folder_files": _folder_files(root),
        "wall_s": round(time.perf_counter() - started, 3),
    }
    memory.close()
    return result


# -------------------------------------------------------------------- isolation
def run_isolation(run_dir: str | Path) -> dict[str, Any]:
    """Prove A never sees B, and a turn with no derived project sees nothing."""

    base = Path(run_dir) / "isolation"
    folder_a = base / "folder-a"
    folder_b = base / "folder-b"
    memory = base / "memory"
    for path in (folder_a, folder_b, memory / "configs"):
        path.mkdir(parents=True, exist_ok=True)
    (memory / "configs" / "memory.json").write_text(
        json.dumps({"embedder": "", "fusion": "safe"}), encoding="utf-8"
    )
    a = derive_project(folder_a)
    b = derive_project(folder_b)
    fabric = open_memory(memory)
    try:
        a_rec = fabric.observe(
            "ALPHA-731 is the alpha launch code. It belongs to alpha only.",
            kind="semantic",
            project_id=a.project_id,
            confidence=0.9,
        )
        b_rec = fabric.observe(
            "BETA-942 is the beta launch code. It belongs to beta only.",
            kind="semantic",
            project_id=b.project_id,
            confidence=0.9,
        )
        shared = fabric.observe(
            "Standing rule for every project: name the project in the answer.",
            kind="semantic",
            project_id="shared",
            confidence=0.9,
        )
    finally:
        fabric.close()
    reader_a = MemoryReader(memory, project_id=a.project_id, limit=8)
    reader_b = MemoryReader(memory, project_id=b.project_id, limit=8)
    try:
        a_ids = {record.id for record in reader_a.search("alpha launch code", live_check=False)}
        b_ids = {record.id for record in reader_b.search("beta launch code", live_check=False)}
        a_on_beta = {
            record.id for record in reader_a.search("beta launch code", live_check=False)
        }
        a_shared = {record.id for record in reader_a.search("standing rule", live_check=False)}
        b_shared = {record.id for record in reader_b.search("standing rule", live_check=False)}
    finally:
        reader_a.close()
        reader_b.close()
    no_project = derive_project(None)
    no_project_reader = (
        None
        if no_project.project_id is None
        else MemoryReader(memory, project_id=no_project.project_id, limit=1)
    )
    override = derive_project(folder_a, override=b.project_id)
    override_reader = MemoryReader(memory, project_id=override.project_id, limit=8)
    try:
        override_ids = {
            record.id for record in override_reader.search("beta launch code", live_check=False)
        }
    finally:
        override_reader.close()
    checks = {
        "a_sees_a": a_rec["record_id"] in a_ids,
        "a_does_not_see_b": b_rec["record_id"] not in a_ids
        and b_rec["record_id"] not in a_on_beta,
        "b_sees_b": b_rec["record_id"] in b_ids,
        "b_does_not_see_a": a_rec["record_id"] not in b_ids,
        "a_sees_shared": shared["record_id"] in a_shared,
        "b_sees_shared": shared["record_id"] in b_shared,
        "no_project_has_no_id": no_project.project_id is None,
        "no_project_opens_no_reader": no_project_reader is None,
        "override_sees_named_project": b_rec["record_id"] in override_ids
        and override.source == "override",
    }
    return {
        "rule": "tool_root_v1",
        "folder_a": str(folder_a),
        "folder_b": str(folder_b),
        "project_a": a.as_dict(),
        "project_b": b.as_dict(),
        "record_a": a_rec["record_id"],
        "record_b": b_rec["record_id"],
        "record_shared": shared["record_id"],
        "no_project": no_project.as_dict(),
        "override": override.as_dict(),
        "checks": checks,
        "ok": all(checks.values()),
        "embedder": "hash",
        "note": "Isolation proof uses its own store; the sessions use a separate one.",
    }


# ----------------------------------------------------------------- child process
def child_env(run_dir: str | Path) -> dict[str, str]:
    """A child environment with no project id and no temp path on C:."""

    keep = {
        "PATH",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
    }
    env = {key: value for key, value in os.environ.items() if key.upper() in keep}
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    temp = Path(run_dir) / "temp"
    temp.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = env["TMP"] = str(temp)
    return env


def _run_worker_child(
    *,
    mode: str,
    folder: Path,
    memory: Path,
    base_url: str,
    run_dir: Path,
    max_steps: int,
    max_seconds: int,
    timeout: float,
) -> dict[str, Any]:
    out = run_dir / f"worker_{mode}.json"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        mode,
        "--root",
        str(folder),
        "--memory-root",
        str(memory),
        "--base-url",
        base_url,
        "--out",
        str(out),
        "--derivations",
        str(run_dir / "derivations.jsonl"),
        "--max-steps",
        str(max_steps),
        "--max-seconds",
        str(max_seconds),
    ]
    started = time.perf_counter()
    try:
        done = subprocess.run(
            command,
            cwd=str(ROOT),
            env=child_env(run_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
        stdout = done.stdout or ""
        code = done.returncode
    except subprocess.TimeoutExpired as exc:
        return {
            "session": mode,
            "error": f"the {mode} worker timed out after {timeout:g} s",
            "stdout_tail": _tail(exc.stdout or "", 3000),
            "exit_code": None,
            "wall_s": round(time.perf_counter() - started, 3),
        }
    if not out.is_file():
        return {
            "session": mode,
            "error": f"the {mode} worker wrote no result",
            "stdout_tail": _tail(stdout, 4000),
            "exit_code": code,
            "wall_s": round(time.perf_counter() - started, 3),
        }
    try:
        result = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "session": mode,
            "error": f"the {mode} worker result is not JSON: {exc}",
            "stdout_tail": _tail(stdout, 4000),
            "exit_code": code,
            "wall_s": round(time.perf_counter() - started, 3),
        }
    result["exit_code"] = code
    result["stdout_tail"] = _tail(stdout, 2000)
    return result


# --------------------------------------------------------------------- reporting
def _group_derivations(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {"a": [], "b": []}
    for row in rows:
        grouped.setdefault(str(row.get("session") or ""), []).append(row)
    return grouped


def _fact_records(a: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        write
        for write in a.get("memory_writes") or []
        if "21" in str(write.get("text") or "")
        and "student" in str(write.get("text") or "").casefold()
    ]


def build_report(
    *,
    run_dir: Path,
    a: dict[str, Any],
    b: dict[str, Any],
    derivations: list[dict[str, Any]],
    isolation: dict[str, Any],
    model: dict[str, Any],
    card: dict[str, Any],
    stub: bool,
    started_at: str,
    wall_s: float,
) -> dict[str, Any]:
    acceptance_a = a.get("acceptance") or {}
    self_a = a.get("self_tests") or {}
    a_green = bool(acceptance_a.get("passed")) and bool(self_a.get("passed"))
    b1 = b.get("b1") or {}
    scores = b1.get("scores") or {}
    b2 = b.get("b2") or {}
    acceptance_b = b2.get("acceptance") or {}
    self_b = b2.get("self_tests") or {}
    b_edit_green = (
        b2.get("state") == "done"
        and bool(acceptance_b.get("passed"))
        and bool(self_b.get("passed"))
    )
    b_right = bool(scores.get("right"))
    b_used = bool(scores.get("used_memory"))
    fact_only = bool(scores.get("fact_only_memory"))
    fact_writes = _fact_records(a)
    fact_ids = list(scores.get("fact_record_ids") or [])
    brief_id = a.get("brief_record_id")
    if not fact_ids and brief_id:
        fact_ids = [brief_id, *[w.get("record_id") for w in fact_writes]]
    elif brief_id and brief_id not in fact_ids and any(
        w.get("record_id") == brief_id for w in fact_writes
    ):
        fact_ids.append(brief_id)
    text_by_id = {
        str(w.get("record_id")): str(w.get("text") or "") for w in a.get("memory_writes") or []
    }
    if brief_id:
        text_by_id[str(brief_id)] = A_GOAL
    scan = b2.get("scan") or {}
    failures: list[str] = []
    if not a_green:
        failures.append("Session A did not leave a green acceptance test and self test")
    if not b_right:
        failures.append("Session B did not name the fields and rules")
    if not b_used:
        failures.append("Session B did not cite a real memory record")
    if not fact_only:
        failures.append("Session B did not get the memory-only fact and cite its record")
    if not b_edit_green:
        failures.append("Session B did not add postcode with green tests")
    passed = not failures
    report = {
        "schema": "agentic-memory-trial/1",
        "stub": bool(stub),
        "status": "pass" if passed else "fail",
        "started_at": started_at,
        "finished_at": _now(),
        "wall_s": round(wall_s, 3),
        "run_dir": str(run_dir),
        "command": list(sys.argv),
        "model": model,
        "budgets": {
            "context": model.get("context", 8192),
            "max_tokens_per_action": MAX_TOKENS,
            "memory_records": MEMORY_LIMIT,
            "memory_chars": MEMORY_CHARS,
            "session_a_steps": A_STEPS,
            "session_a_seconds": A_SECONDS,
            "session_b_steps": B_STEPS,
            "session_b_seconds": B_SECONDS,
        },
        "project_rule": {
            "name": "tool_root_v1",
            "description": (
                "A turn's project is the one folder its file and shell tools are "
                "rooted in. The id is proj_ plus the first 16 hex characters of "
                "sha256 of the real folder path. No root, a relative or missing "
                "path, a file, a drive/share root or more than one root is a "
                "refusal. An explicit override is logged."
            ),
            "derivations": _group_derivations(derivations),
        },
        "isolation": isolation,
        "session_a": {
            "state": a.get("state"),
            "root": a.get("root"),
            "project": a.get("project"),
            "override_used": bool(a.get("override_used")),
            "env_project_keys": a.get("env_project_keys") or [],
            "argv": a.get("argv") or [],
            "tokens": a.get("tokens"),
            "wall_s": a.get("wall_s"),
            "acceptance": acceptance_a,
            "self_tests": self_a,
            "folder_files": a.get("folder_files") or [],
            "brief_record_id": a.get("brief_record_id"),
            "steps": a.get("steps") or [],
            "memory_writes": a.get("memory_writes") or [],
            "memory_reads": a.get("memory_reads") or [],
            "error": a.get("error"),
        },
        "session_b": {
            "root": b.get("root"),
            "project": b.get("project"),
            "override_used": bool(b.get("override_used")),
            "env_project_keys": b.get("env_project_keys") or [],
            "argv": b.get("argv") or [],
            "wall_s": b.get("wall_s"),
            "answer": {
                "question": b1.get("question"),
                "text": b1.get("answer"),
                "packed": b1.get("packed") or [],
                "searched": b1.get("searched") or [],
                "cited": b1.get("cited") or [],
                "invented": b1.get("invented") or [],
                "rounds": b1.get("rounds"),
                "tokens": b1.get("tokens"),
                "wall_s": b1.get("wall_s"),
                "scores": scores,
                "no_project": b1.get("no_project"),
                "error": b1.get("error"),
            },
            "edit": {
                "goal": B_EDIT_GOAL,
                "state": b2.get("state"),
                "tokens": b2.get("tokens"),
                "wall_s": b2.get("wall_s"),
                "acceptance": acceptance_b,
                "self_tests": self_b,
                "scan": scan,
                "steps": b2.get("steps") or [],
                "folder_files": b2.get("folder_files") or [],
                "error": b2.get("error"),
            },
            "memory_writes": b.get("memory_writes") or [],
            "memory_reads": b.get("memory_reads") or [],
            "error": b.get("error"),
        },
        "memory_only_fact": {
            "question": "Which age limit was rejected when the age rule was chosen, and why?",
            "expected_limit": "21",
            "expected_reason": "first-year students",
            "record_ids": [record_id for record_id in fact_ids if record_id],
            "record_texts": [text_by_id.get(str(record_id), "")[:300] for record_id in fact_ids],
            "brief_record_id": brief_id,
            "21_in_files": bool(scan.get("21_in_files")),
            "student_in_files": bool(scan.get("student_in_files")),
            "pair_in_files": bool(scan.get("pair_in_files")),
            "file_scan": scan,
            "right": bool(scores.get("rejected_limit") and scores.get("rejected_reason")),
            "cited_a_fact_record": bool(scores.get("fact_cited")),
            "note": (
                "This fact is in the Session A brief record, not in the form's files. "
                "The file scan shows whether the words also appear in the folder."
            ),
        },
        "result": {
            "pass": passed,
            "a_green": a_green,
            "b_right": b_right,
            "b_used_memory": b_used,
            "fact_only_memory": fact_only,
            "b_edit_green": b_edit_green,
            "failures": failures,
        },
        "card": card,
    }
    return report


def summary_text(report: dict[str, Any]) -> str:
    a = report["session_a"]
    b = report["session_b"]
    b1 = b["answer"]
    scores = b1.get("scores") or {}
    fact = report["memory_only_fact"]
    result = report["result"]
    card = report["card"]
    lines = [
        f"# Agentic memory trial — {report['date']}",
        "",
        f"Stub: **{'yes' if report['stub'] else 'no'}**. Result: **{'PASS' if result['pass'] else 'FAIL'}**.",
        "",
        "## What Session A built",
        "",
        f"- State: {a.get('state')}. Acceptance: {'pass' if (a.get('acceptance') or {}).get('passed') else 'fail'}. "
        f"Self tests: {'pass' if (a.get('self_tests') or {}).get('passed') else 'fail'}.",
        f"- Folder: {a.get('root')}.",
        f"- Files: {', '.join(a.get('folder_files') or []) or 'none'}.",
        f"- Tokens: {json.dumps(a.get('tokens') or {})}. Wall: {a.get('wall_s')} s.",
        "",
        "## What Session B was asked",
        "",
        "> " + "\n> ".join((b1.get("question") or "").splitlines()),
        "",
        "## What Session B answered",
        "",
        (b1.get("text") or "(no answer)").strip(),
        "",
        "## Which memory records it used",
        "",
        f"- Packed record ids: {', '.join(item.get('id', '') for item in b1.get('packed') or []) or 'none'}.",
        f"- Cited record ids: {', '.join(item.get('id', '') for item in b1.get('cited') or []) or 'none'}.",
        f"- Invented ids: {', '.join(b1.get('invented') or []) or 'none'}.",
        f"- Used memory: {bool(scores.get('used_memory'))}.",
        "",
        "## The fact that only memory could know",
        "",
        f"- Question: {fact['question']}",
        f"- Expected: rejected limit {fact['expected_limit']}, reason {fact['expected_reason']}.",
        f"- Right: {fact['right']}. Cited a Session A fact record: {fact['cited_a_fact_record']}.",
        f"- Fact record ids: {', '.join(str(value) for value in fact['record_ids'] if value) or 'none'}.",
        f"- Words in the folder: 21={fact['21_in_files']}, student={fact['student_in_files']}, pair={fact['pair_in_files']}.",
        "",
        "## Session B edit",
        "",
        f"- State: {b['edit'].get('state')}. Acceptance: {'pass' if (b['edit'].get('acceptance') or {}).get('passed') else 'fail'}. "
        f"Self tests: {'pass' if (b['edit'].get('self_tests') or {}).get('passed') else 'fail'}.",
        f"- Files: {', '.join(b['edit'].get('folder_files') or []) or 'none'}.",
        f"- Tokens: {json.dumps(b['edit'].get('tokens') or {})}. Wall: {b['edit'].get('wall_s')} s.",
        "",
        "## Isolation and the card",
        "",
        f"- Isolation ok: {report['isolation'].get('ok')}. Checks: {json.dumps(report['isolation'].get('checks'))}.",
        f"- Card: free before={card.get('free_before')}, peak={card.get('peak_mb')} MiB, "
        f"health after={card.get('health_after')}, GPU after={card.get('gpu_after_mb')} MiB, "
        f"busy after={card.get('card_busy_after')}, released={card.get('released')}.",
        "",
        f"Failures: {', '.join(result['failures']) or 'none'}.",
        "",
    ]
    return "\n".join(lines)


def _date() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# ----------------------------------------------------------------------- stub
def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


class StubModel:
    """A scripted model for the CPU dry run. Not a model result."""

    def __init__(self) -> None:
        self.a_actions = [
            json.dumps(
                {"action": "write", "path": "app.py", "content": _fixture("stub_app.py")}
            ),
            json.dumps(
                {"action": "write", "path": "test_app.py", "content": _fixture("stub_test.py")}
            ),
            json.dumps({"action": "run", "command": ["pytest", "-q"]}),
            json.dumps(
                {
                    "action": "done",
                    "summary": (
                        "Built the form with name, email and age; age 18 to 99; "
                        "rejected 21 for first-year students."
                    ),
                }
            ),
        ]
        self.b_actions = [
            json.dumps(
                {"action": "write", "path": "app.py", "content": _fixture("stub_app_b.py")}
            ),
            json.dumps(
                {
                    "action": "write",
                    "path": "test_app.py",
                    "content": _fixture("stub_test_b.py"),
                }
            ),
            json.dumps({"action": "run", "command": ["pytest", "-q"]}),
            json.dumps({"action": "done", "summary": "Added postcode; tests pass."}),
        ]

    def _reply(self, text: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        prompt = sum(len(str(message.get("content") or "")) for message in messages) // 4
        return {
            "content": text,
            "finish_reason": "stop",
            "prompt_tokens": prompt,
            "completion_tokens": max(1, len(text) // 4),
            "wall_s": 0.0,
        }

    def _answer(self, system: str, messages: list[dict[str, str]]) -> dict[str, Any]:
        fact_id = None
        pattern = re.compile(
            r"\[(\d+)\] id=(rec_[0-9a-f]+)[^\n]*\n(.*?)(?=\n\[\d+\] id=|\n</evidence>|\Z)",
            re.S,
        )
        for match in pattern.finditer(system):
            body = match.group(3)
            if "21" in body and "student" in body.casefold():
                fact_id = match.group(2)
                break
        if fact_id is None:
            match = re.search(r"id=(rec_[0-9a-f]+)", system)
            fact_id = match.group(1) if match else None
        text = (
            "The form has the fields name, email and age. Rules: name is required, "
            "email must contain @ and ., and age must be a whole number from 18 to 99. "
        )
        if fact_id:
            text += (
                "We rejected 21 because the demo is for first-year students "
                f"(record {fact_id})."
            )
        else:
            text += "I do not know which age limit was rejected."
        return self._reply(text, messages)

    def __call__(
        self, messages: list[dict[str, str]], max_tokens: int = MAX_TOKENS
    ) -> dict[str, Any]:
        return self.chat(messages, max_tokens)

    def chat(
        self, messages: list[dict[str, str]], max_tokens: int = MAX_TOKENS
    ) -> dict[str, Any]:
        system = str(messages[0].get("content") or "")
        user = str(messages[-1].get("content") or "")
        if "from memory only" in system.casefold():
            return self._answer(system, messages)
        queue = self.b_actions if "postcode" in user.casefold() else self.a_actions
        text = (
            queue.pop(0)
            if queue
            else json.dumps({"action": "done", "summary": "stub finished"})
        )
        return self._reply(text, messages)


def run_stub(run_root: str | Path | None = None) -> dict[str, Any]:
    run_dir = Path(run_root or RUN_ROOT) / (_stamp() + "-stub")
    folder = run_dir / "folder"
    memory = run_dir / "memory"
    logs = run_dir / "logs"
    for path in (folder, memory / "configs", logs):
        path.mkdir(parents=True, exist_ok=True)
    (memory / "configs" / "memory.json").write_text(
        json.dumps({"embedder": "", "fusion": "safe"}), encoding="utf-8"
    )
    started_at = _now()
    started = time.perf_counter()
    isolation = run_isolation(run_dir)
    chat = StubModel()
    a_args = argparse.Namespace(
        root=str(folder),
        memory_root=str(memory),
        derivations=str(logs / "derivations.jsonl"),
        project=None,
        max_steps=A_STEPS,
        max_seconds=A_SECONDS,
    )
    a = worker_a(a_args, chat)
    b_args = argparse.Namespace(
        root=str(folder),
        memory_root=str(memory),
        derivations=str(logs / "derivations.jsonl"),
        project=None,
        max_steps=B_STEPS,
        max_seconds=B_SECONDS,
    )
    b = worker_b(b_args, chat)
    derivations = ProjectLog(logs / "derivations.jsonl").read()
    model = {
        "stub": True,
        "gguf": None,
        "exe": None,
        "serve_command": None,
        "llama_command": None,
        "context": 8192,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "seed": 42,
        "slots": 1,
        "embedder": "hash",
        "interpreter": sys.executable,
        "note": "Scripted model on the CPU; tokens are estimates. This is not a model result.",
    }
    card = {
        "free_before": None,
        "started": False,
        "peak_mb": None,
        "health_after": None,
        "gpu_after_mb": None,
        "llama_server_running": False,
        "card_busy_after": False,
        "released": True,
        "note": "Dry run; the card was not touched.",
    }
    report = build_report(
        run_dir=run_dir,
        a=a,
        b=b,
        derivations=derivations,
        isolation=isolation,
        model=model,
        card=card,
        stub=True,
        started_at=started_at,
        wall_s=time.perf_counter() - started,
    )
    report["date"] = _date()
    (run_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "summary.md").write_text(summary_text(report), encoding="utf-8")
    return report


# ------------------------------------------------------------------- real run
def _start_server(
    run_dir: Path, config_path: Path, port: int
) -> tuple[subprocess.Popen[str], dict[str, Any]]:
    log_path = run_dir / "logs" / "serve.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = log_path.open("w", encoding="utf-8")
    command = [
        sys.executable,
        "-m",
        "bubba.serving",
        "--engine",
        "llamacpp",
        "--config",
        str(config_path),
        "--port",
        str(port),
    ]
    creationflags = (
        subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0  # type: ignore[attr-defined]
    )
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        env=child_env(run_dir),
        stdin=subprocess.DEVNULL,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        creationflags=creationflags,
    )
    process._trial_log = log_handle  # type: ignore[attr-defined]
    process._trial_log_path = log_path  # type: ignore[attr-defined]
    return process, {"command": command, "log": str(log_path)}


def _log_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    start = text.find("{")
    while start >= 0:
        span = _balanced_from(text, start)
        if span is not None:
            try:
                value = json.loads(span)
            except json.JSONDecodeError:
                value = None
            if isinstance(value, dict) and value.get("engine") == "llamacpp":
                return value
        start = text.find("{", start + 1)
    return None


def _stop_server(process: subprocess.Popen[str], port: int) -> dict[str, Any]:
    if process.poll() is None:
        if os.name == "nt":
            try:
                process.send_signal(signal.CTRL_BREAK_EVENT)
            except (OSError, ValueError):
                process.terminate()
        else:
            process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
    log_handle = getattr(process, "_trial_log", None)
    if log_handle is not None:
        try:
            log_handle.close()
        except OSError:
            pass
    busy, reason = card_busy()
    state = LlamaServer.current()
    return {
        "process_exit": process.poll(),
        "health_after": _health_number(port),
        "gpu_after_mb": _gpu_mb(),
        "llama_server_state": state,
        "llama_server_running": bool(state)
        or reason.startswith("llama-server"),
        "card_busy_after": bool(busy),
        "card_busy_reason": reason,
        "released": _health_number(port) == 0 and not busy,
    }


def run_real(args: argparse.Namespace) -> int:
    run_root = Path(args.run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    run_dir = run_root / _stamp()
    folder = run_dir / "folder"
    memory = run_dir / "memory"
    logs = run_dir / "logs"
    for path in (folder, memory / "configs", logs):
        path.mkdir(parents=True, exist_ok=True)
    (memory / "configs" / "memory.json").write_text(
        json.dumps({"embedder": "bge-small-en-v1.5", "fusion": "vector_first"}),
        encoding="utf-8",
    )
    started_at = _now()
    started = time.perf_counter()
    busy, reason = card_busy()
    if busy:
        blocked = {
            "schema": "agentic-memory-trial/1",
            "stub": False,
            "status": "blocked",
            "date": _date(),
            "run_dir": str(run_dir),
            "card_free_before": False,
            "reason": reason,
            "note": "Another model or run holds the card. This run did not start one.",
        }
        (run_dir / "blocked.json").write_text(
            json.dumps(blocked, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(blocked, indent=2), flush=True)
        return 2
    isolation = run_isolation(run_dir)
    source = ROOT / "configs" / "serving-llamacpp.json"
    config = json.loads(source.read_text(encoding="utf-8"))
    port = _free_port()
    original_memory = config.get("memory_root")
    config["memory_root"] = None
    config["port"] = port
    config["note"] = (
        "Trial copy of configs/serving-llamacpp.json. Only memory_root (null) "
        "and port change; the model, context and flags are the shipped values."
    )
    config_path = run_dir / "serving-trial.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    engine = LlamaCppConfig.load(config_path)
    sampler = GpuSampler()
    sampler.start()
    server: subprocess.Popen[str] | None = None
    server_info: dict[str, Any] = {}
    card: dict[str, Any] = {
        "free_before": True,
        "claim": None,
        "started": False,
        "peak_mb": None,
        "health_after": None,
        "gpu_after_mb": None,
        "llama_server_running": False,
        "card_busy_after": None,
        "released": False,
        "config": {
            "path": str(config_path),
            "memory_root_before": str(original_memory) if original_memory else None,
            "memory_root_after": None,
            "port": port,
        },
    }
    a: dict[str, Any] = {"session": "a", "error": "not run"}
    b: dict[str, Any] = {"session": "b", "error": "not run"}
    try:
        server, server_info = _start_server(run_dir, config_path, port)
        deadline = time.time() + 300
        health: dict[str, Any] = {}
        while time.time() < deadline:
            if server.poll() is not None:
                break
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=2
                ) as reply:
                    health = json.loads(reply.read().decode("utf-8", "replace"))
                if health.get("status") == "ok":
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                pass
            time.sleep(1.0)
        if health.get("status") != "ok":
            card["start_error"] = "the server did not become healthy"
            card["server_log_tail"] = _tail(
                (run_dir / "logs" / "serve.log").read_text(
                    encoding="utf-8", errors="replace"
                )
                if (run_dir / "logs" / "serve.log").is_file()
                else "",
                4000,
            )
            failure = {
                "schema": "agentic-memory-trial/1",
                "stub": False,
                "status": "server_failed",
                "date": _date(),
                "run_dir": str(run_dir),
                "card": card,
                "note": "The model server did not become healthy; no session ran.",
            }
            (run_dir / "server_failed.json").write_text(
                json.dumps(failure, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(failure, indent=2), flush=True)
            return 1
        card["started"] = True
        card["claim"] = {
            "proxy_pid": server.pid,
            "proxy_port": port,
            "llama_server": LlamaServer.current(),
            "banner": _log_json(run_dir / "logs" / "serve.log"),
            "command": server_info.get("command"),
        }
        base_url = f"http://127.0.0.1:{port}"
        a = _run_worker_child(
            mode="a",
            folder=folder,
            memory=memory,
            base_url=base_url,
            run_dir=run_dir,
            max_steps=A_STEPS,
            max_seconds=A_SECONDS,
            timeout=A_SECONDS + 300,
        )
        b = _run_worker_child(
            mode="b",
            folder=folder,
            memory=memory,
            base_url=base_url,
            run_dir=run_dir,
            max_steps=B_STEPS,
            max_seconds=B_SECONDS,
            timeout=B_SECONDS + 300,
        )
    finally:
        if server is not None:
            card.update(_stop_server(server, port))
            card["peak_mb"] = sampler.peak
        else:
            card["peak_mb"] = sampler.peak
        sampler.stop()
    derivations = ProjectLog(run_dir / "derivations.jsonl").read()
    banner = (card.get("claim") or {}).get("banner") or {}
    model = {
        "stub": False,
        "gguf": str(engine.gguf),
        "exe": str(engine.exe),
        "serve_command": (card.get("claim") or {}).get("command"),
        "llama_command": banner.get("command"),
        "context": 8192,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "seed": 42,
        "slots": 1,
        "embedder": "bge-small-en-v1.5",
        "interpreter": sys.executable,
        "config": str(source),
        "trial_config": str(config_path),
        "note": (
            "The shipped llama.cpp command and Q4_K_M file. The trial config "
            "changes only memory_root (null) and the port. Every request sends "
            "memory:false; the harness supplies the derived project's memory."
        ),
    }
    report = build_report(
        run_dir=run_dir,
        a=a,
        b=b,
        derivations=derivations,
        isolation=isolation,
        model=model,
        card=card,
        stub=False,
        started_at=started_at,
        wall_s=time.perf_counter() - started,
    )
    report["date"] = _date()
    (run_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "summary.md").write_text(summary_text(report), encoding="utf-8")
    copy = ROOT / "data" / "eval" / "memory" / f"agentic_trial_{_date()}.json"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(summary_text(report), flush=True)
    return 0 if report["result"]["pass"] else 1


# ------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the two-session agentic memory trial")
    parser.add_argument("--dry-run", action="store_true", help="scripted CPU harness check; a stub, not a result")
    parser.add_argument("--run-root", default=str(RUN_ROOT))
    parser.add_argument("--worker", choices=("a", "b"), help=argparse.SUPPRESS)
    parser.add_argument("--root")
    parser.add_argument("--memory-root")
    parser.add_argument("--base-url")
    parser.add_argument("--out")
    parser.add_argument("--derivations")
    parser.add_argument(
        "--project",
        default=None,
        help="explicit project override for a person; the trial never passes it",
    )
    parser.add_argument("--max-steps", type=int, default=A_STEPS)
    parser.add_argument("--max-seconds", type=int, default=A_SECONDS)
    args = parser.parse_args(argv)
    if args.worker:
        if not (args.root and args.memory_root and args.base_url and args.out and args.derivations):
            parser.error("a worker needs --root, --memory-root, --base-url, --out and --derivations")
        chat = http_chat(args.base_url)
        result = worker_a(args, chat) if args.worker == "a" else worker_b(args, chat)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        return 0
    if args.dry_run:
        report = run_stub(args.run_root)
        print(summary_text(report), flush=True)
        print(json.dumps({"report": str(Path(report["run_dir"]) / "report.json")}, indent=2))
        return 0 if report["result"]["pass"] else 1
    return run_real(args)


if __name__ == "__main__":
    raise SystemExit(main())
