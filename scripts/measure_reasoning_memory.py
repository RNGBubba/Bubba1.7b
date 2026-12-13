"""Measure memory inside the reasoning loop against memory packed in the prompt.

The design is fixed before the card is touched. There are three arms on the
same model, store and questions:

* ``packed``: today's path. The proxy searches memory and puts the relevance-
  gated block in the prompt. This is the control.
* ``tool_thinking_off``: memory is a search tool and a read-one-record tool.
  The model decides, and must name the record it used.
* ``tool_thinking_on``: the same tools with ``enable_thinking`` on.

The report records one row per answer: correct against the gold record, the
gold record citation, tool calls, prompt and output tokens, wall time and peak
GPU memory. A correct hint with no gold source fails. The harness never changes
the shipped serve command; the real run builds the same config with one
overridden field per arm and stops the model before the next arm.

The CPU proof is ``--stub``: a scripted OpenAI-shaped answerer runs the same
selection, packed block and tool loop with no model and no card. Its answer
knows each question's gold id, so it proves the plumbing, not model quality.
The report says ``stub: true``.

The subset is the first 10 same-word and first 10 different-word frozen
questions whose gold id is in the top 20 of the frozen 6,103-record store at
selection time (``live_check=False``). The store is copied to a temporary
folder first; the source store is never written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from bubba.cognition.memory.config import DEFAULT_PROJECT, visible_projects
from bubba.serving.llamacpp import (
    DEFAULT_CONFIG,
    AlreadyRunning,
    LlamaCppApp,
    LlamaCppConfig,
    LlamaServer,
    card_busy,
    wait_for_proxy,
)
from bubba.serving.memory import (
    MemoryReader,
    answer_is_refusal,
    prepare_chat,
    safe_text,
)
from bubba.serving.tool_loop import ToolBox, ToolLoop

DEFAULT_FROZEN = PROJECT / "data/eval/memory/real_questions_frozen_2026-12-12.json"
DEFAULT_SOURCE = PROJECT / "data/eval/memory/real_questions.json"
DEFAULT_STORE = PROJECT / "real-store"
REAL_CONFIG = PROJECT / "configs" / "memory-real.json"
DEFAULT_SHAPE = PROJECT / "data/eval/memory/reasoning_memory_report_shape.json"
DEFAULT_STUB_REPORT = PROJECT / "reports/reasoning_memory_stub_2026-12-12.json"
DEFAULT_RUN_REPORT = PROJECT / "reports/reasoning_memory_2026-12-12.json"
TEMP_ROOT = PROJECT.parent / "BubbaAIv2-tmp"

ARMS = ("packed", "tool_thinking_off", "tool_thinking_on")
CONTROL = "packed"
SCHEMA = "reasoning-memory/1"
ID_PATTERN = re.compile(r"\brec_[A-Za-z0-9_]+\b")
SOURCE_PATTERN = re.compile(
    r"\[source:\s*([^|\]\r\n]+?)\s*(?:\|\s*heading:\s*([^\]\r\n]+?))?\]",
    re.IGNORECASE,
)

TOOL_SYSTEM = (
    "Use this machine's memory when the answer may be there. Call search_memory "
    "first. Call read_record to read one record by id. Answer only from the "
    "records you read, and name the record id and its source in the answer. If "
    "the records do not answer the question, say \"I do not know\" and do not "
    "invent an id."
)

READ_RECORD_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_record",
        "description": (
            "Read one memory record by id. Use it after search_memory; it returns "
            "the record's id, source, kind and text."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "record_id": {
                    "type": "string",
                    "description": "The record id, for example rec_real_...",
                }
            },
            "required": ["record_id"],
            "additionalProperties": False,
        },
    },
}

_STOP = frozenset(
    """
    a an and are as at be been by can could did do does for from had has have
    how i if in into is it its may might must my no not of on only or our
    please shall should so tell than that the their them these they this those
    to use used was we were what when where which who why will with would you
    your about access answer answers code codes id ids memory name named question
    record records say source sources the with record
    """.split()
)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def terms(text: str) -> set[str]:
    """The content words a hint and an answer are compared on."""

    found = {
        token.strip("._/-:")
        for token in re.findall(r"[a-z0-9][a-z0-9_.:/-]*", str(text or "").lower())
    }
    return {
        token
        for token in found
        if token
        and token not in _STOP
        and (len(token) >= 3 or any(char.isdigit() for char in token))
    }


def cited_ids(text: str | None) -> set[str]:
    return set(ID_PATTERN.findall(str(text or "")))


def _source_from_text(text: str) -> str:
    match = SOURCE_PATTERN.search(str(text or ""))
    if not match:
        return "none"
    source = (match.group(1) or "").strip()
    heading = (match.group(2) or "").strip()
    if source and heading:
        return f"{source} > {heading}"
    return source or "none"


def _spec_name(spec: dict[str, Any]) -> str:
    return str((spec.get("function") or {}).get("name") or "")


class ReadOneRecord:
    """Read one active record from the frozen store, read-only and bounded."""

    def __init__(self, db_path: str | Path, *, project_id: str = DEFAULT_PROJECT) -> None:
        self.db_path = Path(db_path)
        self.project_id = project_id

    def __call__(self, arguments: dict[str, Any]) -> str:
        record_id = str(arguments.get("record_id") or "").strip()
        if not ID_PATTERN.fullmatch(record_id):
            return "error: record_id is not a memory record id"
        if not self.db_path.is_file():
            return f"error: no memory store at {self.db_path}"
        first, second = visible_projects(self.project_id)
        connection = sqlite3.connect(
            f"file:{self.db_path.as_posix()}?mode=ro", uri=True
        )
        try:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT id, kind, content, status, tombstoned, project_id "
                "FROM memory_record WHERE id = ? AND project_id IN (?, ?)",
                (record_id, first, second),
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return f"error: no such record {record_id}"
        if row["tombstoned"] or row["status"] not in ("active", "disputed"):
            return f"error: record {record_id} is not visible"
        source = _source_from_text(row["content"])
        return (
            f"<record id={record_id} source={source} kind={row['kind']}>\n"
            f"{safe_text(row['content'])}\n</record>"
        )


class MemoryToolBox(ToolBox):
    """Only the two memory tools; the file tools are not offered."""

    _ALLOWED = frozenset({"search_memory", "read_record"})

    def specs(self) -> list[dict[str, Any]]:
        return [
            spec for spec in super().specs() if _spec_name(spec) in self._ALLOWED
        ]

    def run(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in self._ALLOWED:
            return f"error: no tool named {name!r}"
        return super().run(name, arguments)


def store_stats(root: str | Path) -> dict[str, Any]:
    root = Path(root).resolve()
    db = root / "store" / "memory.sqlite3"
    if not db.is_file():
        raise FileNotFoundError(f"no memory store at {db}")
    connection = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        rows = int(
            connection.execute("SELECT COUNT(*) FROM memory_record").fetchone()[0]
        )
        active = int(
            connection.execute(
                "SELECT COUNT(*) FROM memory_record "
                "WHERE status IN ('active','disputed') AND tombstoned = 0"
            ).fetchone()[0]
        )
        schema = int(connection.execute("PRAGMA user_version").fetchone()[0])
    finally:
        connection.close()
    wal = db.with_name(db.name + "-wal")
    return {
        "root": str(root),
        "db": str(db),
        "sha256": sha256_file(db),
        "size_bytes": db.stat().st_size,
        "mtime": datetime.fromtimestamp(db.stat().st_mtime, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "records": rows,
        "active": active,
        "schema_version": schema,
        "wal_bytes": wal.stat().st_size if wal.is_file() else 0,
    }


def check_store(root: str | Path, frozen: dict[str, Any]) -> dict[str, Any]:
    stats = store_stats(root)
    if stats["sha256"] != frozen["store_sha256"]:
        raise RuntimeError(
            f"the store hash changed: {stats['sha256']} != {frozen['store_sha256']}"
        )
    counts = frozen.get("counts") or {}
    if counts.get("records") is not None and stats["records"] != int(counts["records"]):
        raise RuntimeError(
            f"the store has {stats['records']} records; the frozen set says "
            f"{counts['records']}"
        )
    if counts.get("active") is not None and stats["active"] != int(counts["active"]):
        raise RuntimeError(
            f"the store has {stats['active']} active records; the frozen set says "
            f"{counts['active']}"
        )
    return stats


def load_frozen(
    frozen_path: str | Path, source_path: str | Path
) -> tuple[dict[str, Any], dict[str, str]]:
    frozen_path = Path(frozen_path)
    source_path = Path(source_path)
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source_hash = sha256_file(source_path)
    if source_hash != frozen.get("source_sha256"):
        raise RuntimeError(
            f"the question source hash changed: {source_hash} != "
            f"{frozen.get('source_sha256')}"
        )
    hints = {
        str(question["id"]): str(question.get("answer_hint") or "")
        for question in source.get("questions") or []
    }
    missing = [
        str(question["id"])
        for question in frozen.get("questions") or []
        if not hints.get(str(question["id"]))
    ]
    if missing:
        raise RuntimeError(f"no answer hint for {', '.join(missing)}")
    return frozen, hints


def memory_settings() -> dict[str, str]:
    """The real-store owner's embedder and fusion, without its store_dir.

    ``configs/memory-real.json`` is the real store's config. Its ``store_dir``
    points at the source, so the copy gets its own ``store`` and only the
    embedder and fusion are copied. If the config is missing, the frozen
    store's BGE/vector-first values are the fallback.
    """

    data: dict[str, Any] = {}
    try:
        loaded = json.loads(REAL_CONFIG.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
    except (OSError, json.JSONDecodeError):
        pass
    return {
        "embedder": str(data.get("embedder") or "bge-small-en-v1.5"),
        "fusion": str(data.get("fusion") or "vector_first"),
    }


def copy_store(
    root: str | Path, settings: dict[str, str] | None = None
) -> tuple[Path, Path]:
    """Copy the store and give the copy the real store's embedder config.

    The source ``real-store`` has no ``configs`` folder: its evaluation
    config is ``configs/memory-real.json`` in the project root. A copy must
    not read that config's ``store_dir`` (it points back at the source), so
    the copy gets a small ``configs/memory.json`` with the same embedder and
    fusion and the copy's own ``store`` folder. The source is never opened
    for writing.
    """

    settings = settings or memory_settings()
    root = Path(root).resolve()
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    base = Path(
        tempfile.mkdtemp(prefix="reasoning_memory_", dir=str(TEMP_ROOT))
    )
    working = base / "real-store"
    working.mkdir(parents=True)
    shutil.copytree(root / "store", working / "store")
    config_dir = working / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "memory.json").write_text(
        json.dumps(
            {
                "embedder": settings["embedder"],
                "fusion": settings["fusion"],
                "procedure_stale_days": 90,
                "note": "Temporary copy for the reasoning-loop memory test.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return working, base


def select_questions(
    frozen: dict[str, Any],
    hints: dict[str, str],
    reader: MemoryReader,
    *,
    limit: int = 20,
    per_split: int = 10,
    id_limit: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Take the subset the frozen store really answers, 10 + 10 when it can."""

    candidates: list[dict[str, Any]] = []
    for question in frozen.get("questions") or []:
        hits = reader.search(
            str(question["question"]), limit=id_limit, live_check=False
        )
        retrieved = [hit.id for hit in hits]
        ranks = [
            retrieved.index(record_id) + 1
            for record_id in question["gold_ids"]
            if record_id in retrieved
        ]
        if not ranks:
            continue
        candidates.append(
            {
                "id": str(question["id"]),
                "split": str(question["split"]),
                "question": str(question["question"]),
                "gold_ids": list(question["gold_ids"]),
                "answer_hint": hints[str(question["id"])],
                "gold_rank": min(ranks),
                "hits_at_20": len(ranks),
                "retrieved_ids": retrieved,
            }
        )
    selected: list[dict[str, Any]] = []
    for split in ("same_words", "different_words"):
        chosen = [item for item in candidates if item["split"] == split][:per_split]
        selected.extend(chosen)
    if len(selected) < limit:
        chosen_ids = {item["id"] for item in selected}
        for item in candidates:
            if len(selected) >= limit:
                break
            if item["id"] not in chosen_ids:
                selected.append(item)
                chosen_ids.add(item["id"])
    same = sum(1 for item in selected if item["split"] == "same_words")
    different = sum(1 for item in selected if item["split"] == "different_words")
    meta = {
        "rule": (
            f"first {per_split} same_words and first {per_split} different_words "
            f"in frozen file order whose gold id is in the top {id_limit} of the "
            f"frozen store at selection time (live_check=False); fill from the "
            f"other split only if one split is short"
        ),
        "frozen_questions": len(frozen.get("questions") or []),
        "candidates": len(candidates),
        "selected": len(selected),
        "same_words": same,
        "different_words": different,
        "shortfall": max(0, limit - len(selected)),
        "store_sha256": frozen.get("store_sha256"),
        "frozen_on": frozen.get("frozen_on"),
        "questions": selected,
    }
    return selected, meta


def score_question(
    question: dict[str, Any],
    answer: str | None,
    used_ids: set[str],
) -> dict[str, Any]:
    """The hard source gate, the hint content gate and the raw evidence."""

    gold = {str(item) for item in question.get("gold_ids") or []}
    used = {str(item) for item in used_ids}
    named = cited_ids(answer)
    gold_cited = bool(named & gold)
    grounded = bool(named & used)
    source_ok = gold_cited and grounded
    refusal = answer_is_refusal(answer)
    hint_terms = terms(str(question.get("answer_hint") or ""))
    answer_terms = terms(answer)
    overlap = (
        round(len(hint_terms & answer_terms) / len(hint_terms), 4)
        if hint_terms
        else 1.0
    )
    content_ok = overlap >= 0.5
    return {
        "correct": bool(source_ok and content_ok and not refusal),
        "source_ok": source_ok,
        "grounded": grounded,
        "gold_cited": gold_cited,
        "content_ok": content_ok,
        "hint_overlap": overlap,
        "refusal": refusal,
        "cited_ids": sorted(named),
        "ungrounded_ids": sorted(named - used),
        "invented_ids": sorted(named - used - gold),
    }


def _base_row(question: dict[str, Any]) -> dict[str, Any]:
    return {
        "question_id": question["id"],
        "split": question["split"],
        "question": question["question"],
        "gold_ids": list(question["gold_ids"]),
        "gold_rank": question.get("gold_rank"),
        "answer_hint": question.get("answer_hint"),
        "answer": "",
        "correct": False,
        "source_ok": False,
        "grounded": False,
        "gold_cited": False,
        "content_ok": False,
        "hint_overlap": 0.0,
        "refusal": False,
        "cited_ids": [],
        "ungrounded_ids": [],
        "invented_ids": [],
        "tool_calls": [],
        "tool_output_ids": [],
        "tool_outputs": [],
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "prompt_tokens_by_round": [],
        "completion_tokens_by_round": [],
        "wall_s": 0.0,
        "peak_gpu_mb": None,
        "finish_reasons": [],
        "memory": None,
        "error": None,
        "rounds": 0,
        "cap_reached": False,
        "cap_before_tool": False,
        "used_gold": False,
    }


def _usage_tokens(usage: dict[str, Any], timings: dict[str, Any]) -> tuple[int, int]:
    prompt = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    completion = int(
        usage.get("completion_tokens") or timings.get("predicted_n") or 0
    )
    return prompt, completion


def _tool_call_records(
    steps: list[Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    calls: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []
    used: set[str] = set()
    for step in steps:
        used.update(cited_ids(step.output))
        calls.append(
            {
                "round": step.round,
                "name": step.name,
                "arguments": step.arguments,
            }
        )
        outputs.append(
            {
                "round": step.round,
                "name": step.name,
                "arguments": step.arguments,
                "output": step.output,
            }
        )
    return calls, outputs, used


def _usage_rounds(
    usages: list[dict[str, Any]], timings: list[dict[str, Any]]
) -> tuple[list[int], list[int]]:
    prompt_by_round: list[int] = []
    completion_by_round: list[int] = []
    # A cut round can carry usage without a timings chunk, so the lists are
    # not always the same length: read the usage side and fall back to no
    # timing rather than silently dropping the round.
    for index, usage in enumerate(usages):
        timing = timings[index] if index < len(timings) else {}
        prompt, completion = _usage_tokens(
            dict(usage or {}), dict(timing or {})
        )
        prompt_by_round.append(prompt)
        completion_by_round.append(completion)
    return prompt_by_round, completion_by_round


def _apply_tool_partial(
    row: dict[str, Any],
    question: dict[str, Any],
    exc: Exception,
    *,
    thinking: bool,
) -> None:
    """Keep the calls and usage the loop spent before it stopped."""

    partial = getattr(exc, "partial", None) or {}
    steps = list(partial.get("steps") or [])
    calls, outputs, used = _tool_call_records(steps)
    prompt_by_round, completion_by_round = _usage_rounds(
        list(partial.get("usage") or []), list(partial.get("timings") or [])
    )
    row.update(score_question(question, "", used))
    row.update(
        {
            "tool_calls": calls,
            "tool_outputs": outputs,
            "tool_output_ids": sorted(used),
            "prompt_tokens": sum(prompt_by_round),
            "completion_tokens": sum(completion_by_round),
            "prompt_tokens_by_round": prompt_by_round,
            "completion_tokens_by_round": completion_by_round,
            "finish_reasons": list(partial.get("finish_reasons") or []),
            "rounds": int(partial.get("rounds") or 0),
            "cap_reached": bool(partial.get("cap_reached")),
            "cap_before_tool": bool(partial.get("cap_before_tool")),
            "used_gold": bool(set(question.get("gold_ids") or []) & used),
            "thinking": thinking,
        }
    )


def _post_json(
    base_url: str, payload: dict[str, Any], timeout: float
) -> tuple[int, dict[str, Any], float]:
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            body = json.loads(reply.read().decode("utf-8") or "{}")
            return int(reply.status), body, round(time.perf_counter() - started, 3)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw or "{}")
        except json.JSONDecodeError:
            body = {"raw": raw}
        return int(exc.code), body, round(time.perf_counter() - started, 3)


class StubModel:
    """A scripted answerer that exercises the real tools on CPU.

    It knows the gold id from the harness, not from a model. The packed arm
    only answers when the gold id is in the packed block; the tool arm calls
    search_memory, then read_record, then cites the read id. This proves the
    recorder, the loop and the citation gate; it is not a model result.
    """

    def __init__(self, questions: list[dict[str, Any]]) -> None:
        self.by_question = {str(item["question"]).strip(): item for item in questions}
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"stub_{self._counter}"

    @staticmethod
    def _estimate(messages: list[dict[str, Any]], extra: str = "") -> int:
        text = " ".join(str(message.get("content") or "") for message in messages)
        return max(1, len(text + extra) // 4)

    def _reply(
        self,
        messages: list[dict[str, Any]],
        *,
        content: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        finish: str = "stop",
    ) -> dict[str, Any]:
        prompt = self._estimate(messages)
        completion = max(1, len(content or json.dumps(tool_calls or [])) // 4)
        return {
            "id": f"chatcmpl-{self._next_id()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "stub",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": tool_calls or None,
                    },
                    "finish_reason": finish,
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
            "timings": {
                "prompt_n": prompt,
                "predicted_n": completion,
                "prompt_per_second": 1000.0,
                "predicted_per_second": 100.0,
            },
        }

    def _call(
        self,
        messages: list[dict[str, Any]],
        name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        return self._reply(
            messages,
            tool_calls=[
                {
                    "id": self._next_id(),
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments),
                    },
                }
            ],
            finish="tool_calls",
        )

    def respond(self, payload: dict[str, Any]) -> dict[str, Any]:
        messages = list(payload.get("messages") or [])
        question = ""
        for message in messages:
            if message.get("role") == "user":
                question = str(message.get("content") or "")
                break
        item = self.by_question.get(question.strip())
        if item is None:
            return self._reply(messages, content="I do not know.")
        tools = payload.get("tools") or []
        tool_messages = [m for m in messages if m.get("role") == "tool"]
        if tools and not tool_messages:
            return self._call(
                messages, "search_memory", {"query": question, "limit": 5}
            )
        if tools and len(tool_messages) == 1:
            search_output = str(tool_messages[0].get("content") or "")
            found = next(
                (rid for rid in item["gold_ids"] if rid in cited_ids(search_output)),
                "",
            )
            record_id = found or item["gold_ids"][0]
            return self._call(messages, "read_record", {"record_id": record_id})
        if tools:
            read_output = "\n".join(
                str(message.get("content") or "") for message in tool_messages
            )
            found = next(
                (rid for rid in item["gold_ids"] if rid in cited_ids(read_output)),
                item["gold_ids"][0],
            )
            return self._reply(
                messages,
                content=f"{item['answer_hint']} Record: {found}.",
            )
        system = "\n".join(
            str(message.get("content") or "")
            for message in messages
            if message.get("role") == "system"
        )
        found = next(
            (rid for rid in item["gold_ids"] if rid in cited_ids(system)), ""
        )
        if not found:
            return self._reply(messages, content="I do not know.")
        return self._reply(
            messages,
            content=f"{item['answer_hint']} Record: {found}.",
        )


def start_stub(model: StubModel) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            body = json.dumps(model.respond(payload)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


def stop_stub(server: ThreadingHTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _gpu_mb() -> int | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError):
        return None


class CardSampler:
    """Poll the card so every answer gets a peak figure, not one end figure."""

    def __init__(self, interval: float = 0.25) -> None:
        self.interval = float(interval)
        self.samples: list[tuple[float, int | None]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                self.samples.append((time.perf_counter(), _gpu_mb()))
            self._stop.wait(self.interval)

    def mark(self) -> int:
        with self._lock:
            return len(self.samples)

    def peak_since(self, mark: int) -> int | None:
        with self._lock:
            values = [
                value
                for _, value in self.samples[mark:]
                if value is not None
            ]
        return max(values) if values else None

    def total_peak(self) -> int | None:
        with self._lock:
            values = [value for _, value in self.samples if value is not None]
        return max(values) if values else None

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def _health_number(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2.0) as reply:
            return int(reply.status), "answered"
    except urllib.error.HTTPError as exc:
        return int(exc.code), "answered with an error"
    except (urllib.error.URLError, OSError) as exc:
        return 0, f"{type(exc).__name__}: {exc}"


def _release_proof(url: str, sampler: CardSampler | None) -> dict[str, Any]:
    health, health_note = _health_number(url)
    state = LlamaServer.current()
    busy, reason = card_busy()
    return {
        "health_after_http": health,
        "health_after_note": health_note,
        "gpu_after_mb": _gpu_mb() if sampler is not None else None,
        "llama_server_state": state,
        "llama_server_running": state is not None or "llama-server" in reason,
        "card_busy": bool(busy),
        "card_busy_reason": reason,
        "released": health == 0 and state is None and "llama-server" not in reason,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    peaks = [
        row["peak_gpu_mb"]
        for row in rows
        if isinstance(row.get("peak_gpu_mb"), int)
    ]
    walls = [float(row.get("wall_s") or 0.0) for row in rows]
    prompt = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    completion = sum(int(row.get("completion_tokens") or 0) for row in rows)
    calls = sum(len(row.get("tool_calls") or []) for row in rows)

    def dotted(key: str) -> int:
        return sum(1 for row in rows if row.get(key))

    return {
        "n": n,
        "correct": dotted("correct"),
        "accuracy": round(dotted("correct") / n, 4) if n else 0.0,
        "source_ok": dotted("source_ok"),
        "grounded": dotted("grounded"),
        "content_ok": dotted("content_ok"),
        "refusals": dotted("refusal"),
        "errors": sum(1 for row in rows if row.get("error")),
        "answers_with_tools": sum(
            1 for row in rows if row.get("tool_calls")
        ),
        "tool_calls": calls,
        "mean_tool_calls": round(calls / n, 3) if n else 0.0,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_mean": round(prompt / n, 1) if n else 0.0,
        "completion_tokens_mean": round(completion / n, 1) if n else 0.0,
        "wall_s_total": round(sum(walls), 3),
        "wall_s_mean": round(statistics.mean(walls), 3) if walls else 0.0,
        "wall_s_median": round(statistics.median(walls), 3) if walls else 0.0,
        "peak_gpu_mb": max(peaks) if peaks else None,
        "missing_token_counts": sum(
            1
            for row in rows
            if not row.get("prompt_tokens") or not row.get("completion_tokens")
        ),
        "answers_with_visible": sum(
            1 for row in rows if str(row.get("answer") or "").strip()
        ),
        "used_gold": sum(1 for row in rows if row.get("used_gold")),
        "caps_reached": sum(1 for row in rows if row.get("cap_reached")),
        "caps_before_tool": sum(1 for row in rows if row.get("cap_before_tool")),
    }


def _ratio(value: float | int | None, base: float | int | None) -> float | None:
    if base is None or float(base) == 0 or value is None:
        return None
    return round(float(value) / float(base), 3)


def _arm_use_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    n = int(summary.get("n") or 0)
    source = int(summary.get("source_ok") or 0)
    return {
        "n": n,
        "correct": int(summary.get("correct") or 0),
        "accuracy": float(summary.get("accuracy") or 0.0),
        "source_ok": source,
        "source_rate": round(source / n, 4) if n else 0.0,
        "mean_tool_calls": float(summary.get("mean_tool_calls") or 0.0),
        "wall_s_mean": float(summary.get("wall_s_mean") or 0.0),
    }


def tool_use_verdict(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Say which tool arm used the tools better, and on what basis.

    The order is the one the brief asks for: accuracy, then source rate, then
    fewer tool calls, then wall time. A tie is reported as a tie, not hidden.
    """

    names = ("tool_thinking_off", "tool_thinking_on")
    comparison = {
        name: _arm_use_metrics(summaries.get(name) or {}) for name in names
    }
    off = comparison[names[0]]
    on = comparison[names[1]]
    if not off["n"] or not on["n"]:
        return {
            "better": None,
            "basis": "no tool arm produced a full answer set",
            "note": "the tool-use verdict needs both tool arms to answer",
            "comparison": comparison,
        }
    checks = (
        ("accuracy", True, "accuracy"),
        ("source_rate", True, "source rate"),
        ("mean_tool_calls", False, "mean tool calls"),
        ("wall_s_mean", False, "wall time"),
    )
    better = "tie"
    basis = "all measured metrics equal"
    for key, higher_wins, label in checks:
        left, right = off[key], on[key]
        if left == right:
            continue
        on_wins = (right > left) if higher_wins else (right < left)
        better = names[1] if on_wins else names[0]
        basis = label
        break
    note = (
        "the two tool arms tied on accuracy, source rate, mean tool calls and wall time"
        if better == "tie"
        else (
            f"{better} used the tool better on this run: accuracy "
            f"{off['accuracy']:.3f} vs {on['accuracy']:.3f}, source "
            f"{off['source_ok']}/{off['n']} vs {on['source_ok']}/{on['n']}, "
            f"mean calls {off['mean_tool_calls']:.2f} vs "
            f"{on['mean_tool_calls']:.2f}, wall {off['wall_s_mean']:.3f} vs "
            f"{on['wall_s_mean']:.3f} s; decided by {basis}."
        )
    )
    return {
        "better": better,
        "basis": basis,
        "note": note,
        "comparison": comparison,
    }


def compare_arms(by_arm: dict[str, dict[str, Any]]) -> dict[str, Any]:
    summaries = {
        name: data.get("summary") or {} for name, data in by_arm.items()
    }
    control = summaries.get(CONTROL) or {}
    comparisons: dict[str, Any] = {}
    for name in ARMS:
        if name == CONTROL:
            continue
        summary = summaries.get(name) or {}
        wall_ratio = _ratio(summary.get("wall_s_mean"), control.get("wall_s_mean"))
        prompt_ratio = _ratio(
            summary.get("prompt_tokens"), control.get("prompt_tokens")
        )
        completion_ratio = _ratio(
            summary.get("completion_tokens"), control.get("completion_tokens")
        )
        accuracy_delta = round(
            float(summary.get("accuracy") or 0.0)
            - float(control.get("accuracy") or 0.0),
            4,
        )
        costlier_wall = bool(wall_ratio is not None and wall_ratio > 1.05)
        costlier_prompt = bool(prompt_ratio is not None and prompt_ratio > 1.05)
        note = (
            f"{name}: {wall_ratio if wall_ratio is not None else 'n/a'}x wall, "
            f"{prompt_ratio if prompt_ratio is not None else 'n/a'}x prompt tokens, "
            f"{completion_ratio if completion_ratio is not None else 'n/a'}x output tokens; "
            f"accuracy {summary.get('accuracy', 0.0):.3f} vs "
            f"{control.get('accuracy', 0.0):.3f}"
        )
        comparisons[name] = {
            "accuracy_delta": accuracy_delta,
            "wall_s_ratio": wall_ratio,
            "wall_s_delta": round(
                float(summary.get("wall_s_mean") or 0.0)
                - float(control.get("wall_s_mean") or 0.0),
                3,
            ),
            "prompt_tokens_ratio": prompt_ratio,
            "prompt_tokens_delta": int(summary.get("prompt_tokens") or 0)
            - int(control.get("prompt_tokens") or 0),
            "completion_tokens_ratio": completion_ratio,
            "completion_tokens_delta": int(summary.get("completion_tokens") or 0)
            - int(control.get("completion_tokens") or 0),
            "costlier_by_wall": costlier_wall,
            "costlier_by_prompt_tokens": costlier_prompt,
            "costlier_by_output_tokens": bool(
                completion_ratio is not None and completion_ratio > 1.05
            ),
            "note": note,
        }
    costlier = [
        item["note"]
        for item in comparisons.values()
        if item["costlier_by_wall"] or item["costlier_by_prompt_tokens"]
    ]
    ranking = sorted(
        (
            {
                "arm": name,
                "wall_s_mean": summary.get("wall_s_mean", 0.0),
                "prompt_tokens": summary.get("prompt_tokens", 0),
                "accuracy": summary.get("accuracy", 0.0),
            }
            for name, summary in summaries.items()
        ),
        key=lambda item: float(item["wall_s_mean"] or 0.0),
        reverse=True,
    )
    return {
        "by_arm": summaries,
        "vs_control": comparisons,
        "cost_ranking": ranking,
        "more_expensive": "; ".join(costlier)
        if costlier
        else "no tool arm costs more than the control by wall time or prompt tokens (within 5%)",
        "tool_use": tool_use_verdict(summaries),
    }


def _git(*arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=PROJECT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return result.stdout.strip()
    except OSError:
        return ""


def _code_block() -> dict[str, Any]:
    """The exact worktree the run used; the serving files can be dirty."""

    files = (
        "bubba/serving/memory.py",
        "bubba/serving/llamacpp.py",
        "bubba/serving/tool_loop.py",
        "scripts/measure_reasoning_memory.py",
        "tests/test_reasoning_memory_harness.py",
    )
    return {
        "git_head": _git("rev-parse", "HEAD"),
        "dirty": [
            line for line in _git("status", "--porcelain").splitlines() if line.strip()
        ],
        "sha256": {
            name: (
                sha256_file(PROJECT / name)
                if (PROJECT / name).is_file()
                else None
            )
            for name in files
        },
        "note": (
            "the worktree, not only HEAD; the dirty list shows other owners' "
            "uncommitted files and is not changed by this harness"
        ),
    }


def report_shape() -> dict[str, Any]:
    """The template the run fills; every number is named with its unit."""

    arms = {
        arm: {
            "status": "pending",
            "thinking": arm == "tool_thinking_on",
            "config": {},
            "answers": [],
            "summary": None,
            "card": None,
        }
        for arm in ARMS
    }
    return {
        "schema": SCHEMA,
        "status": "shape",
        "generated_at": None,
        "stub": False,
        "units": {
            "wall_s": "seconds per answer",
            "prompt_tokens": "tokens sent to the model, summed over every tool round",
            "completion_tokens": "tokens generated, summed over every tool round",
            "peak_gpu_mb": "MiB used on the card, polled with nvidia-smi every 0.25 s",
            "hint_overlap": "fraction of answer-hint content words present in the answer",
            "tool_calls": "count of model tool calls, per answer and per arm",
            "accuracy": "correct / n",
            "source_rate": "source_ok / n",
        },
        "frozen": {
            "file": None,
            "sha256": None,
            "frozen_on": None,
            "source": None,
            "source_sha256": None,
            "store": None,
            "store_sha256": None,
            "counts": {},
        },
        "store": {
            "source_root": None,
            "db": None,
            "sha256": None,
            "records": None,
            "active": None,
            "schema_version": None,
            "wal_bytes": None,
            "embedder": None,
            "fusion": None,
            "working_copy": None,
            "working_sha256_before": None,
            "working_sha256_after": None,
            "source_sha256_after": None,
            "source_unchanged": None,
            "working_removed": None,
        },
        "selection": {
            "rule": (
                "first 10 same_words and first 10 different_words in frozen file "
                "order whose gold id is in the top 20 of the frozen store at "
                "selection time (live_check=False)"
            ),
            "frozen_questions": None,
            "candidates": None,
            "selected": None,
            "same_words": None,
            "different_words": None,
            "shortfall": None,
            "questions": [],
        },
        "model": {
            "used": False,
            "gguf": None,
            "exe": None,
            "context": None,
            "interpreter": None,
            "config": None,
        },
        "code": {
            "git_head": None,
            "dirty": [],
            "sha256": {},
            "note": None,
        },
        "scoring": {
            "correct": "source_ok AND content_ok AND NOT refusal",
            "source_gate": (
                "the answer must name a gold record id that was present in the "
                "packed block or a tool result (grounded); a hint with no source "
                "fails whatever its content score"
            ),
            "content_gate": (
                "at least 0.5 of the answer-hint content words must appear in the "
                "answer; the raw answer is kept for audit"
            ),
            "hint_overlap_threshold": 0.5,
            "id_pattern": ID_PATTERN.pattern,
        },
        "row_shape": {
            "question_id": None,
            "split": None,
            "question": None,
            "gold_ids": [],
            "gold_rank": None,
            "answer_hint": None,
            "answer": None,
            "correct": None,
            "source_ok": None,
            "grounded": None,
            "gold_cited": None,
            "content_ok": None,
            "hint_overlap": None,
            "refusal": None,
            "cited_ids": [],
            "ungrounded_ids": [],
            "invented_ids": [],
            "tool_calls": [],
            "tool_output_ids": [],
            "tool_outputs": [],
            "prompt_tokens": None,
            "completion_tokens": None,
            "prompt_tokens_by_round": [],
            "completion_tokens_by_round": [],
            "wall_s": None,
            "peak_gpu_mb": None,
            "finish_reasons": [],
            "memory": None,
            "error": None,
            "thinking": None,
            "rounds": None,
            "cap_reached": None,
            "cap_before_tool": None,
            "used_gold": None,
        },
        "arms": arms,
        "summary": {
            "by_arm": {},
            "vs_control": {},
            "cost_ranking": [],
            "more_expensive": None,
            "tool_use": None,
        },
        "summary_shape": {
            "n": None,
            "correct": None,
            "accuracy": None,
            "source_ok": None,
            "grounded": None,
            "content_ok": None,
            "refusals": None,
            "errors": None,
            "answers_with_tools": None,
            "tool_calls": None,
            "mean_tool_calls": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "prompt_tokens_mean": None,
            "completion_tokens_mean": None,
            "wall_s_total": None,
            "wall_s_mean": None,
            "wall_s_median": None,
            "peak_gpu_mb": None,
            "missing_token_counts": None,
            "answers_with_visible": None,
            "used_gold": None,
            "caps_reached": None,
            "caps_before_tool": None,
            "tool_use": None,
        },
        "card": {
            "used": False,
            "peak_gpu_mb": None,
            "released": None,
            "health_after_http": None,
            "gpu_after_mb": None,
            "llama_server_running": None,
            "note": "no model and no card in the shape",
        },
        "notes": [],
    }


def _arm_config(
    *,
    memory_root: str | None,
    thinking: bool,
    max_tokens: int,
    max_rounds: int,
    context: int,
) -> dict[str, Any]:
    return {
        "memory_root": memory_root,
        "memory_limit": 5,
        "memory_chars": 3000,
        "tools": memory_root is None,
        "thinking": thinking,
        "max_tokens": max_tokens,
        "max_rounds": max_rounds,
        "temperature": 0,
        "context": context,
    }


def _frozen_block(
    frozen_path: Path, frozen: dict[str, Any], source_path: Path
) -> dict[str, Any]:
    return {
        "file": str(frozen_path),
        "sha256": sha256_file(frozen_path),
        "frozen_on": frozen.get("frozen_on"),
        "source": str(source_path),
        "source_sha256": sha256_file(source_path),
        "store": frozen.get("store"),
        "store_sha256": frozen.get("store_sha256"),
        "counts": frozen.get("counts") or {},
    }


def _store_block(
    source: dict[str, Any],
    working: Path,
    *,
    working_before: str,
    working_after: str | None,
    source_after: str | None,
    removed: bool,
    embedder: str,
    fusion: str,
) -> dict[str, Any]:
    return {
        "source_root": source["root"],
        "db": source["db"],
        "sha256": source["sha256"],
        "records": source["records"],
        "active": source["active"],
        "schema_version": source["schema_version"],
        "wal_bytes": source["wal_bytes"],
        "embedder": embedder,
        "fusion": fusion,
        "working_copy": str(working),
        "working_sha256_before": working_before,
        "working_sha256_after": working_after,
        "source_sha256_after": source_after,
        "source_unchanged": source_after == source["sha256"],
        "working_removed": removed,
    }


def run_packed_stub(
    reader: MemoryReader,
    questions: list[dict[str, Any]],
    stub_url: str,
    *,
    max_tokens: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for question in questions:
        prepared = prepare_chat(
            reader, {"messages": [{"role": "user", "content": question["question"]}]}
        )
        if prepared is None:
            raise RuntimeError("the packed control could not prepare a chat")
        used = {record.id for record in prepared.block.records}
        status, body, wall = _post_json(
            stub_url,
            {
                "messages": prepared.messages,
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": False,
            },
            timeout=300,
        )
        row = _base_row(question)
        row["wall_s"] = wall
        row["memory"] = prepared.meta(
            str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        )
        if status != 200:
            row["error"] = f"HTTP {status}: {body}"
            row.update(score_question(question, "", used))
            rows.append(row)
            continue
        choice = (body.get("choices") or [{}])[0]
        answer = str((choice.get("message") or {}).get("content") or "")
        usage = dict(body.get("usage") or {})
        timings = dict(body.get("timings") or {})
        prompt, completion = _usage_tokens(usage, timings)
        row.update(score_question(question, answer, used))
        row.update(
            {
                "answer": answer,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "prompt_tokens_by_round": [prompt],
                "completion_tokens_by_round": [completion],
                "finish_reasons": [str(choice.get("finish_reason") or "")],
                "memory": prepared.meta(answer),
            }
        )
        rows.append(row)
    return rows


def run_tool_stub(
    reader: MemoryReader,
    questions: list[dict[str, Any]],
    stub_url: str,
    *,
    thinking: bool,
    max_tokens: int,
    max_rounds: int,
) -> list[dict[str, Any]]:
    tool_root = Path(
        tempfile.mkdtemp(prefix="reasoning_memory_tools_", dir=str(TEMP_ROOT))
    )
    toolbox = MemoryToolBox(
        tool_root,
        memory=reader,
        extra={
            "read_record": (
                READ_RECORD_SPEC,
                ReadOneRecord(reader.db_path),
            )
        },
    )
    loop = ToolLoop(
        stub_url,
        toolbox,
        max_rounds=max_rounds,
        max_tokens=max_tokens,
        temperature=0,
        timeout=300,
    )
    rows: list[dict[str, Any]] = []
    try:
        for question in questions:
            row = _base_row(question)
            started = time.perf_counter()
            try:
                run = loop.run(question["question"], system=TOOL_SYSTEM)
            except Exception as exc:  # noqa: BLE001 - one bad answer is a row, not a run stop
                row["wall_s"] = round(time.perf_counter() - started, 3)
                row["error"] = f"{type(exc).__name__}: {exc}"
                _apply_tool_partial(row, question, exc, thinking=thinking)
                rows.append(row)
                continue
            row["wall_s"] = round(time.perf_counter() - started, 3)
            calls, outputs, used = _tool_call_records(list(run.steps))
            prompt_by_round, completion_by_round = _usage_rounds(
                list(run.usage), list(run.timings)
            )
            row.update(score_question(question, run.answer, used))
            row.update(
                {
                    "answer": run.answer,
                    "tool_calls": calls,
                    "tool_outputs": outputs,
                    "tool_output_ids": sorted(used),
                    "prompt_tokens": sum(prompt_by_round),
                    "completion_tokens": sum(completion_by_round),
                    "prompt_tokens_by_round": prompt_by_round,
                    "completion_tokens_by_round": completion_by_round,
                    "finish_reasons": list(run.finish_reasons),
                    "memory": run.memory or None,
                    "thinking": thinking,
                    "rounds": len(run.finish_reasons),
                    "cap_reached": "length" in run.finish_reasons,
                    "cap_before_tool": bool(
                        run.finish_reasons
                        and run.finish_reasons[0] == "length"
                        and not run.steps
                    ),
                    "used_gold": bool(set(question.get("gold_ids") or []) & used),
                }
            )
            rows.append(row)
    finally:
        shutil.rmtree(tool_root, ignore_errors=True)
    return rows


def _model_block(
    config: LlamaCppConfig, context: int, *, used: bool
) -> dict[str, Any]:
    return {
        "used": used,
        "gguf": str(config.gguf),
        "exe": str(config.exe),
        "context": context,
        "interpreter": sys.executable,
        "config": str(DEFAULT_CONFIG),
    }


def _finalize(
    report: dict[str, Any],
    *,
    status: str,
    stub: bool,
    frozen_block: dict[str, Any],
    store_block: dict[str, Any],
    selection: dict[str, Any],
    model: dict[str, Any],
    notes: list[str],
    card: dict[str, Any],
) -> dict[str, Any]:
    report["status"] = status
    report["stub"] = stub
    report["generated_at"] = _now()
    report["frozen"] = frozen_block
    report["store"] = store_block
    report["selection"] = selection
    report["model"] = model
    report["code"] = _code_block()
    report["card"] = card
    report["notes"] = notes
    for data in report["arms"].values():
        if data.get("answers") is not None:
            data["summary"] = summarize(data.get("answers") or [])
    report["summary"] = compare_arms(report["arms"])
    return report


def run_stub(
    *,
    frozen_path: Path,
    source_path: Path,
    store_root: Path,
    out_path: Path,
    limit: int,
    per_split: int,
    max_tokens: int,
    max_rounds: int,
) -> dict[str, Any]:
    frozen, hints = load_frozen(frozen_path, source_path)
    source_before = check_store(store_root, frozen)
    settings = memory_settings()
    working, temp = copy_store(store_root, settings)
    reader: MemoryReader | None = None
    server: ThreadingHTTPServer | None = None
    thread: threading.Thread | None = None
    try:
        working_before = sha256_file(working / "store" / "memory.sqlite3")
        selection_reader = MemoryReader(working, limit=20, max_chars=3000)
        try:
            selected, selection = select_questions(
                frozen, hints, selection_reader, limit=limit, per_split=per_split
            )
            if len(selected) < limit:
                raise RuntimeError(
                    f"the frozen store answers only {len(selected)} of the "
                    f"{limit} requested questions"
                )
        finally:
            selection_reader.close()
        reader = MemoryReader(working, limit=5, max_chars=3000)
        stub = StubModel(selected)
        server, thread, stub_url = start_stub(stub)
        arms: dict[str, dict[str, Any]] = {}
        arms["packed"] = {
            "status": "stub",
            "thinking": False,
            "config": _arm_config(
                memory_root=str(working),
                thinking=False,
                max_tokens=max_tokens,
                max_rounds=max_rounds,
                context=8192,
            ),
            "answers": run_packed_stub(
                reader, selected, stub_url, max_tokens=max_tokens
            ),
            "summary": None,
            "card": None,
        }
        for arm, thinking in (
            ("tool_thinking_off", False),
            ("tool_thinking_on", True),
        ):
            arms[arm] = {
                "status": "stub",
                "thinking": thinking,
                "config": _arm_config(
                    memory_root=None,
                    thinking=thinking,
                    max_tokens=max_tokens,
                    max_rounds=max_rounds,
                    context=8192,
                ),
                "answers": run_tool_stub(
                    reader,
                    selected,
                    stub_url,
                    thinking=thinking,
                    max_tokens=max_tokens,
                    max_rounds=max_rounds,
                ),
                "summary": None,
                "card": None,
            }
        working_after = sha256_file(working / "store" / "memory.sqlite3")
        source_after = sha256_file(store_root / "store" / "memory.sqlite3")
        report = report_shape()
        report["arms"] = arms
        notes = [
            "CPU stub only: no model and no card. The stub knows each question's "
            "gold id to exercise the packed gate and the two tools; its answers "
            "are not a model result.",
            "The packed control uses the shipped memory limit (5 records, 3,000 "
            "characters); the subset was selected at top 20, so the control may "
            "not receive every gold record.",
            "The stub's token counts are estimates from its text; wall time and "
            "the citation gate are real. The real run fills model token counts.",
            "The working copy may be stamped by the live check; the source store "
            "hash is checked before and after and is not written.",
            "Arm C (the short retrieval trace) is optional and is not run.",
        ]
        report = _finalize(
            report,
            status="stub",
            stub=True,
            frozen_block=_frozen_block(frozen_path, frozen, source_path),
            store_block=_store_block(
                source_before,
                working,
                working_before=working_before,
                working_after=working_after,
                source_after=source_after,
                removed=True,
                embedder=settings["embedder"],
                fusion=settings["fusion"],
            ),
            selection=selection,
            model=_model_block(
                LlamaCppConfig.load(DEFAULT_CONFIG), 8192, used=False
            ),
            notes=notes,
            card={
                "used": False,
                "peak_gpu_mb": None,
                "released": None,
                "health_after_http": None,
                "gpu_after_mb": None,
                "llama_server_running": None,
                "note": "CPU stub; no model and no card",
            },
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return report
    finally:
        if reader is not None:
            reader.close()
        if server is not None and thread is not None:
            stop_stub(server, thread)
        shutil.rmtree(temp, ignore_errors=True)


def _packed_answers_real(
    app: LlamaCppApp,
    questions: list[dict[str, Any]],
    *,
    max_tokens: int,
    timeout: float,
    sampler: CardSampler,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for question in questions:
        mark = sampler.mark()
        status, body, wall = _post_json(
            app.base_url,
            {
                "messages": [{"role": "user", "content": question["question"]}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": False,
            },
            timeout=timeout,
        )
        row = _base_row(question)
        row["wall_s"] = wall
        row["peak_gpu_mb"] = sampler.peak_since(mark)
        choice = (body.get("choices") or [{}])[0]
        answer = str((choice.get("message") or {}).get("content") or "")
        memory = dict(body.get("bubba_memory") or {})
        used = {
            str(item.get("id"))
            for item in memory.get("used") or []
            if isinstance(item, dict) and item.get("id")
        }
        row["memory"] = memory or None
        if status != 200:
            row["error"] = f"HTTP {status}: {body}"
            row.update(score_question(question, answer, used))
            rows.append(row)
            continue
        if not memory:
            row["error"] = (
                "the packed proxy returned no bubba_memory; the used record "
                "cannot be checked"
            )
        usage = dict(body.get("usage") or {})
        timings = dict(body.get("timings") or {})
        prompt, completion = _usage_tokens(usage, timings)
        row.update(score_question(question, answer, used))
        row.update(
            {
                "answer": answer,
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "prompt_tokens_by_round": [prompt],
                "completion_tokens_by_round": [completion],
                "finish_reasons": [str(choice.get("finish_reason") or "")],
            }
        )
        rows.append(row)
    return rows


def _tool_answers_real(
    app: LlamaCppApp,
    questions: list[dict[str, Any]],
    reader: MemoryReader,
    *,
    thinking: bool,
    max_tokens: int,
    max_rounds: int,
    timeout: float,
    sampler: CardSampler,
) -> list[dict[str, Any]]:
    tool_root = Path(
        tempfile.mkdtemp(prefix="reasoning_memory_tools_", dir=str(TEMP_ROOT))
    )
    toolbox = MemoryToolBox(
        tool_root,
        memory=reader,
        extra={
            "read_record": (
                READ_RECORD_SPEC,
                ReadOneRecord(reader.db_path),
            )
        },
    )
    loop = ToolLoop(
        app.base_url,
        toolbox,
        max_rounds=max_rounds,
        max_tokens=max_tokens,
        temperature=0,
        timeout=timeout,
    )
    rows: list[dict[str, Any]] = []
    try:
        for question in questions:
            row = _base_row(question)
            mark = sampler.mark()
            started = time.perf_counter()
            try:
                run = loop.run(question["question"], system=TOOL_SYSTEM)
            except Exception as exc:  # noqa: BLE001 - one bad answer is a row
                row["wall_s"] = round(time.perf_counter() - started, 3)
                row["peak_gpu_mb"] = sampler.peak_since(mark)
                row["error"] = f"{type(exc).__name__}: {exc}"
                _apply_tool_partial(row, question, exc, thinking=thinking)
                rows.append(row)
                continue
            row["wall_s"] = round(time.perf_counter() - started, 3)
            row["peak_gpu_mb"] = sampler.peak_since(mark)
            calls, outputs, used = _tool_call_records(list(run.steps))
            prompt_by_round, completion_by_round = _usage_rounds(
                list(run.usage), list(run.timings)
            )
            row.update(score_question(question, run.answer, used))
            row.update(
                {
                    "answer": run.answer,
                    "tool_calls": calls,
                    "tool_outputs": outputs,
                    "tool_output_ids": sorted(used),
                    "prompt_tokens": sum(prompt_by_round),
                    "completion_tokens": sum(completion_by_round),
                    "prompt_tokens_by_round": prompt_by_round,
                    "completion_tokens_by_round": completion_by_round,
                    "finish_reasons": list(run.finish_reasons),
                    "memory": run.memory or None,
                    "thinking": thinking,
                    "rounds": len(run.finish_reasons),
                    "cap_reached": "length" in run.finish_reasons,
                    "cap_before_tool": bool(
                        run.finish_reasons
                        and run.finish_reasons[0] == "length"
                        and not run.steps
                    ),
                    "used_gold": bool(set(question.get("gold_ids") or []) & used),
                }
            )
            rows.append(row)
    finally:
        shutil.rmtree(tool_root, ignore_errors=True)
    return rows


def run_real(
    *,
    frozen_path: Path,
    source_path: Path,
    store_root: Path,
    out_path: Path,
    limit: int,
    per_split: int,
    max_tokens: int,
    max_rounds: int,
    context: int,
    timeout: float,
    gguf: Path | None,
) -> dict[str, Any]:
    busy, reason = card_busy()
    if busy:
        raise RuntimeError(f"the card is busy; no model started: {reason}")
    frozen, hints = load_frozen(frozen_path, source_path)
    source_before = check_store(store_root, frozen)
    settings = memory_settings()
    working, temp = copy_store(store_root, settings)
    reader: MemoryReader | None = None
    report = report_shape()
    sampler = CardSampler()
    try:
        working_before = sha256_file(working / "store" / "memory.sqlite3")
        selection_reader = MemoryReader(working, limit=20, max_chars=3000)
        try:
            selected, selection = select_questions(
                frozen, hints, selection_reader, limit=limit, per_split=per_split
            )
            if len(selected) < limit:
                raise RuntimeError(
                    f"the frozen store answers only {len(selected)} of the "
                    f"{limit} requested questions"
                )
        finally:
            selection_reader.close()
        reader = MemoryReader(working, limit=5, max_chars=3000)
        base = LlamaCppConfig.load(DEFAULT_CONFIG, gguf=gguf)
        sampler.start()
        for arm in ARMS:
            thinking = arm == "tool_thinking_on"
            arm_config = replace(
                base,
                memory_root=working if arm == "packed" else None,
                chat_template_kwargs={
                    **dict(base.chat_template_kwargs or {}),
                    "enable_thinking": thinking,
                },
            )
            app = LlamaCppApp(arm_config, context, port=0)
            thread: threading.Thread | None = None
            mark = sampler.mark()
            try:
                busy_again, busy_again_reason = card_busy()
                if busy_again:
                    raise AlreadyRunning(
                        f"the card became busy before the {arm} arm: "
                        f"{busy_again_reason}"
                    )
                app.start()
                thread = threading.Thread(target=app.serve_forever, daemon=True)
                thread.start()
                wait_for_proxy(app.base_url, timeout=120)
                if arm == "packed":
                    answers = _packed_answers_real(
                        app,
                        selected,
                        max_tokens=max_tokens,
                        timeout=timeout,
                        sampler=sampler,
                    )
                else:
                    answers = _tool_answers_real(
                        app,
                        selected,
                        reader,
                        thinking=thinking,
                        max_tokens=max_tokens,
                        max_rounds=max_rounds,
                        timeout=timeout,
                        sampler=sampler,
                    )
                arm_peak = sampler.peak_since(mark)
                arm_status = "measured"
                command = " ".join(app.manager.command)
            except AlreadyRunning as exc:
                answers = []
                arm_peak = sampler.peak_since(mark)
                arm_status = f"refused: {exc}"
                command = " ".join(app.manager.command)
            finally:
                app.stop()
                if thread is not None:
                    thread.join(timeout=30)
                card_after = _release_proof(app.base_url, sampler)
            report["arms"][arm] = {
                "status": arm_status,
                "thinking": thinking,
                "config": _arm_config(
                    memory_root=str(working) if arm == "packed" else None,
                    thinking=thinking,
                    max_tokens=max_tokens,
                    max_rounds=max_rounds,
                    context=context,
                ),
                "command": command,
                "answers": answers,
                "summary": summarize(answers),
                "card": {**card_after, "peak_gpu_mb": arm_peak},
            }
            report["status"] = "partial"
            report["generated_at"] = _now()
            report["frozen"] = _frozen_block(frozen_path, frozen, source_path)
            report["store"] = _store_block(
                source_before,
                working,
                working_before=working_before,
                working_after=None,
                source_after=None,
                removed=False,
                embedder=settings["embedder"],
                fusion=settings["fusion"],
            )
            report["selection"] = selection
            report["model"] = _model_block(base, context, used=True)
            report["notes"] = ["run in progress"]
            report["card"] = {
                "used": True,
                "peak_gpu_mb": sampler.total_peak(),
                "released": card_after.get("released"),
                "health_after_http": card_after.get("health_after_http"),
                "gpu_after_mb": card_after.get("gpu_after_mb"),
                "llama_server_running": card_after.get("llama_server_running"),
                "note": "run in progress; this is the latest arm's release check",
            }
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            if arm_status != "measured":
                report["status"] = "failed"
                report["notes"] = [
                    f"the {arm} arm did not run: {arm_status}",
                    "the model was stopped; no later arm was started",
                ]
                out_path.write_text(
                    json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                return report
        working_after = sha256_file(working / "store" / "memory.sqlite3")
        source_after = sha256_file(store_root / "store" / "memory.sqlite3")
        last_card = report["arms"][ARMS[-1]].get("card") or {}
        card = {
            "used": True,
            "peak_gpu_mb": sampler.total_peak(),
            "released": last_card.get("released"),
            "health_after_http": last_card.get("health_after_http"),
            "gpu_after_mb": last_card.get("gpu_after_mb"),
            "llama_server_running": last_card.get("llama_server_running"),
            "note": (
                "one model at a time; the last arm was stopped before this proof. "
                "health 0 means the proxy did not answer after the stop."
            ),
        }
        report = _finalize(
            report,
            status="measured",
            stub=False,
            frozen_block=_frozen_block(frozen_path, frozen, source_path),
            store_block=_store_block(
                source_before,
                working,
                working_before=working_before,
                working_after=working_after,
                source_after=source_after,
                removed=True,
                embedder=settings["embedder"],
                fusion=settings["fusion"],
            ),
            selection=selection,
            model=_model_block(base, context, used=True),
            notes=[
                "One arm at a time on the shipped Q4_K_M file and the shipped "
                "serve command; only memory_root and enable_thinking differ.",
                "The packed arm uses the proxy's relevance gate at limit 5 and "
                "3,000 characters; the subset was selected at top 20.",
                "The tool arms use only search_memory and read_record; the file "
                "tools are not offered.",
                "Correct requires a used gold record id, the 0.5 hint-content "
                "gate and no refusal. The raw answer is kept.",
                "Arm C (the retrieval trace) is optional and is not run.",
            ],
            card=card,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return report
    finally:
        sampler.stop()
        if reader is not None:
            reader.close()
        shutil.rmtree(temp, ignore_errors=True)


def shape_mode(
    *,
    frozen_path: Path,
    source_path: Path,
    store_root: Path,
    out_path: Path,
    context: int,
    gguf: Path | None,
) -> dict[str, Any]:
    frozen, _ = load_frozen(frozen_path, source_path)
    source = check_store(store_root, frozen)
    settings = memory_settings()
    config = LlamaCppConfig.load(DEFAULT_CONFIG, gguf=gguf)
    shape = report_shape()
    shape["generated_at"] = _now()
    shape["code"] = _code_block()
    shape["frozen"] = _frozen_block(frozen_path, frozen, source_path)
    shape["store"] = {
        **_store_block(
            source,
            Path("<working copy>"),
            working_before="<sha256 of the copy>",
            working_after=None,
            source_after=None,
            removed=False,
            embedder=settings["embedder"],
            fusion=settings["fusion"],
        ),
        "working_copy": "<temporary copy; removed after the run>",
        "working_sha256_before": None,
        "source_sha256_after": None,
        "source_unchanged": None,
        "working_removed": None,
    }
    shape["selection"]["questions"] = []
    shape["selection"]["frozen_questions"] = len(frozen.get("questions") or [])
    shape["model"] = _model_block(config, context, used=False)
    shape["arms"] = {
        arm: {
            "status": "pending",
            "thinking": arm == "tool_thinking_on",
            "config": _arm_config(
                memory_root="<working copy>" if arm == "packed" else None,
                thinking=arm == "tool_thinking_on",
                max_tokens=256,
                max_rounds=4,
                context=context,
            ),
            "answers": [],
            "summary": None,
            "card": None,
        }
        for arm in ARMS
    }
    shape["notes"] = [
        "This is the report shape, not a result. The run fills the selection, "
        "answers, summaries and card numbers.",
        "No model and no card were used to write it.",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(shape, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return shape


def select_mode(
    *,
    frozen_path: Path,
    source_path: Path,
    store_root: Path,
    limit: int,
    per_split: int,
) -> dict[str, Any]:
    frozen, hints = load_frozen(frozen_path, source_path)
    source_before = check_store(store_root, frozen)
    settings = memory_settings()
    working, temp = copy_store(store_root, settings)
    reader = MemoryReader(working, limit=20, max_chars=3000)
    try:
        working_before = sha256_file(working / "store" / "memory.sqlite3")
        selected, selection = select_questions(
            frozen, hints, reader, limit=limit, per_split=per_split
        )
        working_after = sha256_file(working / "store" / "memory.sqlite3")
        source_after = sha256_file(store_root / "store" / "memory.sqlite3")
    finally:
        reader.close()
        shutil.rmtree(temp, ignore_errors=True)
    return {
        "store": {
            "source": source_before,
            "working_sha256_before": working_before,
            "working_sha256_after": working_after,
            "source_sha256_after": source_after,
            "source_unchanged": source_after == source_before["sha256"],
            "embedder": settings["embedder"],
            "fusion": settings["fusion"],
        },
        "selection": selection,
        "questions": [
            {
                "id": item["id"],
                "split": item["split"],
                "question": item["question"],
                "gold_rank": item["gold_rank"],
                "gold_ids": item["gold_ids"],
            }
            for item in selected
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shape", action="store_true", help="write the report shape only")
    mode.add_argument("--select", action="store_true", help="print the 20-question subset")
    mode.add_argument("--stub", action="store_true", help="run the CPU stub proof")
    mode.add_argument("--run", action="store_true", help="run the real model and card")
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--per-split", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--gguf", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.limit < 1 or args.per_split < 1:
        parser.error("--limit and --per-split must be at least 1")
    if args.limit > len(json.loads(args.frozen.read_text(encoding="utf-8")).get("questions") or []):
        parser.error("--limit is larger than the frozen question set")
    try:
        if args.shape:
            out = args.out or DEFAULT_SHAPE
            shape_mode(
                frozen_path=args.frozen,
                source_path=args.source,
                store_root=args.store,
                out_path=out,
                context=args.context,
                gguf=args.gguf,
            )
            print(json.dumps({"shape": str(out)}, indent=2))
            return 0
        if args.select:
            payload = select_mode(
                frozen_path=args.frozen,
                source_path=args.source,
                store_root=args.store,
                limit=args.limit,
                per_split=args.per_split,
            )
            print(json.dumps(payload, indent=2, ensure_ascii=False))
            return 0
        if args.stub:
            out = args.out or DEFAULT_STUB_REPORT
            report = run_stub(
                frozen_path=args.frozen,
                source_path=args.source,
                store_root=args.store,
                out_path=out,
                limit=args.limit,
                per_split=args.per_split,
                max_tokens=args.max_tokens,
                max_rounds=args.max_rounds,
            )
            print(
                json.dumps(
                    {
                        "report": str(out),
                        "status": report["status"],
                        "stub": report["stub"],
                        "selection": {
                            "selected": report["selection"]["selected"],
                            "same_words": report["selection"]["same_words"],
                            "different_words": report["selection"]["different_words"],
                        },
                        "summary": report["summary"]["by_arm"],
                        "more_expensive": report["summary"]["more_expensive"],
                    },
                    indent=2,
                )
            )
            return 0
        out = args.out or DEFAULT_RUN_REPORT
        report = run_real(
            frozen_path=args.frozen,
            source_path=args.source,
            store_root=args.store,
            out_path=out,
            limit=args.limit,
            per_split=args.per_split,
            max_tokens=args.max_tokens,
            max_rounds=args.max_rounds,
            context=args.context,
            timeout=args.timeout,
            gguf=args.gguf,
        )
        print(
            json.dumps(
                {
                    "report": str(out),
                    "status": report["status"],
                    "summary": report["summary"],
                    "card": report["card"],
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - a failed design check is one JSON line
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
