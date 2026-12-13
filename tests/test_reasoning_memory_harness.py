"""The reasoning-loop memory harness on CPU, without a model or a card.

The real 6,103-record store is pinned by the frozen file; the tool test uses a
tiny hash store so it runs with the default interpreter. The stub answerer is
scripted from the gold ids on purpose: it proves the packed gate, the two tool
calls, the recorder and the citation gate, not model quality.
"""

from __future__ import annotations

import http.server
import json
import shutil
import sys
import threading
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT / "scripts"))

import measure_reasoning_memory as harness  # noqa: E402

from bubba.cognition.memory.api import open_memory  # noqa: E402
from bubba.serving.memory import MemoryReader  # noqa: E402
from bubba.serving.tool_loop import ToolLoop, ToolLoopError  # noqa: E402

FACT = (
    "The lighthouse access code is ZX-41. "
    "[source: test/notes.txt | heading: code]"
)
QUESTION = "What is the lighthouse access code?"
HINT = "The lighthouse access code is ZX-41."


def _tiny_store(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "tiny-store"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "memory.json").write_text(
        json.dumps({"embedder": "hashing-1024-v3", "fusion": "safe"}),
        encoding="utf-8",
    )
    fabric = open_memory(root)
    try:
        fabric.observe(FACT, kind="semantic")
        hits = fabric.search("lighthouse access code", limit=1, live_check=False)
    finally:
        fabric.close()
    assert hits, "the tiny store did not return its record"
    return root, str(hits[0]["record_id"])


def _question(record_id: str) -> dict:
    return {
        "id": "tiny-01",
        "split": "same_words",
        "question": QUESTION,
        "gold_ids": [record_id],
        "gold_rank": 1,
        "answer_hint": HINT,
    }


def test_score_requires_a_used_gold_record() -> None:
    question = {"gold_ids": ["rec_gold1234"], "answer_hint": HINT}
    good = "The lighthouse access code is ZX-41. Record: rec_gold1234."
    row = harness.score_question(question, good, {"rec_gold1234"})
    assert row["correct"] is True
    assert row["source_ok"] is True
    assert row["grounded"] is True
    assert row["content_ok"] is True

    no_source = harness.score_question(
        question, "The lighthouse access code is ZX-41.", {"rec_gold1234"}
    )
    assert no_source["correct"] is False
    assert no_source["source_ok"] is False

    wrong_source = harness.score_question(
        question,
        "The lighthouse access code is ZX-41. Record: rec_other9999.",
        set(),
    )
    assert wrong_source["correct"] is False
    assert wrong_source["source_ok"] is False
    assert wrong_source["invented_ids"] == ["rec_other9999"]

    ungrounded = harness.score_question(question, good, {"rec_other9999"})
    assert ungrounded["gold_cited"] is True
    assert ungrounded["grounded"] is False
    assert ungrounded["correct"] is False

    refusal = harness.score_question(
        question, f"I do not know. {good}", {"rec_gold1234"}
    )
    assert refusal["refusal"] is True
    assert refusal["correct"] is False


def test_report_shape_names_every_run_field() -> None:
    shape = harness.report_shape()
    assert shape["schema"] == "reasoning-memory/1"
    assert shape["status"] == "shape"
    assert set(shape["arms"]) == set(harness.ARMS)
    assert shape["arms"]["tool_thinking_on"]["thinking"] is True
    assert shape["arms"]["tool_thinking_off"]["thinking"] is False
    assert shape["scoring"]["hint_overlap_threshold"] == 0.5
    for key in (
        "wall_s",
        "prompt_tokens",
        "completion_tokens",
        "peak_gpu_mb",
        "hint_overlap",
    ):
        assert key in shape["units"]
    for key in (
        "source_root",
        "sha256",
        "working_copy",
        "working_sha256_before",
        "working_sha256_after",
        "source_unchanged",
    ):
        assert key in shape["store"]
    for key in ("health_after_http", "gpu_after_mb", "released"):
        assert key in shape["card"]
    for key in ("rounds", "cap_reached", "cap_before_tool", "used_gold"):
        assert key in shape["row_shape"]
    for key in (
        "answers_with_visible",
        "used_gold",
        "caps_reached",
        "caps_before_tool",
    ):
        assert key in shape["summary_shape"]


def test_the_frozen_store_and_source_are_still_pinned() -> None:
    frozen, hints = harness.load_frozen(
        harness.DEFAULT_FROZEN, harness.DEFAULT_SOURCE
    )
    stats = harness.store_stats(harness.DEFAULT_STORE)
    assert stats["sha256"] == frozen["store_sha256"]
    assert stats["records"] == frozen["counts"]["records"] == 6103
    assert stats["active"] == frozen["counts"]["active"] == 6103
    assert frozen["frozen_on"] == "2026-12-12"
    assert len(frozen["questions"]) == 40
    assert len(hints) == 40


def test_the_read_tool_returns_the_source_and_refuses_bad_ids(tmp_path: Path) -> None:
    root, record_id = _tiny_store(tmp_path)
    tool = harness.ReadOneRecord(root / "store" / "memory.sqlite3")
    output = tool({"record_id": record_id})
    assert f"id={record_id}" in output
    assert "test/notes.txt > code" in output
    assert "ZX-41" in output
    assert "record_id is not a memory record id" in tool({"record_id": "bad"})
    assert "no such record" in tool({"record_id": "rec_missing"})
    assert (root / "store" / "memory.sqlite3").is_file()


def test_the_stub_calls_search_then_read_and_cites_the_gold(tmp_path: Path) -> None:
    root, record_id = _tiny_store(tmp_path)
    question = _question(record_id)
    reader = MemoryReader(root, limit=5, max_chars=3000)
    server, thread, url = harness.start_stub(harness.StubModel([question]))
    try:
        toolbox = harness.MemoryToolBox(
            tmp_path / "tools",
            memory=reader,
            extra={
                "read_record": (
                    harness.READ_RECORD_SPEC,
                    harness.ReadOneRecord(reader.db_path),
                )
            },
        )
        names = [
            spec["function"]["name"] for spec in toolbox.specs()
        ]
        assert names == ["search_memory", "read_record"]
        loop = ToolLoop(url, toolbox, max_rounds=3, max_tokens=64)
        run = loop.run(QUESTION, system=harness.TOOL_SYSTEM)
    finally:
        harness.stop_stub(server, thread)
        reader.close()
    assert [step.name for step in run.steps] == ["search_memory", "read_record"]
    assert record_id in run.answer
    used: set[str] = set()
    for step in run.steps:
        used.update(harness.cited_ids(step.output))
    row = harness.score_question(question, run.answer, used)
    assert row["correct"] is True
    assert row["grounded"] is True
    assert row["gold_cited"] is True


def test_the_packed_stub_answers_only_when_the_gold_is_in_the_block(
    tmp_path: Path,
) -> None:
    root, record_id = _tiny_store(tmp_path)
    question = _question(record_id)
    reader = MemoryReader(root, limit=5, max_chars=3000)
    server, thread, url = harness.start_stub(harness.StubModel([question]))
    try:
        rows = harness.run_packed_stub(
            reader, [question], url, max_tokens=64
        )
    finally:
        harness.stop_stub(server, thread)
        reader.close()
    assert len(rows) == 1
    assert rows[0]["correct"] is True
    assert any(
        record["id"] == record_id for record in rows[0]["memory"]["used"]
    )


def test_the_copy_gets_the_bge_config_and_the_source_is_not_opened(
    tmp_path: Path,
) -> None:
    root, _ = _tiny_store(tmp_path)
    working, temp = harness.copy_store(root)
    try:
        config = json.loads(
            (working / "configs" / "memory.json").read_text(encoding="utf-8")
        )
        assert config["embedder"] == "bge-small-en-v1.5"
        assert config["fusion"] == "vector_first"
        assert (working / "store" / "memory.sqlite3").is_file()
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def _model_reply(
    *,
    content: str = "",
    tool_calls: list[dict] | None = None,
    finish: str = "stop",
    prompt: int = 10,
    completion: int = 5,
) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "test",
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
            "prompt_per_second": 1.0,
            "predicted_per_second": 1.0,
        },
    }


def test_the_loop_keeps_the_call_and_usage_when_the_cap_stops_it(
    tmp_path: Path,
) -> None:
    root, record_id = _tiny_store(tmp_path)
    reader = MemoryReader(root, limit=5, max_chars=3000)
    question = _question(record_id)

    class CapModel:
        def __init__(self) -> None:
            self.round = 0

        def respond(self, _payload: dict) -> dict:
            self.round += 1
            if self.round == 1:
                return _model_reply(
                    tool_calls=[
                        {
                            "id": "call_search",
                            "type": "function",
                            "function": {
                                "name": "search_memory",
                                "arguments": json.dumps(
                                    {"query": QUESTION, "limit": 5}
                                ),
                            },
                        }
                    ],
                    finish="tool_calls",
                    prompt=10,
                    completion=5,
                )
            return _model_reply(
                finish="length", prompt=20, completion=8
            )

    server, thread, url = harness.start_stub(CapModel())
    try:
        toolbox = harness.MemoryToolBox(
            tmp_path / "tools",
            memory=reader,
            extra={
                "read_record": (
                    harness.READ_RECORD_SPEC,
                    harness.ReadOneRecord(reader.db_path),
                )
            },
        )
        loop = ToolLoop(url, toolbox, max_rounds=3, max_tokens=64)
        with pytest.raises(ToolLoopError) as info:
            loop.run(QUESTION, system=harness.TOOL_SYSTEM)
    finally:
        harness.stop_stub(server, thread)
        reader.close()

    partial = info.value.partial
    assert [step.name for step in partial["steps"]] == ["search_memory"]
    assert partial["finish_reasons"] == ("tool_calls", "length")
    assert partial["usage"][0]["completion_tokens"] == 5
    assert partial["usage"][1]["completion_tokens"] == 8
    assert partial["cap_reached"] is True
    assert partial["cap_before_tool"] is False
    assert partial["rounds"] == 2

    row = harness._base_row(question)
    harness._apply_tool_partial(row, question, info.value, thinking=True)
    assert len(row["tool_calls"]) == 1
    assert row["prompt_tokens"] == 30
    assert row["completion_tokens"] == 13
    assert row["cap_reached"] is True
    assert row["cap_before_tool"] is False
    assert row["used_gold"] is True
    assert row["thinking"] is True


def test_the_loop_marks_a_cap_before_any_tool_call(tmp_path: Path) -> None:
    root, record_id = _tiny_store(tmp_path)
    reader = MemoryReader(root, limit=5, max_chars=3000)
    question = _question(record_id)

    class FirstCap:
        def respond(self, _payload: dict) -> dict:
            return _model_reply(finish="length", prompt=12, completion=64)

    server, thread, url = harness.start_stub(FirstCap())
    try:
        toolbox = harness.MemoryToolBox(
            tmp_path / "tools",
            memory=reader,
            extra={
                "read_record": (
                    harness.READ_RECORD_SPEC,
                    harness.ReadOneRecord(reader.db_path),
                )
            },
        )
        loop = ToolLoop(url, toolbox, max_rounds=3, max_tokens=64)
        with pytest.raises(ToolLoopError) as info:
            loop.run(QUESTION, system=harness.TOOL_SYSTEM)
    finally:
        harness.stop_stub(server, thread)
        reader.close()

    partial = info.value.partial
    assert partial["steps"] == ()
    assert partial["finish_reasons"] == ("length",)
    assert partial["cap_reached"] is True
    assert partial["cap_before_tool"] is True
    assert partial["usage"][0]["completion_tokens"] == 64

    row = harness._base_row(question)
    harness._apply_tool_partial(row, question, info.value, thinking=True)
    assert row["tool_calls"] == []
    assert row["prompt_tokens"] == 12
    assert row["completion_tokens"] == 64
    assert row["cap_before_tool"] is True
    assert row["used_gold"] is False


def test_a_server_error_keeps_the_round_state(tmp_path: Path) -> None:
    root, record_id = _tiny_store(tmp_path)
    reader = MemoryReader(root, limit=5, max_chars=3000)

    class FiveHundred(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - http.server's method name
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"boom")

        def log_message(self, *args) -> None:  # noqa: ANN002 - keep the test quiet
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FiveHundred)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        toolbox = harness.MemoryToolBox(
            tmp_path / "tools",
            memory=reader,
            extra={
                "read_record": (
                    harness.READ_RECORD_SPEC,
                    harness.ReadOneRecord(reader.db_path),
                )
            },
        )
        loop = ToolLoop(
            f"http://127.0.0.1:{server.server_address[1]}",
            toolbox,
            max_rounds=2,
            max_tokens=64,
        )
        with pytest.raises(ToolLoopError) as info:
            loop.run(QUESTION, system=harness.TOOL_SYSTEM)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        reader.close()

    partial = info.value.partial
    assert partial["steps"] == ()
    assert partial["finish_reasons"] == ()
    assert partial["usage"] == ()
    assert partial["rounds"] == 1
    assert partial["cap_reached"] is False
    assert partial["cap_before_tool"] is False


def test_a_truncated_tool_call_keeps_the_current_round(tmp_path: Path) -> None:
    """A cut SSE chunk keeps the prior step and the round's call and usage."""

    root, record_id = _tiny_store(tmp_path)
    reader = MemoryReader(root, limit=5, max_chars=3000)
    question = _question(record_id)
    posts = 0

    class CutStream(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - http.server's method name
            nonlocal posts
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            posts += 1
            if posts == 1:
                chunks = [
                    "data: "
                    + json.dumps(
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "search_memory",
                                                    "arguments": json.dumps(
                                                        {"query": QUESTION}
                                                    ),
                                                },
                                            }
                                        ]
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                        }
                    ),
                    "data: "
                    + json.dumps(
                        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}
                    ),
                    "data: [DONE]",
                ]
            else:
                chunks = [
                    "data: "
                    + json.dumps(
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_2",
                                                "type": "function",
                                                "function": {
                                                    "name": "search_memory",
                                                    "arguments": '{"query": "light',
                                                },
                                            }
                                        ]
                                    }
                                }
                            ],
                            "usage": {"prompt_tokens": 20, "completion_tokens": 6},
                        }
                    ),
                    # A cut chunk: the JSON never closes.
                    'data: {"choices": [{"delta": {"tool_calls": [{"index": 0,'
                    ' "function": {"arguments": "house"}}]}}',
                ]
            body = ("\n\n".join(chunks) + "\n\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:  # noqa: ANN002 - keep the test quiet
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), CutStream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        toolbox = harness.MemoryToolBox(
            tmp_path / "tools",
            memory=reader,
            extra={
                "read_record": (
                    harness.READ_RECORD_SPEC,
                    harness.ReadOneRecord(reader.db_path),
                )
            },
        )
        loop = ToolLoop(
            f"http://127.0.0.1:{server.server_address[1]}",
            toolbox,
            max_rounds=3,
            max_tokens=64,
        )
        with pytest.raises(ToolLoopError) as info:
            loop.run(QUESTION, stream=True, system=harness.TOOL_SYSTEM)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        reader.close()

    partial = info.value.partial
    assert [step.name for step in partial["steps"]] == ["search_memory", "search_memory"]
    assert "ZX-41" in partial["steps"][0].output
    assert partial["steps"][1].output.startswith("refused: the stream was cut")
    assert partial["finish_reasons"] == ("tool_calls", "truncated")
    assert partial["usage"][0]["completion_tokens"] == 4
    assert partial["usage"][1]["completion_tokens"] == 6
    assert partial["rounds"] == 2
    assert partial["cap_reached"] is False
    assert partial["cap_before_tool"] is False

    row = harness._base_row(question)
    harness._apply_tool_partial(row, question, info.value, thinking=False)
    assert [call["name"] for call in row["tool_calls"]] == [
        "search_memory",
        "search_memory",
    ]
    assert row["completion_tokens"] == 10
    assert row["used_gold"] is True
