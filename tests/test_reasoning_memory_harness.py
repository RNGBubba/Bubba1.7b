"""The reasoning-loop memory harness on CPU, without a model or a card.

The real 6,103-record store is pinned by the frozen file; the tool test uses a
tiny hash store so it runs with the default interpreter. The stub answerer is
scripted from the gold ids on purpose: it proves the packed gate, the two tool
calls, the recorder and the citation gate, not model quality.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT / "scripts"))

import measure_reasoning_memory as harness  # noqa: E402

from bubba.cognition.memory.api import open_memory  # noqa: E402
from bubba.serving.memory import MemoryReader  # noqa: E402
from bubba.serving.tool_loop import ToolLoop  # noqa: E402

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
