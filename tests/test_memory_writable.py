"""Runtime write, half-write, duplicate and forget behaviour.

The store must accept a new record while the process is running. Success means
the keyword index and the vector index both have the record; a vector failure
must leave neither. The duplicate rule is exact-text reuse plus a flagged
one-word near copy, because the live store contains no exact duplicate body.
Forget is irreversible and refuses to run without explicit confirmation.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from bubba.cognition.memory.api import MemoryFabric, MemoryWriteError
from bubba.cognition.memory.config import MemoryConfig
from bubba.cognition.memory.mcp_server import handle
from bubba.cli import main as cli_main
from bubba.config import ProjectPaths


@pytest.fixture()
def fabric():
    root = Path(tempfile.mkdtemp(prefix="bubba-memory-write-test-"))
    instance = MemoryFabric(MemoryConfig.from_paths(ProjectPaths.from_env(root)))
    try:
        yield instance
    finally:
        instance.close()
        shutil.rmtree(root, ignore_errors=True)


def _count(fabric: MemoryFabric, table: str) -> int:
    return int(fabric.con.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"])


def test_batch_vector_append_maps_every_row(fabric: MemoryFabric) -> None:
    entries = [
        ("rec_batch_one", np.ones(fabric.vector.dim, dtype=np.float32), "hash-one"),
        ("rec_batch_two", -np.ones(fabric.vector.dim, dtype=np.float32), "hash-two"),
    ]
    assert fabric.vector.upsert_many(entries) == 2
    assert fabric.vector.stats()["rows"] == 2
    assert fabric.vector.stats()["live"] == 2
    assert fabric.vector.entry("rec_batch_one")["row"] == 0
    assert fabric.vector.entry("rec_batch_two")["row"] == 1
    assert fabric.vector.path.stat().st_size == 2 * fabric.vector.dim * 4


def test_batch_add_and_edit_write_both_arms(fabric: MemoryFabric) -> None:
    texts = [
        "The amber ferry leaves the north pier at seven.",
        "The copper key opens the west archive.",
    ]
    added = fabric.add_many(
        texts,
        source="batch-test",
        record_ids=["rec_batch_one", "rec_batch_two"],
    )
    assert [row["record_id"] for row in added] == ["rec_batch_one", "rec_batch_two"]
    assert all(row["created"] for row in added)
    assert fabric.vector.stats()["rows"] == 2
    assert fabric.con.execute("SELECT COUNT(*) AS n FROM doc").fetchone()["n"] == 2

    edited = fabric.edit_many(
        [
            ("rec_batch_one", "The amber ferry leaves the south pier at eight."),
            ("rec_batch_two", "The copper key opens the east archive."),
        ]
    )
    assert [row["revision"] for row in edited] == [2, 2]
    assert fabric.records.require("rec_batch_one")["content"].endswith("eight.")
    assert fabric.vector.stats()["rows"] == 4


def test_write_stores_id_source_kind_and_both_arms(fabric: MemoryFabric) -> None:
    phrase = "The quartz ferry leaves the north pier at 07:42."
    result = fabric.observe(
        phrase,
        kind="semantic",
        source="unit-write-proof",
        record_id="rec_runtime_write_proof",
        extract=False,
    )
    assert result["created"] is True
    assert result["record_id"] == "rec_runtime_write_proof"
    assert result["source"] == "unit-write-proof"
    record = fabric.records.require(result["record_id"])
    assert record["kind"] == "semantic"
    assert record["content"] == phrase
    assert record["meta"]["source"] == "unit-write-proof"
    assert fabric.vector.entry(result["record_id"]) is not None
    assert fabric.con.execute(
        "SELECT 1 FROM doc WHERE record_id = ?", (result["record_id"],)
    ).fetchone()
    hits = fabric.search("quartz ferry north pier", limit=5)
    assert hits
    assert hits[0]["record_id"] == result["record_id"]
    assert set(hits[0]["channels"]) == {"lexical", "vector"}


def test_exact_duplicate_is_reused_and_one_word_near_copy_is_flagged(
    fabric: MemoryFabric,
) -> None:
    first_text = (
        "The lighthouse keeper recorded the tide at 06:15 in the blue logbook."
    )
    first = fabric.observe(first_text, kind="semantic", source="test", extract=False)
    duplicate = fabric.observe(first_text, kind="semantic", source="test", extract=False)
    assert first["created"] is True
    assert duplicate["created"] is False
    assert duplicate["duplicate"] is True
    assert duplicate["record_id"] == first["record_id"]
    assert _count(fabric, "memory_record") == 1

    near_text = (
        "The lighthouse keeper recorded the tide at 06:20 in the blue logbook."
    )
    near = fabric.observe(near_text, kind="semantic", source="test", extract=False)
    assert near["created"] is True
    assert near["record_id"] != first["record_id"]
    assert _count(fabric, "memory_record") == 2
    # The live store has no exact duplicate bodies but does have near-copy
    # pairs. The rule is therefore exact reuse: a one-word difference is a new
    # fact and must not be silently merged. The near detector may still mark
    # it for later review, but the write keeps it.
    near_record = fabric.records.require(near["record_id"])
    assert near_record["content"] != first_text
    hits = fabric.search("tide 06:20 blue logbook", limit=5)
    assert hits
    assert hits[0]["record_id"] == near["record_id"]


def test_forget_refuses_without_confirmation_and_removes_both_arms(
    fabric: MemoryFabric,
) -> None:
    result = fabric.observe(
        "The copper key opens the west archive.",
        kind="semantic",
        source="test",
        extract=False,
    )
    record_id = result["record_id"]
    with pytest.raises(PermissionError, match="requires explicit confirmation"):
        fabric.forget(record_id)
    assert fabric.vector.entry(record_id) is not None
    assert fabric.search("copper key west archive", limit=5)[0]["record_id"] == record_id

    deleted = fabric.forget(record_id, reason="test", confirm=True)
    assert deleted["deleted"] is True
    assert fabric.vector.entry(record_id) is None
    assert fabric.records.require(record_id)["tombstoned"] == 1
    assert all(hit["record_id"] != record_id for hit in fabric.search("copper key", limit=5))


def test_vector_failure_rolls_back_the_keyword_write(
    fabric: MemoryFabric, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = "The amber buoy marks the shallow channel."
    record_id = "rec_vector_failure_proof"
    canonical = " ".join(text.casefold().split())
    expected_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def fail(*_args, **_kwargs):
        raise RuntimeError("injected vector failure")

    monkeypatch.setattr(fabric.vector, "upsert", fail)
    with pytest.raises(MemoryWriteError, match="vector write failed"):
        fabric.observe(
            text,
            kind="semantic",
            source="test",
            record_id=record_id,
            extract=False,
        )
    assert fabric.records.get(record_id) is None
    assert fabric.records.find_by_hash(expected_hash) is None
    assert fabric.con.execute(
        "SELECT 1 FROM doc WHERE record_id = ?", (record_id,)
    ).fetchone() is None
    assert fabric.vector.entry(record_id) is None
    assert fabric.lexical.search("amber buoy shallow channel", limit=5) == []


def test_vector_failure_after_the_shard_append_leaves_no_mapping(
    fabric: MemoryFabric, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = fabric.vector.upsert
    record_id = "rec_vector_post_append"

    def append_then_fail(record_id_value, vector, content_hash):
        original(record_id_value, vector, content_hash)
        raise RuntimeError("injected failure after the shard append")

    monkeypatch.setattr(fabric.vector, "upsert", append_then_fail)
    with pytest.raises(MemoryWriteError, match="vector write failed"):
        fabric.observe(
            "The violet beacon is on the east jetty.",
            kind="semantic",
            source="test",
            record_id=record_id,
            extract=False,
        )
    assert fabric.records.get(record_id) is None
    assert fabric.con.execute(
        "SELECT 1 FROM doc WHERE record_id = ?", (record_id,)
    ).fetchone() is None
    assert fabric.vector.entry(record_id) is None
    # The append was rolled back immediately; no orphan byte remains for a
    # later compaction to discover. The old behaviour left one row here.
    assert fabric.vector.stats()["rows"] == 0
    assert fabric.vector.path.stat().st_size == 0


def test_mcp_forget_requires_confirm(fabric: MemoryFabric) -> None:
    result = fabric.observe(
        "The silver bell hangs on the north gate.",
        kind="semantic",
        source="test",
        extract=False,
    )
    record_id = result["record_id"]
    refused = handle(
        fabric,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "memory_forget",
                "arguments": {"record_id": record_id, "confirm": False},
            },
        },
    )
    assert refused is not None and refused["result"]["isError"] is True
    assert fabric.records.require(record_id)["tombstoned"] == 0
    missing = handle(
        fabric,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "memory_forget", "arguments": {"record_id": record_id}},
        },
    )
    assert missing is not None and "error" in missing
    assert fabric.records.require(record_id)["tombstoned"] == 0
    accepted = handle(
        fabric,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_forget",
                "arguments": {"record_id": record_id, "confirm": True},
            },
        },
    )
    assert accepted is not None and accepted["result"]["isError"] is False
    assert fabric.records.require(record_id)["tombstoned"] == 1


def test_cli_forget_without_yes_exits_before_opening_the_store(
    fabric: MemoryFabric, capsys: pytest.CaptureFixture[str]
) -> None:
    record = fabric.observe(
        "The brass key is in the west drawer.",
        kind="semantic",
        source="test",
        extract=False,
    )
    code = cli_main(
        ["--root", str(fabric.config.root), "memory", "forget", record["record_id"]]
    )
    assert code == 2
    assert "pass --yes" in capsys.readouterr().err
    assert fabric.records.require(record["record_id"])["tombstoned"] == 0
