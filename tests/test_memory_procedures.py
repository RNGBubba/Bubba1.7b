"""Procedural memory: save, retrieve, supersede, stale and erase.

The tests use a temporary store with the hash embedder, so they do not need
BGE. The reader path is the same ``MemoryReader`` and ``prepare_chat`` that
serving uses.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bubba.cognition.memory.api import MemoryFabric
from bubba.cognition.memory.config import MemoryConfig
from bubba.config import ProjectPaths
from bubba.serving.memory import MemoryReader, build_block, prepare_chat

STEPS = (
    "Warm the encoder and discard three encodes.",
    "Measure fifty adds and forty searches.",
    "Report median and p95 and withdraw any single add.",
)
TRIGGER = "How do I correct the memory capacity measurement?"


@pytest.fixture()
def fabric(tmp_path: Path):
    config = MemoryConfig.from_paths(ProjectPaths.from_env(tmp_path))
    instance = MemoryFabric(config)
    try:
        yield instance
    finally:
        instance.close()


def _save(fabric: MemoryFabric, **overrides):
    values = {
        "name": "Correct the memory capacity measurement",
        "steps": STEPS,
        "task": "Correct the capacity table for the real memory store.",
        "outcome": "success",
        "confidence": 0.9,
        "trigger": TRIGGER,
        "source": "vault/30 Memory/S5 Real Content Memory 2026-12-12.md",
    }
    values.update(overrides)
    return fabric.save_procedure(**values)


def test_a_finished_task_saves_ordered_steps_and_fields(fabric: MemoryFabric) -> None:
    result = _save(fabric)
    assert result["created"] is True
    assert result["version"] == 1
    procedure = fabric.records.procedure(result["procedure_id"])
    assert procedure is not None
    assert procedure["name"] == "Correct the memory capacity measurement"
    assert procedure["steps"] == list(STEPS)
    assert procedure["task"] == "Correct the capacity table for the real memory store."
    assert procedure["outcome"] == "success"
    assert procedure["confidence"] == pytest.approx(0.9)
    assert procedure["stale"] == 0
    assert procedure["last_used_at"] is None
    record = fabric.records.require(result["record_id"])
    assert record["kind"] == "procedural"
    assert "PROCEDURE: Correct the memory capacity measurement" in record["content"]
    assert "1. Warm the encoder" in record["content"]
    assert "2. Measure fifty" in record["content"]
    fabric.search(TRIGGER)
    used = fabric.records.procedure(result["procedure_id"])
    assert used is not None
    assert used["last_used_at"]
    assert used["use_count"] == 1


def test_the_reader_prompt_carries_the_name_and_ordered_steps(
    fabric: MemoryFabric, tmp_path: Path
) -> None:
    result = _save(fabric)
    fabric.close()
    reader = MemoryReader(tmp_path)
    try:
        records = reader.search(TRIGGER)
        assert records
        assert records[0].id == result["record_id"]
        block = build_block(list(records), 5_000)
        assert "PROCEDURE: Correct the memory capacity measurement" in block.text
        assert "1. Warm the encoder and discard three encodes." in block.text
        assert "2. Measure fifty adds and forty searches." in block.text
        prepared = prepare_chat(
            reader, {"messages": [{"role": "user", "content": TRIGGER}]}
        )
        assert prepared is not None
        assert prepared.block.records[0].id == result["record_id"]
        messages = [str(message.get("content") or "") for message in prepared.messages]
        assert any("PROCEDURE: Correct the memory capacity measurement" in text for text in messages)
        assert any("3. Report median and p95" in text for text in messages)
        used = prepared.meta("I used rec_real_procedure.")
        assert used["used"]
    finally:
        reader.close()


def test_same_normalised_name_is_one_procedure_and_a_change_supersedes(
    fabric: MemoryFabric,
) -> None:
    first = _save(fabric)
    duplicate = _save(fabric, name="  correct   the memory CAPACITY measurement ")
    assert duplicate["created"] is False
    assert duplicate["duplicate"] is True
    assert duplicate["procedure_id"] == first["procedure_id"]
    assert len(fabric.records.procedures()) == 1

    changed = _save(
        fabric,
        steps=(*STEPS, "Re-run the restart and serving proofs."),
        outcome="failure",
    )
    assert changed["created"] is True
    assert changed["version"] == 2
    history = fabric.records.procedures()
    assert len(history) == 2
    old = next(row for row in history if row["id"] == first["procedure_id"])
    assert old["superseded_by"] == changed["procedure_id"]
    assert old["superseded_at"]
    assert old["stale"] == 1
    assert old["stale_reason"] == "outcome changed"
    old_record = fabric.records.require(first["record_id"])
    assert old_record["status"] == "superseded"
    assert fabric.records.current_procedures()[0]["id"] == changed["procedure_id"]


def test_a_stale_procedure_is_not_current_or_retrieved(fabric: MemoryFabric) -> None:
    result = _save(fabric)
    fabric.mark_procedure_stale(result["procedure_id"], reason="not used for 90 days")
    current = fabric.records.current_procedures()
    assert current == []
    hits = fabric.search(TRIGGER)
    assert all(hit["record_id"] != result["record_id"] for hit in hits)
    row = fabric.records.procedure(result["procedure_id"])
    assert row is not None
    assert row["stale"] == 1
    assert row["stale_reason"] == "not used for 90 days"
    assert fabric.records.require(result["record_id"])["status"] == "superseded"


def test_expiry_marks_an_unused_procedure_stale(fabric: MemoryFabric) -> None:
    result = _save(fabric)
    fabric.con.execute(
        "UPDATE procedure SET created_at = '2020-01-01T00:00:00Z', "
        "last_used_at = NULL WHERE id = ?",
        (result["procedure_id"],),
    )
    assert fabric.expire_stale_procedures(stale_after_days=1) == 1
    row = fabric.records.procedure(result["procedure_id"])
    assert row is not None and row["stale"] == 1
    assert "not used" in str(row["stale_reason"])


def test_erase_requires_confirmation_and_removes_every_arm(
    fabric: MemoryFabric,
) -> None:
    result = _save(fabric)
    with pytest.raises(PermissionError):
        fabric.erase_procedure(result["procedure_id"], confirm=False)
    assert fabric.records.procedure(result["procedure_id"]) is not None
    assert fabric.records.require(result["record_id"])["tombstoned"] == 0

    deleted = fabric.erase_procedure(result["procedure_id"], confirm=True)
    assert deleted["procedure_rows"] == 1
    assert fabric.records.procedure(result["procedure_id"]) is None
    assert fabric.records.require(result["record_id"])["tombstoned"] == 1
    assert fabric.vector.entry(result["record_id"]) is None
    assert fabric.lexical.search("Correct the memory capacity measurement", limit=10) == []


def test_erase_removes_every_superseded_version(fabric: MemoryFabric) -> None:
    first = _save(fabric)
    second = _save(fabric, steps=(*STEPS, "Re-run the restart and serving proofs."))
    assert second["version"] == 2
    assert len(fabric.records.procedures()) == 2

    deleted = fabric.erase_procedure(second["procedure_id"], confirm=True)
    assert deleted["procedure_rows"] == 2
    assert fabric.records.procedure(first["procedure_id"]) is None
    assert fabric.records.procedure(second["procedure_id"]) is None
    assert fabric.records.require(first["record_id"])["tombstoned"] == 1
    assert fabric.records.require(second["record_id"])["tombstoned"] == 1
    assert fabric.vector.entry(first["record_id"]) is None
    assert fabric.vector.entry(second["record_id"]) is None
    assert fabric.lexical.search("Correct the memory capacity measurement", limit=10) == []
    assert fabric.records.current_procedures() == []
