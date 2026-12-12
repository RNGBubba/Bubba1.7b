"""Honesty rules for memory: live evidence wins, old evidence stays dated.

These tests use a temporary store with the default test embedder. They are
written before the ``verify_record`` and ``mark_record_unverified`` methods
exist, so they fail first and then cover each rule.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bubba.config import ProjectPaths
from bubba.cognition.memory.api import MemoryFabric
from bubba.cognition.memory.config import MemoryConfig
from bubba.cognition.memory.retrieval import Hit
from bubba.serving.memory import MemoryReader, build_block, prepare_chat


@pytest.fixture()
def fabric(tmp_path: Path):
    (tmp_path / "README.md").write_text("The live store has 223 active records.\n", encoding="utf-8")
    config = MemoryConfig.from_paths(ProjectPaths.from_env(tmp_path))
    instance = MemoryFabric(config)
    try:
        yield instance
    finally:
        instance.close()


def _old(fabric: MemoryFabric) -> dict:
    result = fabric.observe(
        "The live store has 222 active records.",
        kind="semantic",
        source="README.md",
        confidence=0.9,
        meta={"source_path": "README.md"},
    )
    return fabric.records.require(result["record_id"])


def test_a_live_file_change_wins_and_keeps_the_old_record(fabric: MemoryFabric) -> None:
    old = _old(fabric)
    result = fabric.verify_record(
        old["id"],
        "The live store has 223 active records.",
        source="README.md",
        source_kind="file",
        confidence=1.0,
    )
    assert result["changed"] is True
    assert result["record_id"] != old["id"]
    old_after = fabric.records.require(old["id"])
    new_after = fabric.records.require(result["record_id"])
    assert old_after["status"] == "superseded"
    assert old_after["content"] == old["content"]
    assert old_after["meta"]["superseded_at"]
    assert old_after["meta"]["changed_since"] is True
    assert new_after["meta"]["check_status"] == "verified"
    assert new_after["meta"]["source_kind"] == "file"
    assert new_after["meta"]["changed_since"] is False
    assert new_after["meta"]["supersedes"] == old["id"]
    assert new_after["confidence"] == 1.0
    assert new_after["sources"]
    assert new_after["created_at"]
    assert new_after["meta"]["source_ref"] == "README.md"
    assert "LIVE VALUE" in new_after["content"]
    assert "MEMORY CHECK" in new_after["content"]
    assert "223" in new_after["content"]
    assert old["id"] in new_after["content"]
    hits = fabric.search("live store 223 active records")
    ids = [hit["record_id"] for hit in hits]
    assert result["record_id"] in ids
    assert old["id"] not in ids
    new_hit = next(hit for hit in hits if hit["record_id"] == result["record_id"])
    assert "LIVE VALUE" in new_hit["content"]
    assert "MEMORY CHECK" in new_hit["content"]


def test_an_unchanged_file_check_adds_a_date_not_a_version(fabric: MemoryFabric) -> None:
    old = _old(fabric)
    result = fabric.verify_record(
        old["id"],
        "The live store has 222 active records.",
        source="README.md",
        source_kind="file",
    )
    assert result["changed"] is False
    assert result["record_id"] == old["id"]
    current = fabric.records.require(old["id"])
    assert current["status"] == "active"
    assert current["meta"]["check_status"] == "verified"
    assert current["meta"]["checked_at"]
    assert current["meta"]["changed_since"] is False
    assert len(fabric.records.list_records(project_id="default")) == 1


def test_an_unchecked_record_keeps_a_plain_mark(fabric: MemoryFabric) -> None:
    old = _old(fabric)
    marked = fabric.mark_record_unverified(old["id"], "the source is not on disk")
    assert marked["check_status"] == "unverified"
    current = fabric.records.require(old["id"])
    assert current["status"] == "active"
    assert current["meta"]["check_status"] == "unverified"
    assert current["meta"]["check_reason"] == "the source is not on disk"
    hits = fabric.search("live store active records")
    hit = next(item for item in hits if item["record_id"] == old["id"])
    assert hit["content"].startswith("UNVERIFIED MEMORY")
    assert "the source is not on disk" in hit["content"]


def test_a_file_code_or_tool_result_can_be_the_live_source(
    fabric: MemoryFabric, tmp_path: Path
) -> None:
    for index, source_kind in enumerate(("file", "code", "tool")):
        if source_kind == "tool":
            source = "sqlite count"
        else:
            suffix = ".py" if source_kind == "code" else ".txt"
            path = tmp_path / f"live-{source_kind}{suffix}"
            path.write_text("the source exists\n", encoding="utf-8")
            source = path.name
        observed = fabric.observe(
            f"The value is {index}.",
            kind="semantic",
            source=source,
            extract=False,
            check_near=False,
        )
        result = fabric.verify_record(
            observed["record_id"],
            f"The live value is {index + 1}.",
            source=source,
            source_kind=source_kind,
        )
        assert result["changed"] is True
        current = fabric.records.require(result["record_id"])
        assert current["meta"]["source_kind"] == source_kind
        assert current["meta"]["check_status"] == "verified"


def test_a_missing_file_or_code_source_is_refused(fabric: MemoryFabric) -> None:
    old = _old(fabric)
    with pytest.raises(ValueError, match="does not exist"):
        fabric.verify_record(
            old["id"],
            "The live store has 223 active records.",
            source="no-such-file.md",
            source_kind="file",
        )
    assert fabric.records.require(old["id"])["status"] == "active"


def test_a_superseded_record_cannot_start_a_second_correction(fabric: MemoryFabric) -> None:
    old = _old(fabric)
    first = fabric.verify_record(
        old["id"],
        "The live store has 223 active records.",
        source="README.md",
        source_kind="file",
    )
    with pytest.raises(ValueError, match="current active record"):
        fabric.verify_record(
            old["id"],
            "The live store has 224 active records.",
            source="README.md",
            source_kind="file",
        )
    assert fabric.records.require(first["record_id"])["status"] == "active"
    assert sum(
        1
        for record in fabric.records.list_records(project_id="default")
        if record["status"] == "active" and not record["tombstoned"]
    ) == 1


def test_a_failed_correction_rolls_back(fabric: MemoryFabric, monkeypatch: pytest.MonkeyPatch) -> None:
    old = _old(fabric)
    before = len(fabric.records.list_records(project_id="default"))

    def fail(*args, **kwargs):
        raise RuntimeError("write failed")

    monkeypatch.setattr(fabric.records, "supersede", fail)
    with pytest.raises(RuntimeError, match="write failed"):
        fabric.verify_record(
            old["id"],
            "The live store has 223 active records.",
            source="README.md",
            source_kind="file",
        )
    assert len(fabric.records.list_records(project_id="default")) == before
    assert fabric.records.require(old["id"])["status"] == "active"


def test_a_legacy_record_without_a_check_is_marked(fabric: MemoryFabric) -> None:
    old = _old(fabric)
    meta = dict(old["meta"])
    for key in ("check_status", "checked_at", "changed_since"):
        meta.pop(key, None)
    fabric.con.execute(
        "UPDATE memory_record SET meta = ? WHERE id = ?",
        (json.dumps(meta), old["id"]),
    )
    hits = fabric.search("live store active records")
    hit = next(item for item in hits if item["record_id"] == old["id"])
    assert hit["content"].startswith("UNVERIFIED MEMORY")
    assert "no live check is recorded" in hit["content"]


def test_a_procedure_without_a_source_is_marked_unverified(fabric: MemoryFabric) -> None:
    result = fabric.save_procedure(
        "Unsourced checklist",
        ["Check the thing"],
        task="Check the thing",
        outcome="success",
        source=None,
    )
    record = fabric.records.require(result["record_id"])
    assert record["meta"]["check_status"] == "unverified"
    hits = fabric.search("Unsourced checklist")
    hit = next(item for item in hits if item["record_id"] == result["record_id"])
    assert hit["content"].startswith("UNVERIFIED MEMORY")
    assert "procedure has no live source" in hit["content"]


def test_a_model_guess_cannot_be_the_live_correction(fabric: MemoryFabric) -> None:
    old = _old(fabric)
    before = len(fabric.records.list_records(project_id="default"))
    with pytest.raises(ValueError, match="file, code or tool"):
        fabric.verify_record(
            old["id"],
            "The live store has 999 active records.",
            source="model guess",
            source_kind="model",
        )
    assert len(fabric.records.list_records(project_id="default")) == before
    assert fabric.records.require(old["id"])["status"] == "active"


def test_the_reader_prompt_says_the_old_record_disagrees(
    fabric: MemoryFabric, tmp_path: Path
) -> None:
    old = _old(fabric)
    result = fabric.verify_record(
        old["id"],
        "The live store has 223 active records.",
        source="README.md",
        source_kind="file",
    )
    fabric.close()
    reader = MemoryReader(tmp_path)
    try:
        records = reader.search("live store active records")
        assert records
        block = build_block(list(records), 5_000)
        assert "LIVE VALUE" in block.text
        assert "MEMORY CHECK" in block.text
        assert "223 active" in block.text
        assert old["id"] in block.text
        prepared = prepare_chat(
            reader, {"messages": [{"role": "user", "content": "live store active records"}]}
        )
        assert prepared is not None
        messages = [str(message.get("content") or "") for message in prepared.messages]
        assert any("LIVE VALUE" in text and old["id"] in text for text in messages)
    finally:
        reader.close()


def _checkable(fabric: MemoryFabric, tmp_path: Path, *, value: str = "The fact is 1.") -> dict:
    path = tmp_path / "live-fact.txt"
    path.write_text(value + "\n", encoding="utf-8")
    return fabric.observe(
        value,
        kind="semantic",
        source="live-fact.txt",
        confidence=0.9,
        meta={
            "source_ref": "live-fact.txt",
            "source_kind": "file",
            "live_value": value,
            "source_pattern": r"The fact is (\d+)\.",
            "live_template": "The fact is {0}.",
        },
        extract=False,
        check_near=False,
    )


def test_a_turn_stamps_an_unchanged_file_record(fabric: MemoryFabric, tmp_path: Path) -> None:
    result = _checkable(fabric, tmp_path)
    record = fabric.records.require(result["record_id"])
    before = record["meta"].get("checked_at")
    hits = fabric.search("live fact")
    hit = next(item for item in hits if item["record_id"] == result["record_id"])
    current = fabric.records.require(result["record_id"])
    assert current["status"] == "active"
    assert current["meta"]["check_status"] == "verified"
    assert current["meta"]["checked_at"]
    assert current["meta"]["checked_at"] != before
    assert hit["content"] == "The fact is 1."


def test_a_turn_corrects_a_changed_file_without_a_manual_call(
    fabric: MemoryFabric, tmp_path: Path
) -> None:
    result = _checkable(fabric, tmp_path)
    (tmp_path / "live-fact.txt").write_text("The fact is 2.\n", encoding="utf-8")
    hits = fabric.search("live fact")
    old = fabric.records.require(result["record_id"])
    assert old["status"] == "superseded"
    assert old["meta"]["changed_since"] is True
    assert old["meta"]["superseded_at"]
    current = next(item for item in hits if item["record_id"] != result["record_id"])
    assert current["content"].startswith("LIVE VALUE")
    assert "The fact is 2." in current["content"]
    assert "MEMORY CHECK" in current["content"]
    assert result["record_id"] in current["content"]


def test_a_turn_marks_a_missing_file_unverified(fabric: MemoryFabric) -> None:
    result = fabric.observe(
        "The fact is 1.",
        kind="semantic",
        source="missing.txt",
        meta={
            "source_ref": "missing.txt",
            "source_kind": "file",
            "live_value": "The fact is 1.",
            "source_pattern": r"The fact is (\d+)\.",
        },
        extract=False,
        check_near=False,
    )
    hits = fabric.search("missing fact")
    hit = next(item for item in hits if item["record_id"] == result["record_id"])
    assert hit["content"].startswith("UNVERIFIED MEMORY")
    assert "does not exist" in hit["content"]
    current = fabric.records.require(result["record_id"])
    assert current["status"] == "active"
    assert current["meta"]["check_status"] == "unverified"


def test_a_turn_checks_one_record_once(fabric: MemoryFabric, tmp_path: Path, monkeypatch) -> None:
    result = _checkable(fabric, tmp_path)
    record = fabric.records.require(result["record_id"])
    calls: list[str] = []
    real = fabric._read_live_source

    def counted(record_id, meta):
        calls.append(record_id)
        return real(record_id, meta)

    monkeypatch.setattr(fabric, "_read_live_source", counted)
    hit = fabric._check_live_hits(
        [
            Hit(
                record_id=record["id"],
                kind=record["kind"],
                content=record["content"],
                summary=record["summary"],
                confidence=record["confidence"],
                source_ids=[],
                score=1.0,
                    channels=["test"],
                    importance=0.5,
                    status="active",
                    created_at=record["created_at"],
                    updated_at=record["updated_at"],
                    tags=[],
                    meta=dict(record["meta"]),
                ),
                Hit(
                    record_id=record["id"],
                    kind=record["kind"],
                    content=record["content"],
                    summary=record["summary"],
                    confidence=record["confidence"],
                    source_ids=[],
                    score=0.5,
                    channels=["test"],
                    importance=0.5,
                    status="active",
                    created_at=record["created_at"],
                    updated_at=record["updated_at"],
                    tags=[],
                    meta=dict(record["meta"]),
                ),
        ]
    )
    assert len(hit) == 2
    assert calls == [record["id"]]


def test_a_turn_marks_a_slow_check_unverified(
    fabric: MemoryFabric, tmp_path: Path, monkeypatch
) -> None:
    import time as _time

    result = _checkable(fabric, tmp_path)

    def slow(record_id, meta):
        _time.sleep(0.15)
        return "The fact is 1."

    monkeypatch.setattr(fabric, "_read_live_source", slow)
    monkeypatch.setattr("bubba.cognition.memory.api.LIVE_CHECK_LIMIT_MS", 1.0)
    hits = fabric.search("live fact")
    hit = next(item for item in hits if item["record_id"] == result["record_id"])
    assert hit["content"].startswith("UNVERIFIED MEMORY")
    assert "time limit" in hit["content"]


def test_a_record_without_a_file_or_code_path_is_not_checked(
    fabric: MemoryFabric, tmp_path: Path, monkeypatch
) -> None:
    result = _checkable(fabric, tmp_path)
    record = fabric.records.require(result["record_id"])
    meta = dict(record["meta"])
    meta.pop("source_ref", None)
    meta.pop("source_kind", None)
    meta["source"] = "a plain note label"
    fabric.con.execute("UPDATE memory_record SET meta = ? WHERE id = ?", (json.dumps(meta), record["id"]))

    def forbidden(*args, **kwargs):
        raise AssertionError("a record without a path must not be checked")

    monkeypatch.setattr(fabric, "_read_live_source", forbidden)
    hits = fabric.search("live fact")
    assert any(item["record_id"] == record["id"] for item in hits)


def test_a_turn_corrects_a_second_file_change(
    fabric: MemoryFabric, tmp_path: Path
) -> None:
    first = _checkable(fabric, tmp_path)
    (tmp_path / "live-fact.txt").write_text("The fact is 2.\n", encoding="utf-8")
    first_hits = fabric.search("live fact")
    first_current = next(item for item in first_hits if item["record_id"] != first["record_id"])
    assert first_current["meta"]["source_pattern"] == r"The fact is (\d+)\."

    (tmp_path / "live-fact.txt").write_text("The fact is 3.\n", encoding="utf-8")
    second_hits = fabric.search("live fact")
    second_current = next(
        item for item in second_hits if item["record_id"] not in {first["record_id"], first_current["record_id"]}
    )
    assert "The fact is 3." in second_current["content"]
    assert first_current["record_id"] in second_current["content"]
    assert fabric.records.require(first["record_id"])["status"] == "superseded"
    assert fabric.records.require(first_current["record_id"])["status"] == "superseded"
    active = [
        record
        for record in fabric.records.list_records(project_id="default")
        if record["status"] == "active" and not record["tombstoned"]
    ]
    assert [record["id"] for record in active] == [second_current["record_id"]]


def test_a_turn_checks_a_normal_source_path_and_marks_it_unverified(
    fabric: MemoryFabric, tmp_path: Path
) -> None:
    (tmp_path / "plain-fact.txt").write_text("The fact is 1.\n", encoding="utf-8")
    result = fabric.observe(
        "The fact is 1.",
        kind="semantic",
        source="plain-fact.txt",
        extract=False,
        check_near=False,
    )
    hits = fabric.search("plain fact")
    hit = next(item for item in hits if item["record_id"] == result["record_id"])
    assert hit["content"].startswith("UNVERIFIED MEMORY")
    assert "extraction rule" in hit["content"]
    current = fabric.records.require(result["record_id"])
    assert current["status"] == "active"
    assert current["meta"]["check_status"] == "unverified"


def test_a_turn_returns_from_a_slow_file_read(
    fabric: MemoryFabric, tmp_path: Path, monkeypatch
) -> None:
    import time as _time
    from pathlib import Path as _Path

    result = _checkable(fabric, tmp_path)
    real = _Path.read_text

    def slow_read(self, *args, **kwargs):
        _time.sleep(0.15)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(_Path, "read_text", slow_read)
    monkeypatch.setattr("bubba.cognition.memory.api.LIVE_CHECK_LIMIT_MS", 1.0)
    started = _time.perf_counter()
    hits = fabric.search("live fact")
    elapsed = _time.perf_counter() - started
    hit = next(item for item in hits if item["record_id"] == result["record_id"])
    assert elapsed < 0.12
    assert hit["content"].startswith("UNVERIFIED MEMORY")
    assert "1 ms" in hit["content"]
