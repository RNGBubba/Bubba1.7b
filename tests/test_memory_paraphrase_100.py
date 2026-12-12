"""The S11 100-question set is complete, varied and still points at the store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "eval" / "memory" / "real_questions_100.json"
FROZEN = ROOT / "data" / "eval" / "memory" / "real_questions_frozen_2026-12-12_100.json"
STORE = ROOT / "real-store" / "store" / "memory.sqlite3"
BGE = "bge-small-en-v1.5"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_frozen_100_set_is_complete_and_varied() -> None:
    payload = json.loads(FROZEN.read_text(encoding="utf-8"))
    source = json.loads(SOURCE.read_text(encoding="utf-8"))["questions"]
    questions = payload["questions"]
    assert payload["frozen_on"] == "2026-12-12"
    assert payload["chunk_chars"] == 256
    assert payload["chunk_overlap"] == 32
    assert payload["store"] == str(STORE)
    assert payload["store_sha256"] == _sha256(STORE)
    assert payload["source"] == str(SOURCE)
    assert payload["source_sha256"] == _sha256(SOURCE)
    assert len(questions) == 100
    assert len({row["id"] for row in questions}) == 100
    same = [row for row in questions if row["split"] == "same_words"]
    different = [row for row in questions if row["split"] == "different_words"]
    assert len(same) == 50
    assert len(different) == 50
    assert len({row["path"] + "|" + row["heading"] for row in questions}) >= 60
    for rows in (same, different):
        assert sum(row["length"] == "short" for row in rows) >= 15
        assert sum(row["length"] == "long" for row in rows) >= 10
        assert sum(row["multi_gold"] for row in rows) >= 15
        assert sum(len(row["gold_ids"]) == 2 for row in rows) >= 8
    source_by_id = {row["id"]: row for row in source}
    for row in questions:
        expected = source_by_id[row["id"]]
        assert row["question"] == expected["question"]
        assert row["source_heading"] == expected["heading"]
        assert row["heading"] == expected.get("store_heading", expected["heading"])
        assert row["length"] == (
            "short"
            if len(row["question"].split()) <= 8
            else "long"
            if len(row["question"].split()) >= 18
            else "medium"
        )
        assert row["multi_gold"] is (len(row["gold_ids"]) > 1)


def test_s11_results_cover_the_set_and_record_the_rejection() -> None:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    payload = json.loads(
        (ROOT / "data" / "eval" / "memory" / "paraphrase_arms_100.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["set"]["sha256"] == _sha256(FROZEN)
    assert payload["set"]["store_sha256"] == frozen["store_sha256"]
    assert payload["set"]["questions"] == 100
    assert payload["adopted_arm"] is None
    assert payload["adopted_stage"] == "cached exact matrix"
    assert payload["stage"]["recall_vs_exact"] == 1.0
    assert payload["stage"]["questions_with_all_20"] == 100
    assert set(payload["arms"]) == {"baseline_exact", "baseline", "rerank-tiny10"}
    for arm in payload["arms"].values():
        rows = arm["questions"]
        assert len(rows) == 100
        assert sum(row["split"] == "same_words" for row in rows) == 50
        assert sum(row["split"] == "different_words" for row in rows) == 50
        assert arm["latency_ms"]["count"] == 100
    assert len(payload["rerank_runs"]) == 7
    assert payload["passing_rerank_runs"] == 3
    assert payload["rejection"]["arm"] == "rerank-tiny10"
    assert "p95" in payload["rejection"]["latency"]


def test_every_gold_id_in_the_100_set_is_active_and_bge_backed() -> None:
    payload = json.loads(FROZEN.read_text(encoding="utf-8"))
    connection = sqlite3.connect(f"file:{STORE.as_posix()}?mode=ro", uri=True)
    try:
        for question in payload["questions"]:
            gold = question["gold_ids"]
            placeholders = ",".join("?" for _ in gold)
            rows = connection.execute(
                f"SELECT id, status, tombstoned FROM memory_record "
                f"WHERE id IN ({placeholders})",
                gold,
            ).fetchall()
            assert len(rows) == len(gold)
            for record_id, status, tombstoned in rows:
                assert record_id in gold
                assert status in ("active", "disputed")
                assert tombstoned == 0
                vector = connection.execute(
                    "SELECT 1 FROM vector_entry WHERE model = ? AND record_id = ?",
                    (BGE, record_id),
                ).fetchone()
                assert vector is not None
    finally:
        connection.close()
