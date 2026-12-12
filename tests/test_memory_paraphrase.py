"""The frozen paraphrase set is complete and still points at the same store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data" / "eval" / "memory" / "real_questions_frozen_2026-12-12.json"
STORE = ROOT / "real-store" / "store" / "memory.sqlite3"
BGE = "bge-small-en-v1.5"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_frozen_paraphrase_set_names_the_store_and_has_both_halves() -> None:
    payload = json.loads(FROZEN.read_text(encoding="utf-8"))
    questions = payload["questions"]
    assert payload["frozen_on"] == "2026-12-12"
    assert payload["chunk_chars"] == 256
    assert payload["chunk_overlap"] == 32
    assert payload["store"] == str(STORE)
    assert payload["store_sha256"] == _sha256(STORE)
    assert payload["store"] == str(STORE)
    assert len(questions) == 40
    assert len({row["id"] for row in questions}) == 40
    assert sum(row["split"] == "same_words" for row in questions) == 20
    assert sum(row["split"] == "different_words" for row in questions) == 20
    source = json.loads(
        (ROOT / "data" / "eval" / "memory" / "real_questions.json").read_text(
            encoding="utf-8"
        )
    )["questions"]
    source_by_id = {row["id"]: row for row in source}
    for row in questions:
        assert row["source_heading"] == source_by_id[row["id"]]["heading"]
        assert row["heading"] == source_by_id[row["id"]].get(
            "store_heading", source_by_id[row["id"]]["heading"]
        )


def test_arm_results_cover_the_frozen_set_and_every_rejection() -> None:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    arms = json.loads(
        (ROOT / "data" / "eval" / "memory" / "paraphrase_arms.json").read_text(
            encoding="utf-8"
        )
    )
    assert arms["frozen"]["sha256"] == _sha256(FROZEN)
    assert arms["frozen"]["store_sha256"] == frozen["store_sha256"]
    assert arms["adopted"] is None
    expected = {
        "baseline",
        "bge-instruction",
        "bge-union",
        "safe",
        "conditional",
        "weighted",
        "score-fusion",
        "stem",
        "synonym",
        "prf",
        "rerank",
        "rerank10",
        "rerank-tiny",
        "rerank-tiny10",
    }
    assert set(arms["arms"]) == expected
    for name, arm in arms["arms"].items():
        rows = arm["questions"]
        assert len(rows) == 40
        assert sum(row["split"] == "same_words" for row in rows) == 20
        assert sum(row["split"] == "different_words" for row in rows) == 20
        assert arm["latency_ms"]["count"] == 40
        assert "median" in arm["latency_ms"] and "p95" in arm["latency_ms"]
        if name != "baseline":
            assert arms["rejections"][name]


def test_every_frozen_gold_id_is_an_active_bge_record() -> None:
    payload = json.loads(FROZEN.read_text(encoding="utf-8"))
    connection = sqlite3.connect(f"file:{STORE.as_posix()}?mode=ro", uri=True)
    try:
        for question in payload["questions"]:
            gold = question["gold_ids"]
            assert gold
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
