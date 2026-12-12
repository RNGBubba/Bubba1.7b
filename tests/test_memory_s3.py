from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from bubba.evaluation.memory_eval import EvalQuestion
from bubba.evaluation.memory_s3 import (
    _ranked_lists,
    adoption_decision,
    persist_bge_vectors,
    run_expansion,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def e_temp() -> Path:
    path = ROOT / ".cache" / "s3-test-temp"
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def test_persist_bge_vectors_writes_rows_and_shard(e_temp: Path) -> None:
    connection = sqlite3.connect(e_temp / "memory.sqlite3")
    connection.execute(
        "CREATE TABLE vector_entry(model TEXT NOT NULL, record_id TEXT NOT NULL, "
        "content_hash TEXT NOT NULL, dim INTEGER NOT NULL, row INTEGER NOT NULL, "
        "created_at TEXT NOT NULL, PRIMARY KEY(model, record_id))"
    )
    records = [("r1", "alpha"), ("r2", "beta")]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    result = persist_bge_vectors(
        connection, e_temp, records, vectors, model="test-bge", dim=2
    )
    connection.commit()
    assert result["rows"] == 2
    assert result["live"] == 2
    assert result["bytes"] == 16
    assert (e_temp / "vectors" / "test-bge" / "vectors.f32").is_file()
    assert (
        connection.execute(
            "SELECT COUNT(*) FROM vector_entry WHERE model='test-bge'"
        ).fetchone()[0]
        == 2
    )
    connection.close()


def test_expansion_keeps_original_top20_hit() -> None:
    question = EvalQuestion(
        "q", "semantic", "lookup", "what is alpha", "r20", ["r20"], ["r20"]
    )
    ranking = [f"r{index}" for index in range(1, 21)]

    class Embedder:
        def embed(self, texts):
            return np.zeros((len(texts), 2), dtype=np.float32)

    class VectorIndex:
        def search(self, _vector, limit=20):
            return [(record_id, 1.0) for record_id in ranking][:limit]

    class Records:
        def get_many(self, ids):
            return {
                record_id: {"content": f"alpha beta unique{index}"}
                for index, record_id in enumerate(ids, start=1)
            }

    class Retriever:
        vector_index = VectorIndex()
        records = Records()

    result = run_expansion([question], Retriever(), Embedder())
    assert result["baseline"]["recall_at_20"] == 1.0
    assert result["expanded"]["recall_at_20"] == 1.0
    assert "r20" in result["expanded"]["questions"][0]["ranked"]
    assert result["wall_ms"]["expanded"]["count"] == 1


def test_expansion_can_lift_a_late_hit_with_variant_terms() -> None:
    question = EvalQuestion(
        "q", "semantic", "lookup", "what is alpha", "r25", ["r25"], ["r25"]
    )
    original = [f"r{index}" for index in range(1, 26)]
    lifted = ["r25"] + [f"r{index}" for index in range(1, 25)]

    class Embedder:
        def embed(self, texts):
            return np.array(
                [[1.0 if "apple" in text else 0.0, 0.0] for text in texts],
                dtype=np.float32,
            )

    class VectorIndex:
        def search(self, vector, limit=20):
            ranking = lifted if vector[0] > 0.5 else original
            return [(record_id, 1.0) for record_id in ranking][:limit]

    class Records:
        def get_many(self, ids):
            return {record_id: {"content": "apple pear"} for record_id in ids}

    class Retriever:
        vector_index = VectorIndex()
        records = Records()

    result = run_expansion([question], Retriever(), Embedder())
    assert result["baseline"]["recall_at_20"] == 0.0
    assert result["expanded"]["recall_at_20"] == 1.0
    assert "r25" in result["expanded"]["questions"][0]["ranked"]
    assert len(result["questions"][0]["variants"]) >= 2


def test_adoption_decision_thresholds() -> None:
    def arm(r5: float, r20: float) -> dict:
        return {"recall_at_5": r5, "recall_at_20": r20}

    store_safe = arm(0.9929, 1.0)
    store_at_gate = arm(0.9929, 1.0)
    para_safe = arm(0.275, 0.35)
    assert adoption_decision(
        store_safe, store_at_gate, para_safe, arm(0.375, 0.40)
    )["adopt"] is True
    assert adoption_decision(
        store_safe, store_at_gate, para_safe, arm(0.375, 0.3999)
    )["adopt"] is False
    assert adoption_decision(
        store_safe, arm(0.9899, 1.0), para_safe, arm(0.375, 0.40)
    )["adopt"] is False
    assert adoption_decision(
        store_safe, arm(0.99, 0.9999), para_safe, arm(0.375, 0.40)
    )["adopt"] is False


def test_ranked_lists_keeps_strict_at_5_and_at_20_separate() -> None:
    question = EvalQuestion(
        "q", "semantic", "multi_hop", "q", "a", ["a", "b"], ["a", "b"]
    )
    result = _ranked_lists([question], [["a", "x", "x", "x", "x", "b"]])
    assert result["strict_all_at_5"] == 0.0
    assert result["strict_all_at_20"] == 1.0
