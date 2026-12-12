from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bubba.cognition.memory.retrieval import Retriever
from bubba.evaluation.memory_eval import EvalQuestion, run_questions
from bubba.evaluation.memory_s3 import (
    _ranked_lists,
    adoption_decision,
    evaluate_s3,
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


def test_evaluate_s3_reports_the_adopted_arm_from_arm_results(
    monkeypatch: pytest.MonkeyPatch, e_temp: Path
) -> None:
    """Report wiring: the result must carry the arm the decision adopted.

    The behavioural test is the real ``Retriever``/``run_questions`` case below.
    """

    from bubba.evaluation import memory_s3

    class Snapshot:
        def __enter__(self):
            return object(), {"snapshot_sha256": "fake"}

        def __exit__(self, *_exc):
            return False

    class FakeRetriever:
        def conditional_confidence(self, _query):
            return {"confident": True, "coverage": 1.0}

    class FakeBge:
        name = "bge-small-en-v1.5"
        dim = 384

    monkeypatch.setattr(memory_s3, "snapshot_connection", lambda _config: Snapshot())
    monkeypatch.setattr(memory_s3, "validate_questions", lambda questions, _c: {"ok": True, "count": len(questions)})
    monkeypatch.setattr(memory_s3, "validate_paraphrase", lambda questions, _c: {"ok": True, "count": len(questions)})
    monkeypatch.setattr(memory_s3, "BgeEmbedder", lambda *_a, **_k: FakeBge())
    monkeypatch.setattr(memory_s3, "build_bge_index_all", lambda _c, _e: (object(), 1, ["gold"]))
    monkeypatch.setattr(memory_s3, "build_retriever", lambda *_a, **_k: (FakeRetriever(), object()))
    seen: list[str] = []

    def fake_run(_questions, _retriever, _connection, fusion):
        seen.append(fusion)
        values = {
            "safe": (0.99, 1.0, 0.90),
            "conditional": (0.99, 1.0, 0.90),
            "vector_first": (0.99, 1.0, 0.90),
        }
        r5, r20, mrr = values[fusion]
        if fusion == "vector_first":
            r20 = 1.0
        return {"recall_at_5": r5, "recall_at_20": r20, "mrr_at_20": mrr, "questions": []}

    # Make the paraphrase arm favor vector-first while the store arm ties.
    def fake_para_run(_questions, _retriever, _connection, fusion):
        seen.append(f"para:{fusion}")
        if fusion == "safe":
            return {"recall_at_5": 0.35, "recall_at_20": 0.40, "mrr_at_20": 0.30, "questions": []}
        if fusion == "conditional":
            return {"recall_at_5": 0.35, "recall_at_20": 0.40, "mrr_at_20": 0.30, "questions": []}
        return {"recall_at_5": 0.40, "recall_at_20": 0.65, "mrr_at_20": 0.35, "questions": []}

    calls = 0

    def dispatch(_questions, _retriever, _connection, fusion):
        nonlocal calls
        calls += 1
        # Order: store safe/cond/vf, paraphrase safe/cond/vf, then the hash
        # store safe/cond and hash paraphrase safe/cond.
        if calls in (1, 2, 3, 7, 8):
            return fake_run(_questions, _retriever, _connection, fusion)
        return fake_para_run(_questions, _retriever, _connection, fusion)

    monkeypatch.setattr(memory_s3, "run_questions", dispatch)
    monkeypatch.setattr(memory_s3, "run_expansion", lambda *_a, **_k: {})
    monkeypatch.setattr(memory_s3, "keyword_only_survival", lambda *_a, **_k: {"ok": True})
    monkeypatch.setattr(memory_s3, "union_survival", lambda *_a, **_k: {"ok": True})
    question = EvalQuestion("q", "semantic", "lookup", "q", "gold", ["gold"], ["gold"])
    from bubba.evaluation.memory_eval import EvalConfig

    result = evaluate_s3(
        EvalConfig(e_temp / "db", e_temp / "vectors", e_temp),
        [question],
        [question],
        cache_dir=e_temp,
    )
    assert result["decision"]["adopted_arm"] == "vector_first"
    assert result["decision"]["vector_first"]["adopt"] is True
    assert "vector_first" in seen


def test_evaluate_s3_runs_vector_first_retrieval_end_to_end(
    monkeypatch: pytest.MonkeyPatch, e_temp: Path
) -> None:
    """Exercise the real Retriever and run_questions, not a fake ranking."""

    from bubba.evaluation import memory_s3
    from bubba.evaluation.memory_eval import EvalConfig

    store_question = EvalQuestion(
        "store", "semantic", "lookup", "where is the store", "answer", ["s_gold"], ["s_gold"]
    )
    para_question = EvalQuestion(
        "para", "semantic", "lookup", "para alpha beta", "answer", ["p_gold"], ["p_gold"]
    )
    lexical = {
        "store": ["s_gold"],
        "where is the store": ["s_gold"],
        "para alpha beta": [f"lex_{index}" for index in range(1, 21)],
    }
    vector = {
        "store": ["s_gold"],
        "where is the store": ["s_gold"],
        "para alpha beta": ["p_gold"] + [f"vec_{index}" for index in range(1, 20)],
    }

    class LexicalChannel:
        def search(self, query, limit=20, kinds=None):
            return [(record_id, 1.0) for record_id in lexical.get(query, [])][:limit]

    class VectorChannel:
        def search(self, vector_value, limit=20):
            query = "store" if vector_value[0] >= vector_value[1] else "para alpha beta"
            return [(record_id, 1.0) for record_id in vector.get(query, [])][:limit]

    class Embedder:
        name = "fake-384"
        dim = 2

        def embed(self, texts):
            result = []
            for text in texts:
                if str(text).startswith("para"):
                    result.append([0.0, 1.0])
                elif str(text).startswith("where"):
                    result.append([1.0, 0.0])
                else:
                    result.append([0.0, 0.0])
            return np.array(result, dtype=np.float32)

    def record(record_id: str, content: str = "alpha beta") -> dict:
        return {
            "id": record_id,
            "kind": "semantic",
            "content": content,
            "summary": None,
            "confidence": 0.5,
            "importance": 0.0,
            "status": "active",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
            "tags": [],
            "sources": [],
            "tombstoned": 0,
        }

    records = {
        record_id: record(record_id, "para alpha beta" if record_id != "s_gold" else "store")
        for record_id in set(
            ["s_gold", "p_gold"] + [f"lex_{index}" for index in range(1, 21)] + [f"vec_{index}" for index in range(1, 20)]
        )
    }

    class FakeRecords:
        con = None

        def get_many(self, ids):
            return {record_id: records[record_id] for record_id in ids if record_id in records}

    retriever = Retriever(
        SimpleNamespace(store=Path(".")),
        FakeRecords(),
        LexicalChannel(),
        Embedder(),
        None,
        vector_index=VectorChannel(),
    )

    class Snapshot:
        def __enter__(self):
            return object(), {"snapshot_sha256": "fake"}

        def __exit__(self, *_exc):
            return False

    class FakeBge:
        name = "fake-384"
        dim = 2

    monkeypatch.setattr(memory_s3, "snapshot_connection", lambda _config: Snapshot())
    monkeypatch.setattr(memory_s3, "validate_questions", lambda questions, _c: {"ok": True, "count": len(questions)})
    monkeypatch.setattr(memory_s3, "validate_paraphrase", lambda questions, _c: {"ok": True, "count": len(questions)})
    monkeypatch.setattr(memory_s3, "BgeEmbedder", lambda *_a, **_k: FakeBge())
    monkeypatch.setattr(memory_s3, "build_bge_index_all", lambda _c, _e: (object(), 1, ["s_gold"]))
    monkeypatch.setattr(memory_s3, "build_retriever", lambda *_a, **_k: (retriever, object()))
    monkeypatch.setattr(memory_s3, "run_expansion", lambda *_a, **_k: {})
    monkeypatch.setattr(memory_s3, "keyword_only_survival", lambda *_a, **_k: {"ok": True})
    monkeypatch.setattr(memory_s3, "union_survival", lambda *_a, **_k: {"ok": True})

    result = evaluate_s3(
        EvalConfig(e_temp / "db", e_temp / "vectors", e_temp),
        [store_question],
        [para_question],
        cache_dir=e_temp,
    )
    assert result["decision"]["adopted_arm"] == "vector_first"
    assert result["paraphrase"]["safe"]["recall_at_20"] == 0.0
    assert result["paraphrase"]["conditional"]["recall_at_20"] == 0.0
    assert result["paraphrase"]["vector_first"]["recall_at_20"] == 1.0
    assert result["paraphrase"]["vector_first"]["questions"][0]["ranked"][0] == "p_gold"


def test_ranked_lists_keeps_strict_at_5_and_at_20_separate() -> None:
    question = EvalQuestion(
        "q", "semantic", "multi_hop", "q", "a", ["a", "b"], ["a", "b"]
    )
    result = _ranked_lists([question], [["a", "x", "x", "x", "x", "b"]])
    assert result["strict_all_at_5"] == 0.0
    assert result["strict_all_at_20"] == 1.0
