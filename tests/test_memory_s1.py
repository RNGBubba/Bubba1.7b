"""Tests for the S1 real-embedder path. They need the S1 venv (onnxruntime).

The model is cached on E:. If FastEmbed or the model is absent, these tests
skip instead of downloading during a test run.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastembed")

from bubba.evaluation.memory_eval import (  # noqa: E402
    DEFAULT_QUESTIONS,
    EvalConfig,
    load_questions,
    open_readonly,
    snapshot_store,
)
from bubba.evaluation.memory_s1 import (  # noqa: E402
    BgeEmbedder,
    active_record_ids,
    build_bge_index,
    check_legacy,
    evaluate_s1,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("E:/BubbaAIv2-cache/fastembed")


@pytest.fixture(scope="module")
def config() -> EvalConfig:
    loaded = EvalConfig.from_file(ROOT / "configs" / "memory-eval.json")
    if not loaded.store_db.is_file():
        pytest.skip(f"the S1 store is not on this machine: {loaded.store_db}")
    if not CACHE.is_dir():
        pytest.skip(f"the S1 model cache is not on this machine: {CACHE}")
    return loaded


def test_s1_uses_the_live_bge_class_not_a_second_copy() -> None:
    from bubba.cognition.memory.embeddings import BgeEmbedder as LiveBgeEmbedder

    assert BgeEmbedder is LiveBgeEmbedder


def test_bge_embedder_is_384_and_normalized(config: EvalConfig) -> None:
    embedder = BgeEmbedder(CACHE, threads=2)
    matrix = embedder.embed(["the memory store", "SQLite with WAL and FTS5"])
    assert matrix.shape == (2, 384)
    norms = np.linalg.norm(matrix, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert embedder.embed(["one query"]).shape == (1, 384)
    assert embedder.checkpoint == "Qdrant/bge-small-en-v1.5-onnx-Q"
    for name in (
        "FASTEMBED_CACHE_PATH",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TMP",
        "TEMP",
        "TMPDIR",
    ):
        assert Path(os.environ[name]).drive.upper() in {"E:", "F:"}


def test_bge_index_covers_the_173_active_records(config: EvalConfig) -> None:
    snapshot, _provenance = snapshot_store(config)
    connection = open_readonly(snapshot / "memory.sqlite3")
    try:
        ids = active_record_ids(connection)
        assert len(ids) == 173
        index, count = build_bge_index(connection, BgeEmbedder(CACHE, threads=2))
        assert count == 173
        assert len(index.record_ids) == 173
        query = np.ones(384, dtype=np.float32) / np.sqrt(384)
        hits = index.search(query, limit=20)
        assert len(hits) == 20
        assert all(record_id.startswith("rec_") for record_id, _score in hits)
    finally:
        connection.close()
        shutil.rmtree(snapshot, ignore_errors=True)


def test_evaluator_returns_three_arms(config: EvalConfig, monkeypatch) -> None:
    questions = [
        question for question in load_questions(DEFAULT_QUESTIONS) if not question.state_key
    ][:4]

    class FakeBge:
        name = "bge-small-en-v1.5"
        dim = 384
        resolved_model = "fake/bge"
        checkpoint = "fake"

        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def embed(self, texts):
            return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384)

    monkeypatch.setattr("bubba.evaluation.memory_s1.BgeEmbedder", FakeBge)
    result = evaluate_s1(config, questions, cache_dir=CACHE, s0_path=None, threads=2)
    assert set(result["arms"]) == {"s0", "safe_hash", "safe_bge"}
    assert result["arms"]["s0"] is None
    assert result["arms"]["safe_hash"]["records"]["questions"] == 4
    assert result["arms"]["safe_bge"]["records"]["questions"] == 4
    for name in ("safe_hash", "safe_bge"):
        arm = result["arms"][name]
        assert arm["failed_at_20"] == 0
        assert arm["recall_at_20"] == 1.0
        assert arm["strict_all_at_20"] == 1.0
        assert arm["mrr_at_20"] > 0.0
    assert result["embedder"]["document_count"] == 173
    assert result["embedder"]["checkpoint"] == "fake"
    assert result["legacy_check"] is None


def test_legacy_check_detects_metric_question_and_key_drift() -> None:
    base = {
        "questions": [{"id": "q1"}, {"id": "q2"}],
        "recall_at_5": 0.5,
        "recall_at_20": 0.5,
        "strict_all_at_20": 0.5,
        "mrr_at_20": 0.5,
        "failed_at_20": 1,
    }
    provenance = {"snapshot_sha256": "abc"}
    s0 = {**base, "source": {"snapshot_sha256": "abc"}}
    legacy = {**base}
    check = check_legacy(legacy, s0, provenance)
    assert check["matches_s0"] is True
    assert check["same_questions"] is True
    assert check["same_snapshot"] is True
    assert check["diff"] == {key: 0.0 for key in check["diff"]}

    assert check_legacy({**legacy, "recall_at_5": 0.6}, s0, provenance)["matches_s0"] is False
    missing = {key: value for key, value in s0.items() if key != "mrr_at_20"}
    drift = check_legacy(legacy, missing, provenance)
    assert drift["matches_s0"] is False
    assert drift["diff"]["mrr_at_20"] is None
    other = {**s0, "questions": [{"id": "q1"}, {"id": "q3"}]}
    assert check_legacy(legacy, other, provenance)["same_questions"] is False
    assert check_legacy(legacy, s0, {"snapshot_sha256": "def"})["same_snapshot"] is False
