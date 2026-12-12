"""Tests for S2: the 51 active hash-only re-embed, the 40-paraphrase screen and the reranker.

The real-model tests skip when the cached model is absent; they never download.
The snapshot read is the same read-only path as S0/S1. No test writes the store.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip("fastembed")

from bubba.evaluation.memory_eval import (  # noqa: E402
    DEFAULT_QUESTIONS,
    EvalConfig,
    EvalQuestion,
    build_retriever,
    load_question_file,
    load_questions,
    open_readonly,
    run_questions,
    snapshot_store,
)
from bubba.evaluation.memory_s2 import (  # noqa: E402
    PARAPHRASE_QUESTIONS,
    CrossEncoderReranker,
    build_bge_index_all,
    evaluate_s2,
    keyword_only_survival,
    lexical_hit_survival,
    old_only_ids,
    reranker_survival,
    run_reranked,
    text_availability,
    validate_paraphrase,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("E:/BubbaAIv2-cache/fastembed")
RERANK_CACHE = Path("E:/BubbaAIv2-cache/rerank")


@pytest.fixture(scope="module")
def config() -> EvalConfig:
    loaded = EvalConfig.from_file(ROOT / "configs" / "memory-eval.json")
    if not loaded.store_db.is_file():
        pytest.skip(f"the store is not on this machine: {loaded.store_db}")
    if not CACHE.is_dir():
        pytest.skip(f"the BGE cache is not on this machine: {CACHE}")
    return loaded


@pytest.fixture(scope="module")
def live_snapshot(config: EvalConfig):
    snapshot, _provenance = snapshot_store(config)
    connection = open_readonly(snapshot / "memory.sqlite3")
    try:
        yield connection
    finally:
        connection.close()
        shutil.rmtree(snapshot, ignore_errors=True)


def test_paraphrase_set_is_40_old_only_and_has_no_shared_content(live_snapshot) -> None:
    questions = load_question_file(PARAPHRASE_QUESTIONS, minimum=1, maximum=80)
    report = validate_paraphrase(questions, live_snapshot)
    assert report["ok"], report["errors"][:10]
    assert report["count"] == 40
    assert report["labels"]["count"] == 40
    assert report["screen"]["old_only_count"] == 51
    assert report["screen"]["distinct_targets"] == 40
    assert len(set(report["screen"]["targets"])) == 40
    assert report["screen"]["ok"] is True
    assert report["screen"]["errors"] == []


@pytest.fixture(scope="module")
def bge_224(config: EvalConfig, live_snapshot):
    from bubba.evaluation.memory_s1 import BgeEmbedder

    embedder = BgeEmbedder(CACHE, threads=2)
    index, count, ids = build_bge_index_all(live_snapshot, embedder)
    return embedder, index, count, ids


def test_bge_all_covers_224_records_and_closes_sem_038(
    config: EvalConfig, live_snapshot, bge_224
) -> None:
    old = old_only_ids(live_snapshot)
    assert len(old) == 51
    availability = text_availability(live_snapshot)
    assert availability == {"old_only": 51, "with_text": 51, "without_text": 0}
    embedder, index, count, ids = bge_224
    assert count == 224
    assert len(index.record_ids) == 224
    assert set(old) <= set(ids)
    retriever, _ = build_retriever(config, live_snapshot, embedder=embedder, vector_index=index)
    question = next(
        item for item in load_questions(DEFAULT_QUESTIONS) if item.id == "S0-SEM-038"
    )
    arm = run_questions([question], retriever, live_snapshot, fusion="safe")
    assert arm["failed_at_20"] == 0
    assert arm["recall_at_20"] == 1.0
    assert arm["channels"]["vector_only_recall_at_20"] == 1.0
    row = arm["questions"][0]
    assert row["hit_at_20"] is True
    assert row["vector_hit_at_20"] is True
    assert "rec_f7166163eaecae36" in row["ranked"][:20]


def test_paraphrase_split_is_pinned_on_the_real_224_index(
    config: EvalConfig, live_snapshot, bge_224
) -> None:
    embedder, index, count, ids = bge_224
    assert count == 224
    retriever, _ = build_retriever(config, live_snapshot, embedder=embedder, vector_index=index)
    questions = load_question_file(PARAPHRASE_QUESTIONS, minimum=1, maximum=80)
    arm = run_questions(questions, retriever, live_snapshot, fusion="safe")
    assert arm["records"]["questions"] == 40
    assert arm["recall_at_5"] == 0.275
    assert arm["recall_at_20"] == 0.375
    assert arm["mrr_at_20"] == 0.2386
    channels = arm["channels"]
    assert channels["lexical_only_recall_at_20"] == 0.15
    assert channels["vector_only_recall_at_20"] == 0.775
    assert channels["vector_only_mrr_at_20"] == 0.3326
    assert round(channels["vector_only_recall_at_20"] - arm["recall_at_20"], 4) == 0.4
    keyword = keyword_only_survival(arm)
    assert keyword["ok"] is True
    assert keyword["lost"] == 0
    lexical = lexical_hit_survival(arm)
    assert lexical["lost"] == 3
    assert lexical["ids"] == ["P2-023", "P2-025", "P2-028"]


def test_conditional_split_is_pinned_on_the_real_224_index(
    config: EvalConfig, live_snapshot, bge_224
) -> None:
    embedder, index, count, ids = bge_224
    assert count == 224
    retriever, _ = build_retriever(config, live_snapshot, embedder=embedder, vector_index=index)
    store = [q for q in load_questions(DEFAULT_QUESTIONS) if not q.state_key]
    paraphrase = load_question_file(PARAPHRASE_QUESTIONS, minimum=1, maximum=80)
    store_cond = run_questions(store, retriever, live_snapshot, fusion="conditional")
    para_cond = run_questions(paraphrase, retriever, live_snapshot, fusion="conditional")
    store_conf = [retriever.conditional_confidence(q.question) for q in store]
    para_conf = [retriever.conditional_confidence(q.question) for q in paraphrase]
    assert [sum(item["confident"] for item in store_conf), sum(not item["confident"] for item in store_conf)] == [141, 0]
    assert [sum(item["confident"] for item in para_conf), sum(not item["confident"] for item in para_conf)] == [9, 31]
    assert min(item["coverage"] for item in store_conf) == 0.166667
    assert min(item["coverage"] for item in para_conf) == 0.0
    assert store_cond["recall_at_5"] == 0.9929
    assert store_cond["recall_at_20"] == 1.0
    assert store_cond["mrr_at_20"] == 0.8889
    assert para_cond["recall_at_5"] == 0.375
    assert para_cond["recall_at_20"] == 0.7
    assert para_cond["mrr_at_20"] == 0.3123
    assert keyword_only_survival(store_cond)["ok"] is True
    assert keyword_only_survival(para_cond)["ok"] is False
    for row in store_cond["questions"] + para_cond["questions"]:
        assert set(row["vector_ranked"][:20]) <= set(row["ranked"])
        assert set(row["lexical_ranked"][:20]) <= set(row["ranked"])


class _FakeHit:
    def __init__(self, record_id: str, content: str) -> None:
        self.record_id = record_id
        self.content = content


class _FakeRetriever:
    def __init__(self, count: int = 20) -> None:
        self.count = count

    def search(self, query: str, limit: int = 20, **_kwargs):
        return [
            _FakeHit(f"r{index}", f"passage number {index}")
            for index in range(min(self.count, limit))
        ]


class _FakeReranker:
    def rerank(self, query: str, documents):
        return [1.0 / (index + 1) for index in range(len(list(documents)))]


def test_reranker_reorders_without_dropping_any_top20_id() -> None:
    question = EvalQuestion(
        "q-rerank",
        "semantic",
        "lookup",
        "a question",
        "r5",
        ["r5"],
        ["r5"],
    )
    result = run_reranked([question], _FakeRetriever(20), _FakeReranker())
    row = result["questions"][0]
    assert len(row["ranked"]) == 20
    assert set(row["ranked"]) == set(row["fused_top_20"])
    assert row["dropped_top_20"] == []
    assert result["top_20_ids_kept"] == 20
    assert result["top_20_ids_dropped"] == 0
    assert row["first_relevant_rank"] == 6
    assert result["recall_at_5"] == 0.0
    assert result["recall_at_20"] == 1.0
    assert result["strict_all_at_20"] == 1.0
    assert result["failed_at_20"] == 0
    assert result["latency_ms"]["count"] == 1


def test_real_reranker_scores_sqlite_above_a_greeting() -> None:
    if not RERANK_CACHE.is_dir():
        pytest.skip(f"the reranker cache is not on this machine: {RERANK_CACHE}")
    reranker = CrossEncoderReranker(RERANK_CACHE, threads=2)
    scores = reranker.rerank(
        "Which storage engine and search feature hold the memory?",
        ["SQLite with WAL and FTS5.", "A chat greeting."],
    )
    assert len(scores) == 2
    assert scores[0] > scores[1]
    assert reranker.model_name == "Xenova/ms-marco-MiniLM-L-6-v2"
    assert reranker.license == "apache-2.0"
    for name in ("FASTEMBED_CACHE_PATH", "HF_HOME", "TMP", "TEMP"):
        assert Path(os.environ[name]).drive.upper() in {"E:", "F:"}


def _fake_evaluator_setup(monkeypatch) -> None:
    import numpy as np

    from bubba.evaluation import memory_s2

    monkeypatch.setenv("FASTEMBED_CACHE_PATH", "E:/fake/bge")

    class FakeBge:
        name = "bge-small-en-v1.5"
        dim = 384
        resolved_model = "fake/bge"
        checkpoint = "fake"

        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def embed(self, texts):
            return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384)

    class FakeReranker:
        model_name = "fake/reranker"
        license = "apache-2.0"
        size_gb = 0.0
        resolved_model = "fake/reranker"

        def __init__(self, *_args, **_kwargs) -> None:
            os.environ["FASTEMBED_CACHE_PATH"] = "E:/fake/rerank"

        def rerank(self, query, documents):
            return [1.0 / (index + 1) for index in range(len(list(documents)))]

    monkeypatch.setattr(memory_s2, "BgeEmbedder", FakeBge)
    monkeypatch.setattr(memory_s2, "CrossEncoderReranker", FakeReranker)


def test_evaluator_returns_separate_store_and_paraphrase_arms(config: EvalConfig, monkeypatch) -> None:
    _fake_evaluator_setup(monkeypatch)
    store_questions = [
        question for question in load_questions(DEFAULT_QUESTIONS) if not question.state_key
    ][:4]
    paraphrase = load_question_file(PARAPHRASE_QUESTIONS, minimum=1, maximum=80)[:2]
    result = evaluate_s2(
        config,
        store_questions,
        paraphrase,
        cache_dir=CACHE,
        rerank_cache_dir=RERANK_CACHE,
        s0_path=None,
        s1_path=None,
        threads=2,
    )
    assert result["question_sets"]["store_word"]["count"] == 4
    assert result["question_sets"]["paraphrase"]["count"] == 2
    for name in ("safe_hash", "safe_bge_173", "safe_bge_224", "safe_bge_224_rerank"):
        assert result["store_word"][name]["records"]["questions"] == 4
    for name in ("safe_hash", "safe_bge_224", "safe_bge_224_rerank"):
        assert result["paraphrase"][name]["records"]["questions"] == 2
    for arm in (result["store_word"]["safe_hash"], result["store_word"]["safe_bge_224"]):
        assert "lexical_only_mrr_at_20" in arm["channels"]
        assert "vector_only_mrr_at_20" in arm["channels"]
        assert "vector_only_strict_all_at_20" in arm["channels"]
    assert result["embedder"]["env"]["FASTEMBED_CACHE_PATH"] == "E:/fake/bge"
    assert result["reranker"]["env"]["FASTEMBED_CACHE_PATH"] == "E:/fake/rerank"
    reembed = result["store_word"]["reembed"]
    assert reembed["old_only"] == 51
    assert reembed["old_only_reembedded"] == 51
    assert reembed["indexed"] == 224
    assert result["store_word"]["s1_check"] is None
    assert result["store_word"]["legacy_check"] is None
    assert result["decision"]["reason"]


def test_survival_checks_distinguish_keyword_only_from_dual_hits() -> None:
    base = {
        "questions": [
            {
                "id": "keyword",
                "kind": "record",
                "lexical_ranked": ["a"],
                "vector_ranked": [],
                "ranked": ["a"],
                "lexical_hit_at_20": True,
                "hit_at_20": True,
            },
            {
                "id": "dual",
                "kind": "record",
                "lexical_ranked": ["b"],
                "vector_ranked": ["b"],
                "ranked": [],
                "lexical_hit_at_20": True,
                "hit_at_20": False,
            },
            {
                "id": "lost-keyword",
                "kind": "record",
                "lexical_ranked": ["c"],
                "vector_ranked": [],
                "ranked": [],
                "lexical_hit_at_20": True,
                "hit_at_20": False,
            },
            {
                "id": "rerank-lost",
                "kind": "record",
                "lexical_ranked": [],
                "vector_ranked": [],
                "ranked": ["d"],
                "lexical_hit_at_20": False,
                "hit_at_20": True,
            },
        ]
    }
    keyword_only = keyword_only_survival(base)
    assert keyword_only["ok"] is False
    assert keyword_only["ids"] == ["c"]
    lexical = lexical_hit_survival(base)
    assert lexical["ok"] is False
    assert lexical["ids"] == ["dual", "lost-keyword"]
    reranked = {
        "questions": [
            {"id": "keyword", "hit_at_20": True},
            {"id": "dual", "hit_at_20": False},
            {"id": "lost-keyword", "hit_at_20": False},
            {"id": "rerank-lost", "hit_at_20": False},
        ]
    }
    survival = reranker_survival(base, reranked)
    assert survival["ok"] is False
    assert survival["ids"] == ["rerank-lost"]
