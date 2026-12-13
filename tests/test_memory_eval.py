"""Tests for the S0 memory evaluation.

These tests read the real store through a temporary snapshot on E:. They never
write to `E:\\BubbaAI` and they never use `tmp_path`, so the run stays on E:.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

import pytest

from bubba.evaluation.memory_eval import (
    DEFAULT_CONFIG,
    DEFAULT_QUESTIONS,
    EvalConfig,
    EvalQuestion,
    ReadOnlyVectorIndex,
    first_relevant_rank,
    hit_at_k,
    latency_stats,
    load_questions,
    open_readonly,
    run_questions,
    snapshot_store,
    state_value,
    strict_at_k,
    validate_questions,
)
from bubba.cognition.memory.embeddings import HashingEmbedder, VectorIndex


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config() -> EvalConfig:
    loaded = EvalConfig.from_file(ROOT / "configs" / "memory-eval.json")
    if not loaded.store_db.is_file():
        pytest.skip(f"the S0 store is not on this machine: {loaded.store_db}")
    return loaded


@pytest.fixture(scope="module")
def live_snapshot(config: EvalConfig):
    snapshot, provenance = snapshot_store(config)
    connection = open_readonly(snapshot / "memory.sqlite3")
    try:
        yield connection, provenance, snapshot
    finally:
        connection.close()
        shutil.rmtree(snapshot, ignore_errors=True)


def test_default_paths_are_in_the_project() -> None:
    assert DEFAULT_CONFIG == ROOT / "configs" / "memory-eval.json"
    assert DEFAULT_QUESTIONS == ROOT / "data" / "eval" / "memory" / "questions.jsonl"
    assert DEFAULT_QUESTIONS.is_file()


def test_question_set_has_100_to_150_items_and_all_tiers() -> None:
    questions = load_questions(DEFAULT_QUESTIONS)
    assert 100 <= len(questions) <= 150
    tiers = {question.tier for question in questions}
    assert tiers == {"working", "episodic", "semantic", "procedural"}
    types = {question.type for question in questions}
    assert {"lookup", "multi_hop", "update", "temporal", "state"} <= types
    assert sum(1 for question in questions if question.type == "multi_hop") >= 10
    assert sum(1 for question in questions if question.state_key) >= 6


def test_question_set_has_no_private_code_name() -> None:
    text = DEFAULT_QUESTIONS.read_text(encoding="utf-8").casefold()
    assert "blue heron" not in text
    assert "code name" not in text
    assert "my project" not in text


def test_config_is_private_and_on_e(config: EvalConfig) -> None:
    payload = json.loads((ROOT / "configs" / "memory-eval.json").read_text(encoding="utf-8"))
    assert payload["private"] is True
    assert "private" in payload["note"].casefold()
    assert "store_db" not in payload
    assert payload["eval_only"] is True
    assert Path(payload["snapshot_root"]).drive.upper() in {"E:", "F:"}
    serving = json.loads(
        (ROOT / "configs" / "serving-llamacpp.json").read_text(encoding="utf-8")
    )
    expected = Path(serving["memory_root"]) / "store" / "memory.sqlite3"
    assert config.store_db == expected
    with pytest.raises(ValueError, match="E: or F:"):
        EvalConfig(Path("C:/private/memory.sqlite3"), config.vector_dir, config.snapshot_root).check()
    with pytest.raises(ValueError, match="outside the project"):
        EvalConfig(config.store_db, config.vector_dir, ROOT / ".cache" / "snap").check()


def test_every_label_matches_the_store(live_snapshot) -> None:
    connection, _provenance, _snapshot = live_snapshot
    report = validate_questions(load_questions(DEFAULT_QUESTIONS), connection)
    assert report["ok"], report["errors"][:10]
    assert report["retrieval_questions"] == report["count"] - report["state_questions"]


def test_metrics_are_binary_and_strict() -> None:
    ranked = ["rec_a", "rec_b", "rec_c"]
    assert not hit_at_k(ranked, ["rec_c"], 2)
    assert hit_at_k(ranked, ["rec_c"], 3)
    assert not strict_at_k(ranked, ["rec_b", "rec_c"], 2)
    assert strict_at_k(ranked, ["rec_b", "rec_c"], 3)
    assert first_relevant_rank(ranked, ["rec_c"]) == 3
    assert first_relevant_rank(ranked, ["rec_z"]) is None


def test_latency_percentiles_use_nearest_rank() -> None:
    stats = latency_stats([1.0, 2.0, 3.0, 4.0, 100.0])
    assert stats["count"] == 5
    assert stats["mean"] == 22.0
    assert stats["p50"] == 3.0
    assert stats["p95"] == 100.0
    assert stats["max"] == 100.0


def test_snapshot_does_not_touch_the_source(config: EvalConfig) -> None:
    source = config.store_db
    wal = Path(str(source) + "-wal")
    before = {
        "db": (source.stat().st_size, source.stat().st_mtime_ns),
        "wal": (wal.stat().st_size, wal.stat().st_mtime_ns) if wal.exists() else None,
    }
    snapshot, provenance = snapshot_store(config)
    try:
        after = {
            "db": (source.stat().st_size, source.stat().st_mtime_ns),
            "wal": (wal.stat().st_size, wal.stat().st_mtime_ns) if wal.exists() else None,
        }
        assert before == after
        assert provenance["quick_check"] == "ok"
        assert provenance["tables"]["memory_record"] > 0
        assert not (snapshot / "memory.sqlite3-wal").exists()
        assert not (snapshot / "memory.sqlite3-shm").exists()
    finally:
        shutil.rmtree(snapshot, ignore_errors=True)


def test_connection_is_read_only(live_snapshot) -> None:
    connection, _provenance, _snapshot = live_snapshot
    with pytest.raises(sqlite3.OperationalError):
        connection.execute("INSERT INTO meta(key, value) VALUES ('s0', 'must not write')")


def test_vector_read_path_does_not_write_the_shard(config: EvalConfig, live_snapshot) -> None:
    connection, _provenance, _snapshot = live_snapshot
    embedder = HashingEmbedder()
    shard = config.vector_dir / embedder.name / "vectors.f32"
    before = (shard.stat().st_size, shard.stat().st_mtime_ns)
    index = ReadOnlyVectorIndex(shard, connection, embedder.name, embedder.dim)
    hits = index.search(embedder.embed(["memory store retrieval"])[0], limit=5)
    after = (shard.stat().st_size, shard.stat().st_mtime_ns)
    assert before == after
    assert hits
    assert all(record_id.startswith("rec_") for record_id, _score in hits)


def test_read_only_and_cached_indexes_return_identical_results(
    config: EvalConfig, live_snapshot
) -> None:
    """The read-only opt-out must agree with the normal cached path."""

    connection, _provenance, _snapshot = live_snapshot
    embedder = HashingEmbedder()
    source = config.vector_dir / embedder.name
    if not (source / "vectors.f32").is_file():
        pytest.skip("the hashing shard is not present")
    with tempfile.TemporaryDirectory(prefix="s14-vector-", dir=config.snapshot_root) as temp:
        root = Path(temp)
        target = root / "vectors" / embedder.name
        target.parent.mkdir(parents=True)
        shutil.copytree(source, target)
        cached = VectorIndex(root, connection, embedder.name, embedder.dim)
        read_only = ReadOnlyVectorIndex(
            target / "vectors.f32", connection, embedder.name, embedder.dim
        )
        query = embedder.embed(["memory store retrieval"])[0]
        cached_hits = cached.search(query, limit=10)
        read_hits = read_only.search(query, limit=10)
        assert [record_id for record_id, _score in cached_hits] == [
            record_id for record_id, _score in read_hits
        ]
        assert [round(score, 6) for _record_id, score in cached_hits] == [
            round(score, 6) for _record_id, score in read_hits
        ]


def test_state_questions_match_the_store(live_snapshot) -> None:
    connection, _provenance, _snapshot = live_snapshot
    assert state_value(connection, "procedure_count") == "1"
    assert state_value(connection, "working_slot_count") == "0"
    assert state_value(connection, "open_session_count") == "1"
    assert state_value(connection, "open_session_label") == "agent"
    assert state_value(connection, "open_session_status") == "open"
    latest = connection.execute(
        "SELECT MAX(created_at) AS value FROM memory_record WHERE tombstoned = 0"
    ).fetchone()["value"]
    assert state_value(connection, "latest_record_time") == latest


class _FakeHit:
    def __init__(self, record_id: str) -> None:
        self.record_id = record_id


class _FakeChannel:
    def __init__(self, rankings: dict[str, list[str]]) -> None:
        self.rankings = rankings

    def search(self, query, limit: int = 20):
        if not isinstance(query, str):
            return []
        return [(record_id, 1.0) for record_id in self.rankings.get(query, [])][:limit]


class _FakeEmbedder:
    def embed(self, texts):
        return [[0.0] for _ in texts]


class _FakeRetriever:
    def __init__(self, rankings: dict[str, list[str]]) -> None:
        self.rankings = rankings
        self.lexical = _FakeChannel(rankings)
        self.vector_index = _FakeChannel({})
        self.embedder = _FakeEmbedder()

    def search(self, query: str, limit: int = 20, **_kwargs):
        return [_FakeHit(record_id) for record_id in self.rankings.get(query, [])][:limit]


def test_run_questions_aggregates_exactly() -> None:
    rankings = {
        "q1": ["a", "x"],
        "q2": ["x", "b"],
        "q3": ["c", "x", "x", "x", "x", "x", "x", "d"],
        "q4": [],
        "q5": ["x"] * 19 + ["f"],
    }
    questions = [
        EvalQuestion("q1", "semantic", "lookup", "q1", "a", ["a"], ["a"]),
        EvalQuestion("q2", "semantic", "lookup", "q2", "b", ["b"], ["b"]),
        EvalQuestion("q3", "semantic", "multi_hop", "q3", "c", ["c", "d"], ["c", "d"]),
        EvalQuestion("q4", "episodic", "lookup", "q4", "e", ["e"], ["e"]),
        EvalQuestion("q5", "episodic", "lookup", "q5", "f", ["f"], ["f"]),
    ]
    result = run_questions(questions, _FakeRetriever(rankings), None)
    assert result["records"]["questions"] == 5
    assert result["recall_at_5"] == 0.6
    assert result["recall_at_20"] == 0.8
    assert result["strict_all_at_5"] == 0.4
    assert result["strict_all_at_20"] == 0.8
    assert result["mrr_at_20"] == 0.51
    assert result["failed_at_20"] == 1
    assert result["missed_at_5_but_found_by_20"] == 1
    assert result["channels"]["lexical_only_mrr_at_20"] == 0.51
    assert result["channels"]["vector_only_mrr_at_20"] == 0.0
    assert result["channels"]["vector_only_strict_all_at_20"] == 0.0
    assert result["by_type"]["lookup"]["recall_at_5"] == 0.5
    assert result["by_type"]["multi_hop"]["recall_at_20"] == 1.0


def test_failed_snapshot_leaves_no_copy(config: EvalConfig, monkeypatch) -> None:
    root = config.snapshot_root
    root.mkdir(parents=True, exist_ok=True)
    before = {path.name for path in root.glob("s0-*")}

    def fail_copy(*_args, **_kwargs):
        raise OSError("simulated copy failure")

    monkeypatch.setattr("bubba.evaluation.memory_eval.shutil.copy2", fail_copy)
    with pytest.raises(OSError, match="simulated copy failure"):
        snapshot_store(config)
    assert {path.name for path in root.glob("s0-*")} == before


def test_runner_returns_recall_and_latency(live_snapshot, config: EvalConfig) -> None:
    connection, _provenance, _snapshot = live_snapshot
    from bubba.evaluation.memory_eval import build_retriever

    retriever, _embedder = build_retriever(config, connection)
    questions = [question for question in load_questions(DEFAULT_QUESTIONS) if not question.state_key]
    subset = questions[:12]
    result = run_questions(subset, retriever, connection)
    assert result["records"]["questions"] == len(subset)
    assert 0.0 <= result["recall_at_5"] <= 1.0
    assert 0.0 <= result["recall_at_20"] <= 1.0
    assert result["latency_ms"]["count"] == len(subset)
    assert result["latency_ms"]["p95"] >= result["latency_ms"]["p50"]
    assert len(result["questions"]) == len(subset)


def test_mrr_at_20_does_not_count_rank_21() -> None:
    rankings = {"q": [f"r{index}" for index in range(1, 26)]}
    questions = [EvalQuestion("q", "semantic", "lookup", "q", "r25", ["r25"], ["r25"])]

    class LongRetriever(_FakeRetriever):
        def search(self, query: str, limit: int = 20, **_kwargs):
            return [_FakeHit(record_id) for record_id in self.rankings.get(query, [])]

    result = run_questions(questions, LongRetriever(rankings), None)  # type: ignore[arg-type]
    assert result["questions"][0]["list_length"] == 25
    assert result["questions"][0]["hit_at_20"] is False
    assert result["questions"][0]["first_relevant_rank"] is None
    assert result["mrr_at_20"] == 0.0
    assert result["failed_at_20"] == 1


def test_validate_and_run_share_one_snapshot(monkeypatch) -> None:
    """--validate --run must create and delete the private copy once."""

    import bubba.evaluation.memory_eval as module

    real = module.snapshot_store
    calls: list[Path] = []

    def counted(config):
        calls.append(config.store_db)
        return real(config)

    monkeypatch.setattr(module, "snapshot_store", counted)
    out = ROOT / ".cache" / "pytest-tmp" / "validate-run.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        assert module.main(["--validate", "--run", "--fusion", "safe", "--out", str(out)]) == 0
        assert len(calls) == 1
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["fusion"] == "safe"
        assert payload["question_set"]["count"] == 150
        assert payload["question_set"]["ok"] is True
        assert payload["failed_at_20"] == 1
    finally:
        out.unlink(missing_ok=True)
