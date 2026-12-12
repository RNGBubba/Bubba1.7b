"""Tests for the channel-safe ranking rule.

The rule: a record that only the keyword channel found in its top 20 must not
be pushed out of the fused top 20 by records that only the vector channel
found. The safe fusion also uses the best rank from either channel, not the
sum of two ranks, so a weak record cannot win twice for one position.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bubba.cognition.memory.retrieval import Retriever


class FakeChannel:
    def __init__(self, rankings: list[str]) -> None:
        self.rankings = rankings

    def search(self, _query, limit: int = 20, kinds=None):
        return [(record_id, 1.0) for record_id in self.rankings][:limit]


class FakeEmbedder:
    def embed(self, texts):
        return np.zeros((len(texts), 4), dtype=np.float32)


class FakeRecords:
    def __init__(self, records: dict[str, dict]) -> None:
        self.records = records
        self.con = None

    def get_many(self, ids):
        return {record_id: self.records[record_id] for record_id in ids if record_id in self.records}


def record(record_id: str, importance: float = 0.0) -> dict:
    return {
        "id": record_id,
        "kind": "episodic",
        "content": f"content for {record_id}",
        "summary": None,
        "confidence": 0.5,
        "importance": importance,
        "status": "active",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "tags": [],
        "sources": [{"raw_id": "raw_1"}],
        "tombstoned": 0,
    }


def make_retriever(lexical: list[str], vector: list[str], records: dict[str, dict]) -> Retriever:
    return Retriever(
        SimpleNamespace(store=Path(".")),
        FakeRecords(records),
        FakeChannel(lexical),
        FakeEmbedder(),
        None,
        vector_index=FakeChannel(vector),
    )


def test_keyword_only_hit_survives_safe_fusion() -> None:
    lexical = [f"lex_{index}" for index in range(1, 20)] + ["gold"]
    vector = [f"vec_{index}" for index in range(1, 21)]
    # Vector records are more important, so without the channel rule the gold
    # rank-20 keyword hit loses the tie and drops out.
    records = {
        record_id: record(record_id, 1.0 if record_id.startswith("vec_") else 0.0)
        for record_id in set(lexical + vector)
    }
    retriever = make_retriever(lexical, vector, records)

    safe = [hit.record_id for hit in retriever.search("q", limit=20, fusion="safe")]
    assert "gold" in safe

    legacy = [hit.record_id for hit in retriever.search("q", limit=20, fusion="legacy")]
    assert "gold" not in legacy


def test_best_rank_not_sum_stops_a_weak_dual_hit() -> None:
    lexical = ["gold", "weak"]
    vector = ["vec", "weak"]
    records = {record_id: record(record_id) for record_id in set(lexical + vector)}
    retriever = make_retriever(lexical, vector, records)

    safe = [hit.record_id for hit in retriever.search("q", limit=20, fusion="safe")]
    assert safe.index("gold") < safe.index("weak")

    legacy = [hit.record_id for hit in retriever.search("q", limit=20, fusion="legacy")]
    assert legacy.index("weak") < legacy.index("gold")


def test_vector_only_hit_can_still_enter() -> None:
    lexical = [f"lex_{index}" for index in range(1, 11)]
    vector = ["vec"]
    records = {record_id: record(record_id) for record_id in set(lexical + vector)}
    retriever = make_retriever(lexical, vector, records)

    ids = [hit.record_id for hit in retriever.search("q", limit=20, fusion="safe")]
    assert "vec" in ids



def test_channel_filter_does_not_borrow_the_other_channel() -> None:
    lexical = ["gold"]
    vector = ["vec"]
    records = {record_id: record(record_id) for record_id in set(lexical + vector)}
    retriever = make_retriever(lexical, vector, records)

    ids = [
        hit.record_id
        for hit in retriever.search("q", limit=20, fusion="safe", channels=["lexical"])
    ]
    assert ids == ["gold"]
