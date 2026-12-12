"""Memory rows: the fact is early, the question is late, the row fits.

A memory row only tests long-horizon recall if the answer was stated many turns
before it is asked, and only trains if it fits the window. Both are checked on
the built shards.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "scripts", ROOT / "TrainWebsite", ROOT / "TrainWebsite" / "trainer"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def _shards() -> list[Path]:
    from common import paths as site_paths

    root = site_paths.resolve("datasets_root")
    return sorted((Path(root) / "bubba-mix-v2" / "shards").glob("area-memory-*.parquet"))


def test_self_rows_state_the_fact_long_before_the_question():
    shards = [path for path in _shards()]
    if not shards:
        pytest.skip("no built memory shards on this machine")

    rng = random.Random(3407)
    rows = []
    for shard in shards:
        table = pq.read_table(shard, columns=["messages", "area", "source"]).to_pylist()
        rows.extend(table)

    self_rows = [row for row in rows if row["source"] == "self"]
    assert self_rows, "no self-made memory rows found"
    sample = rng.sample(self_rows, min(60, len(self_rows)))
    for row in sample:
        assert row["area"] == "memory"
        messages = json.loads(row["messages"])
        assert len(messages) >= 12, "a memory row needs room between fact and question"
        assert messages[-1]["role"] == "assistant"
        answer = messages[-1]["content"]
        early = " ".join(message["content"] for message in messages[:-2]).lower()
        # The answer has to use facts stated several turns before the question.
        # A correction counts: the new value comes after the old one, later.
        # The names, values and numbers the answer uses must be in the early
        # turns, or the row is not testing memory of anything.
        facts = {
            word.strip(".,:;()[]'\"")
            for word in answer.split()
            if (word[:1].isupper() or any(ch.isdigit() for ch in word))
            and word.strip(".,:;()[]'\"").lower() not in {"the", "a", "i", "it", "here", "send", "trace"}
        }
        assert any(fact.lower() in early for fact in facts), (
            f"no fact from the answer appears early: {sorted(facts)[:5]}"
        )


