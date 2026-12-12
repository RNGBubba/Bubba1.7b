"""The real-content store is separate and its chunks are traceable."""

from __future__ import annotations

import json
from pathlib import Path

from bubba.cognition.memory.config import MemoryConfig
from bubba.cognition.memory.real_corpus import CHUNK_CHARS, OVERLAP, iter_real_chunks
from bubba.config import ProjectPaths

ROOT = Path(__file__).resolve().parents[1]


def test_real_config_points_away_from_the_live_store() -> None:
    config = MemoryConfig.from_paths(
        ProjectPaths.from_env(ROOT), config_name="memory-real.json"
    )
    assert config.store == ROOT / "real-store" / "store"
    assert config.db_path == config.store / "memory.sqlite3"
    assert config.db_path != ROOT / "store" / "memory.sqlite3"
    assert config.embedder == "bge-small-en-v1.5"
    assert config.fusion == "vector_first"


def test_real_chunks_have_a_path_heading_and_unique_body() -> None:
    assert CHUNK_CHARS == 96
    assert OVERLAP == 16
    chunks = list(iter_real_chunks(ROOT))
    raw = list(iter_real_chunks(ROOT, dedupe=False))
    seen: set[str] = set()
    for chunk in chunks:
        assert chunk.path
        assert chunk.heading
        assert f"[source: {chunk.path} | heading: {chunk.heading}]" in chunk.text
        assert chunk.body_hash not in seen
        seen.add(chunk.body_hash)
    assert len(chunks) > 2_000
    assert len(raw) > len(chunks)
    assert any(chunk.path.startswith("vault/") for chunk in chunks)
    assert any(chunk.path.endswith(".py") for chunk in chunks)

    questions = json.loads(
        (ROOT / "data" / "eval" / "memory" / "real_questions.json").read_text(
            encoding="utf-8"
        )
    )["questions"]
    assert len(questions) == 40
    headings = {(chunk.path, chunk.heading) for chunk in chunks}
    missing = [
        (question["path"], question["heading"])
        for question in questions
        if (question["path"], question["heading"]) not in headings
    ]
    assert not missing
