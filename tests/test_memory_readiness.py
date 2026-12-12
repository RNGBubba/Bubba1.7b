"""The memory-side readiness probe must prove an encode, not a file."""

from __future__ import annotations

import numpy as np

from bubba.cognition.memory.readiness import PROBE_TEXT, check_readiness


class FakeBge:
    name = "bge-small-en-v1.5"
    dim = 384

    def embed_documents(self, texts):
        assert list(texts) == [PROBE_TEXT]
        return np.ones((1, 384), dtype=np.float32) / np.sqrt(384)


class FakeHash:
    name = "hashing-1024"
    dim = 1024

    def embed(self, texts):
        return np.ones((len(texts), 1024), dtype=np.float32)


def test_readiness_proves_bge_encodes_one_string() -> None:
    result = check_readiness(FakeBge())
    assert result["ok"] is True
    assert result["embedder"] == "bge-small-en-v1.5"
    assert result["dim"] == 384
    assert abs(result["vector_norm"] - 1.0) <= 1e-4
    assert result["text"] == PROBE_TEXT


def test_readiness_refuses_a_non_bge_embedder() -> None:
    result = check_readiness(FakeHash())
    assert result["ok"] is False
    assert "live 'bge-small-en-v1.5' embedder" in result["error"]
