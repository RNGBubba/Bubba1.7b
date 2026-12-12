"""The memory-side readiness probe: prove BGE loads and encodes one string.

Checking that ``memory.sqlite3`` exists is not a readiness check. The live
store needs FastEmbed and ONNX Runtime, and a server started without them can
look healthy until the first search fails. This function loads the real BGE
model, encodes one short string, and returns a plain result that serving can
put in its health line.

The serving owner must call :func:`check_readiness` (or the CLI call
``python -m bubba.cli memory readiness``; it always prints JSON) instead of only
checking the database file. This module does not edit serving code.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .embeddings import BGE_NAME, BgeEmbedder, Embedder, embed_documents

PROBE_TEXT = "Bubba memory readiness probe: BGE can encode this sentence."
PROBE_DIM = 384


def check_readiness(embedder: Embedder | None = None) -> dict[str, Any]:
    """Load BGE, encode one string, and report the result.

    ``embedder`` is for tests and for a caller that already owns a loaded
    model. With no argument the live BGE cache on E: is loaded. Failure is a
    result, not an exception, so a health caller can print the reason.
    """

    started = time.perf_counter()
    loaded: Embedder | None = embedder
    try:
        if loaded is None:
            loaded = BgeEmbedder()
        load_ms = (time.perf_counter() - started) * 1000.0
        name = str(getattr(loaded, "name", ""))
        if name != BGE_NAME:
            raise ValueError(
                f"readiness needs the live {BGE_NAME!r} embedder, not {name!r}"
            )
        encode_started = time.perf_counter()
        matrix = np.asarray(embed_documents(loaded, [PROBE_TEXT]), dtype=np.float32)
        encode_ms = (time.perf_counter() - encode_started) * 1000.0
        if matrix.shape != (1, PROBE_DIM):
            raise ValueError(
                f"BGE returned {matrix.shape}, expected (1, {PROBE_DIM})"
            )
        norm = float(np.linalg.norm(matrix[0]))
        if not np.isfinite(norm) or abs(norm - 1.0) > 1e-4:
            raise ValueError(f"BGE vector norm is {norm:.6f}, expected 1.0")
        return {
            "ok": True,
            "embedder": name,
            "dim": PROBE_DIM,
            "load_ms": round(load_ms, 3),
            "encode_ms": round(encode_ms, 3),
            "vector_norm": round(norm, 6),
            "text": PROBE_TEXT,
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001 - a probe reports its failure
        return {
            "ok": False,
            "embedder": str(getattr(loaded, "name", "")),
            "dim": 0,
            "load_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "encode_ms": 0.0,
            "vector_norm": 0.0,
            "text": PROBE_TEXT,
            "error": f"{type(exc).__name__}: {exc}",
        }


__all__ = ["PROBE_TEXT", "check_readiness"]
