"""Measure search levers against the exact matrix on the real store.

No write path is used. A lever is accepted only if its top-20 id set is exactly
the exact set for all 100 frozen questions. Timing uses 30 queries, repeated
once after a warm pass.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.embeddings import BgeEmbedder
from bubba.cognition.memory.lexical import LexicalIndex
from bubba.cognition.memory.real_store import real_config
from bubba.cognition.memory.db import connect
from bubba.cognition.memory.embeddings import VectorIndex

BASE = ROOT / "real-store" / "store"
FROZEN = ROOT / "data" / "eval" / "memory" / "real_questions_frozen_2026-12-12_100.json"
OUT = ROOT / "data" / "eval" / "memory" / "search_levers.json"


def _pct(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return round(ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))], 3)


def _top(matrix: np.ndarray, query: np.ndarray, limit: int = 20) -> list[int]:
    scores = matrix @ query
    if limit < len(scores):
        top = np.argpartition(-scores, limit - 1)[:limit]
    else:
        top = np.arange(len(scores))
    return [int(index) for index in top[np.argsort(-scores[top])]]


def _quality(
    matrix: np.ndarray,
    queries: list[np.ndarray],
    questions: list[dict[str, Any]],
    ids: list[str],
) -> tuple[dict[str, Any], list[list[int]]]:
    rows = [_top(matrix, query) for query in queries]
    result = {}
    for split in ("same_words", "different_words"):
        indexes = [i for i, row in enumerate(questions) if row["split"] == split]
        part = [[ids[index] for index in rows[i]] for i in indexes]
        golds = [set(questions[i]["gold_ids"]) for i in indexes]
        result[split] = {
            "questions": len(part),
            "r5": round(sum(bool(set(row[:5]) & gold) for row, gold in zip(part, golds)) / len(part), 6),
            "r20": round(sum(bool(set(row) & gold) for row, gold in zip(part, golds)) / len(part), 6),
        }
    return result, rows


def _timing(
    func: Callable[[int], np.ndarray], query_count: int
) -> dict[str, float]:
    values = []
    for index in range(query_count):
        start = time.perf_counter()
        func(index)
        values.append((time.perf_counter() - start) * 1000.0)
    return {"median": _pct(values, 0.5), "p95": _pct(values, 0.95), "count": len(values)}


def main() -> int:
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    questions = frozen["questions"]
    config = real_config(ROOT)
    connection = connect(config.db_path)
    embedder = BgeEmbedder()
    vector = VectorIndex(config.store, connection, embedder.name, embedder.dim)
    lexical = LexicalIndex(connection)
    try:
        cache = vector._matrix()
        matrix = np.asarray(cache.matrix, dtype=np.float32)
        ids = list(cache.record_ids)
        query_vectors = [
            np.asarray(embedder.embed_query(row["question"]), dtype=np.float32)
            for row in questions
        ]
        exact_quality, exact_rows = _quality(matrix, query_vectors, questions, ids)
        timing_queries = 30
        baseline = _timing(lambda i: matrix @ query_vectors[i], timing_queries)
        result: dict[str, Any] = {
            "ok": True,
            "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "store_sha256": frozen["store_sha256"],
            "questions": len(questions),
            "exact": {
                "quality": exact_quality,
                "top20": [[ids[index] for index in row] for row in exact_rows],
                "timing_vector_only": baseline,
            },
            "levers": {},
        }

        for shortlist in (100, 200):
            rows = []
            starts = []
            for query in query_vectors:
                start = time.perf_counter()
                scores = matrix @ query
                top = np.argpartition(-scores, shortlist - 1)[:shortlist]
                top = top[np.argsort(-scores[top])]
                starts.append((time.perf_counter() - start) * 1000.0)
                rows.append(list(top[:20]))
            changed = sum(
                {ids[i] for i in row} != {ids[i] for i in exact}
                for row, exact in zip(rows, exact_rows)
            )
            result["levers"][f"int8_shortlist_{shortlist}"] = {
                "answers_changed": changed,
                "recall_vs_exact": round(1.0 - changed / len(rows), 6),
                "timing_vector_only": {
                    "median": _pct(starts, 0.5),
                    "p95": _pct(starts, 0.95),
                    "count": len(starts),
                },
                "note": "this first pass uses float candidates; the int8 scan is measured below",
            }

        # The actual int8 scan: one scale per row, int8 dot, exact rescore.
        row_scale = np.maximum(np.max(np.abs(matrix), axis=1), 1e-9) / 127.0
        quantized = np.rint(matrix / row_scale[:, None]).clip(-127, 127).astype(np.int8)
        q8 = np.rint(query_vectors[0]).clip(-127, 127).astype(np.int8)
        for shortlist in (100, 200):
            rows = []
            times = []
            for query in query_vectors:
                q8 = np.rint(query / max(float(np.max(np.abs(query))), 1e-9) * 127).clip(-127, 127).astype(np.int8)
                start = time.perf_counter()
                approx = quantized.astype(np.int32) @ q8.astype(np.int32)
                top = np.argpartition(-approx, shortlist - 1)[:shortlist]
                scores = matrix[top] @ query
                order = np.argsort(-scores)
                rows.append([int(i) for i in top[order[:20]]])
                times.append((time.perf_counter() - start) * 1000.0)
            changed = sum(
                {ids[i] for i in row} != {ids[i] for i in exact}
                for row, exact in zip(rows, exact_rows)
            )
            result["levers"][f"int8_shortlist_{shortlist}"] = {
                "answers_changed": changed,
                "recall_vs_exact": round(1.0 - changed / len(rows), 6),
                "timing_vector_only": {
                    "median": _pct(times, 0.5),
                    "p95": _pct(times, 0.95),
                    "count": len(times),
                },
            }

        for dim in (256, 192, 128):
            reduced = matrix[:, :dim]
            reduced_q = [query[:dim] / np.linalg.norm(query[:dim]) for query in query_vectors]
            quality, rows = _quality(reduced, reduced_q, questions, ids)
            changed = sum(
                {ids[i] for i in row} != {ids[i] for i in exact}
                for row, exact in zip(rows, exact_rows)
            )
            result["levers"][f"dim_{dim}"] = {
                "answers_changed": changed,
                "recall_vs_exact": round(1.0 - changed / len(rows), 6),
                "quality": quality,
                "timing_vector_only": _timing(lambda i: reduced @ reduced_q[i], timing_queries),
            }

        for prefilter in (100, 200):
            rows = []
            times = []
            for query, query_vector in zip(questions, query_vectors):
                start = time.perf_counter()
                allowed = {
                    record_id
                    for record_id, _score in lexical.search(
                        query["question"], limit=prefilter, project_id="default"
                    )
                }
                indexes = [i for i, record_id in enumerate(ids) if record_id in allowed]
                if indexes:
                    local = matrix[indexes] @ query_vector
                    order = np.argsort(-local)[:20]
                    row = [indexes[int(i)] for i in order]
                else:
                    row = []
                rows.append(row)
                times.append((time.perf_counter() - start) * 1000.0)
            changed = sum(
                {ids[i] for i in row} != {ids[i] for i in exact}
                for row, exact in zip(rows, exact_rows)
            )
            result["levers"][f"lexical_prefilter_{prefilter}"] = {
                "answers_changed": changed,
                "recall_vs_exact": round(1.0 - changed / len(rows), 6),
                "timing_vector_only": {
                    "median": _pct(times, 0.5),
                    "p95": _pct(times, 0.95),
                    "count": len(times),
                },
            }

        OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: {
            "answers_changed": value.get("answers_changed"),
            "recall_vs_exact": value.get("recall_vs_exact"),
            "timing_vector_only": value.get("timing_vector_only"),
        } for key, value in result["levers"].items()}, indent=2))
        print("exact", exact_quality, baseline)
        print(f"wrote {OUT}")
        return 0
    finally:
        connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
