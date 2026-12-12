"""S1: the real embedder arm, measured against the same snapshot and questions.

The S0 baseline used the hash vector channel. S1 keeps the keyword channel and
the 49 old records exactly as they were, and changes one thing: the embeddings
for the 173 records that already have an active vector. The 49 records without
an active vector stay keyword-only. That makes the before/after comparison
about the embedder, not about vector coverage.

The model is ``BAAI/bge-small-en-v1.5`` on ONNX Runtime through FastEmbed. The
PyTorch checkpoint already in ``E:/BubbaAI/.hf-cache`` would need a torch
install; ONNX Runtime is the lighter CPU path and keeps every cache on E:.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .memory_eval import (
    DEFAULT_CONFIG,
    DEFAULT_QUESTIONS,
    EvalConfig,
    EvalQuestion,
    build_retriever,
    latency_stats,
    load_questions,
    open_readonly,
    run_questions,
    snapshot_store,
    validate_questions,
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHECKPOINT = "Qdrant/bge-small-en-v1.5-onnx-Q"
MODEL_DIM = 384
ACTIVE_VECTOR_MODEL = "hashing-1024-v3"
CACHE_ENV = (
    "FASTEMBED_CACHE_PATH",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TMP",
    "TEMP",
    "TMPDIR",
)
LEGACY_METRICS = ("recall_at_5", "recall_at_20", "strict_all_at_20", "mrr_at_20", "failed_at_20")
S0_FIELDS = (
    "records",
    "recall_at_5",
    "recall_at_20",
    "strict_all_at_5",
    "strict_all_at_20",
    "mrr_at_20",
    "latency_ms",
    "by_type",
    "by_tier",
    "failed_at_20",
    "missed_at_5_but_found_by_20",
    "state_passed",
    "state_total",
    "channels",
)


class BgeEmbedder:
    """A 384-dimension BGE embedder with the model cache on E:.

    ``embed`` uses the query encoder for a single text and the document encoder
    for a batch. That is the model's intended query/passage split, and it keeps
    the ``Embedder`` protocol unchanged for the retriever.
    """

    name = "bge-small-en-v1.5"
    dim = MODEL_DIM
    checkpoint = CHECKPOINT

    def __init__(self, cache_dir: Path, threads: int = 4) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        if str(self.cache_dir.drive).upper() not in {"E:", "F:"}:
            raise ValueError(f"the model cache must be on E: or F:, not {self.cache_dir.drive!r}")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = self.cache_dir.parent / "tmp"
        pinned = {
            "FASTEMBED_CACHE_PATH": self.cache_dir,
            "HF_HOME": self.cache_dir.parent / "hf",
            "HF_HUB_CACHE": self.cache_dir.parent / "hf" / "hub",
            "HUGGINGFACE_HUB_CACHE": self.cache_dir.parent / "hf" / "hub",
            "TMP": temp_dir,
            "TEMP": temp_dir,
            "TMPDIR": temp_dir,
        }
        for name, value in pinned.items():
            path = Path(value)
            if str(path.drive).upper() not in {"E:", "F:"}:
                raise ValueError(f"{name} must be on E: or F:, not {path.drive!r}")
            path.mkdir(parents=True, exist_ok=True)
            # Assign, not setdefault: an inherited TMP on C: is the exact
            # failure the S1 Review found. The model import must see E:.
            os.environ[name] = str(path)
        from fastembed import TextEmbedding

        kwargs: dict[str, Any] = {"model_name": MODEL_NAME, "threads": threads}
        try:
            self._model = TextEmbedding(cache_dir=str(self.cache_dir), **kwargs)
        except TypeError:
            # Older FastEmbed releases take the cache from the environment.
            self._model = TextEmbedding(**kwargs)
        self._query = getattr(self._model, "query_embed", self._model.embed)
        self.resolved_model = str(getattr(self._model, "model_name", MODEL_NAME))
        self.checkpoint = CHECKPOINT

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        encoder = self._query if len(texts) == 1 else self._model.embed
        matrix = np.asarray(list(encoder(texts)), dtype=np.float32)
        if matrix.shape != (len(texts), self.dim):
            raise ValueError(
                f"BGE returned {matrix.shape}, expected ({len(texts)}, {self.dim})"
            )
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms


class NumpyVectorIndex:
    """An in-memory cosine index over the active records. No shard is written."""

    def __init__(self, record_ids: Sequence[str], matrix: np.ndarray) -> None:
        self.record_ids = list(record_ids)
        self.matrix = np.asarray(matrix, dtype=np.float32)
        if self.matrix.ndim != 2 or self.matrix.shape[0] != len(self.record_ids):
            raise ValueError("vector matrix and record ids do not match")
        self.dim = int(self.matrix.shape[1])

    def search(self, vector: np.ndarray, limit: int = 20) -> list[tuple[str, float]]:
        query = np.asarray(vector, dtype=np.float32)
        scores = self.matrix @ query
        order = np.argsort(-scores, kind="stable")[: max(1, int(limit))]
        return [(self.record_ids[int(index)], float(scores[int(index)])) for index in order]


def active_record_ids(connection: Any) -> list[str]:
    return [
        str(row["record_id"])
        for row in connection.execute(
            "SELECT record_id FROM vector_entry WHERE model = ? ORDER BY record_id",
            (ACTIVE_VECTOR_MODEL,),
        )
    ]


def build_bge_index(connection: Any, embedder: BgeEmbedder) -> tuple[NumpyVectorIndex, int]:
    """Embed the 173 records that already have an active vector. Nothing else."""

    ids = active_record_ids(connection)
    if not ids:
        raise RuntimeError("the store has no active vector records")
    placeholders = ",".join("?" for _ in ids)
    rows = {
        str(row["id"]): str(row["content"])
        for row in connection.execute(
            f"SELECT id, content FROM memory_record WHERE id IN ({placeholders})",
            ids,
        )
    }
    usable = [record_id for record_id in ids if record_id in rows]
    matrix = embedder.embed([rows[record_id] for record_id in usable])
    return NumpyVectorIndex(usable, matrix), len(usable)


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _s0_summary(payload: dict[str, Any]) -> dict[str, Any]:
    return {key: payload[key] for key in S0_FIELDS if key in payload}


def _metric_diff(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    diff: dict[str, Any] = {}
    for key in LEGACY_METRICS:
        if key in left and key in right:
            diff[key] = round(float(left[key]) - float(right[key]), 6)
        else:
            diff[key] = None
    return diff


def check_legacy(
    legacy: dict[str, Any],
    s0_reference: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Compare the legacy arm with the saved S0 result on all 150 questions."""

    diff = _metric_diff(legacy, _s0_summary(s0_reference))
    return {
        "matches_s0": all(value == 0.0 for value in diff.values()),
        "diff": diff,
        "same_questions": [item["id"] for item in s0_reference.get("questions", [])]
        == [item["id"] for item in legacy.get("questions", [])],
        "same_snapshot": s0_reference.get("source", {}).get("snapshot_sha256")
        == provenance.get("snapshot_sha256"),
    }


def _query_times(embedder: BgeEmbedder, questions: Sequence[EvalQuestion]) -> dict[str, Any]:
    values = []
    for question in questions:
        started = time.perf_counter()
        embedder.embed([question.question])
        values.append((time.perf_counter() - started) * 1000.0)
    return latency_stats(values)


def evaluate_s1(
    config: EvalConfig,
    questions: Sequence[EvalQuestion],
    *,
    cache_dir: Path,
    s0_path: Path | None = None,
    threads: int = 4,
    keep_snapshot: bool = False,
) -> dict[str, Any]:
    """Run the three S1 arms on one snapshot: S0, safe hash, safe BGE."""

    snapshot, provenance = snapshot_store(config)
    try:
        connection = open_readonly(snapshot / "memory.sqlite3")
        try:
            validation = validate_questions(questions, connection)
            if not validation["ok"]:
                raise ValueError(
                    "the question set does not match the store:\n"
                    + "\n".join(validation["errors"][:20])
                )

            hash_retriever, _hash_embedder = build_retriever(config, connection)
            legacy = run_questions(questions, hash_retriever, connection, fusion="legacy")
            safe_hash = run_questions(questions, hash_retriever, connection, fusion="safe")

            load_started = time.perf_counter()
            bge = BgeEmbedder(cache_dir, threads=threads)
            load_seconds = time.perf_counter() - load_started
            docs_started = time.perf_counter()
            bge_index, document_count = build_bge_index(connection, bge)
            document_seconds = time.perf_counter() - docs_started
            bge_retriever, _bge_embedder = build_retriever(
                config,
                connection,
                embedder=bge,
                vector_index=bge_index,
            )
            safe_bge = run_questions(questions, bge_retriever, connection, fusion="safe")
            query_embedding = _query_times(
                bge,
                [question for question in questions if not question.state_key],
            )
        finally:
            connection.close()
    finally:
        if keep_snapshot:
            print(f"snapshot kept at {snapshot}")
        else:
            import shutil

            shutil.rmtree(snapshot, ignore_errors=True)

    s0_reference = None
    legacy_check = None
    if s0_path is not None and Path(s0_path).is_file():
        s0_reference = json.loads(Path(s0_path).read_text(encoding="utf-8"))
        legacy_check = check_legacy(legacy, s0_reference, provenance)

    model_bytes = directory_size(Path(cache_dir))
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": provenance,
        "question_set": validation,
        "arms": {
            "s0": _s0_summary(s0_reference) if s0_reference else None,
            "safe_hash": safe_hash,
            "safe_bge": safe_bge,
        },
        "legacy_check": legacy_check,
        "embedder": {
            "name": MODEL_NAME,
            "resolved_model": getattr(bge, "resolved_model", MODEL_NAME),
            "checkpoint": getattr(bge, "checkpoint", CHECKPOINT),
            "env": {name: os.environ.get(name, "") for name in CACHE_ENV},
            "dim": MODEL_DIM,
            "cache_dir": str(cache_dir),
            "model_bytes": model_bytes,
            "model_mb": round(model_bytes / (1024 * 1024), 2),
            "load_seconds": round(load_seconds, 4),
            "document_count": document_count,
            "document_embed_seconds": round(document_seconds, 4),
            "documents_per_second": round(document_count / document_seconds, 2)
            if document_seconds
            else None,
            "query_embedding_ms": query_embedding,
            "index_bytes": int(bge_index.matrix.nbytes),
            "threads": threads,
        },
        "legacy": legacy,
    }


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="S1 fusion and embedder evaluation")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--s0", type=Path, default=Path("data/eval/memory/results_s0.json"))
    parser.add_argument("--out", type=Path, default=Path("data/eval/memory/results_s1.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("E:/BubbaAIv2-cache/fastembed"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--keep-snapshot", action="store_true")
    args = parser.parse_args(argv)

    questions = load_questions(args.questions)
    config = EvalConfig.from_file(args.config)
    result = evaluate_s1(
        config,
        questions,
        cache_dir=args.cache_dir,
        s0_path=args.s0,
        threads=args.threads,
        keep_snapshot=args.keep_snapshot,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(result)
    print(f"wrote {args.out}")
    return 0


def print_summary(result: dict[str, Any]) -> None:
    print("arm            recall@5  recall@20  strict@20   mrr    mean ms  p95 ms  failed")
    for name in ("s0", "safe_hash", "safe_bge"):
        arm = result["arms"].get(name)
        if not arm:
            continue
        latency = arm["latency_ms"]
        print(
            f"{name:14s} {arm['recall_at_5']:.4f}    {arm['recall_at_20']:.4f}     "
            f"{arm['strict_all_at_20']:.4f}     {arm['mrr_at_20']:.4f}  "
            f"{latency['mean']:7.3f}  {latency['p95']:7.3f}  {arm['failed_at_20']:5d}"
        )
    embedder = result["embedder"]
    print(
        f"embedder: {embedder['name']} dim {embedder['dim']}  "
        f"{embedder['model_mb']} MB  load {embedder['load_seconds']} s  "
        f"docs {embedder['document_count']} in {embedder['document_embed_seconds']} s"
    )
    if result.get("legacy_check"):
        print(f"legacy check: {result['legacy_check']}")


__all__ = [
    "ACTIVE_VECTOR_MODEL",
    "BgeEmbedder",
    "CHECKPOINT",
    "MODEL_DIM",
    "MODEL_NAME",
    "check_legacy",
    "NumpyVectorIndex",
    "active_record_ids",
    "build_bge_index",
    "evaluate_s1",
    "main",
    "print_summary",
]
