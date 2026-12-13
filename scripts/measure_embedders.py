"""Compare CPU embedders on one frozen real-store snapshot and frozen questions.

The script never opens the evidence store for writing. It copies the whole
store once per arm, optionally adds vectors for one candidate model, then runs
the same frozen 100-question set through the existing retrieval code. The
fusion, chunk text, SQLite reader and exact vector compare stay unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from bubba.cognition.memory.api import MemoryFabric
from bubba.cognition.memory.embeddings import VectorIndex
from bubba.cognition.memory.real_store import _config_for

BASE_STORE = ROOT / "real-store" / "store"
FROZEN = ROOT / "data" / "eval" / "memory" / "real_questions_frozen_2026-12-12_100.json"
OUT = ROOT / "data" / "eval" / "memory" / "embedder_results.json"
CACHE = ROOT.parent / "BubbaAIv2-cache" / "fastembed"
WORK = ROOT / ".cache" / "s14-embedders"

ARMS: list[dict[str, Any]] = [
    {
        "arm": "bge-small-current",
        "model": "BAAI/bge-small-en-v1.5",
        "dim": 384,
        "vectors": "reuse",
        "vector_name": "bge-small-en-v1.5",
        "query_prefix": "",
        "document_prefix": "",
        "note": "current production embedder",
    },
    {
        "arm": "minilm-l6",
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": 384,
        "vectors": "new",
        "query_prefix": "",
        "document_prefix": "",
        "note": "small 384-dimension control",
    },
    {
        "arm": "bge-base",
        "model": "BAAI/bge-base-en-v1.5",
        "dim": 768,
        "vectors": "new",
        "query_prefix": "",
        "document_prefix": "",
        "note": "same BGE family, 768 dimensions",
    },
    {
        "arm": "arctic-m",
        "model": "snowflake/snowflake-arctic-embed-m",
        "dim": 768,
        "vectors": "new",
        "query_prefix": "query: ",
        "document_prefix": "passage: ",
        "note": "768 dimensions, different training family",
    },
    {
        "arm": "nomic-q",
        "model": "nomic-ai/nomic-embed-text-v1.5-Q",
        "dim": 768,
        "vectors": "new",
        "query_prefix": "search_query: ",
        "document_prefix": "search_document: ",
        "note": "quantised 768-dimension long-context model",
    },
    {
        "arm": "bge-large",
        "model": "BAAI/bge-large-en-v1.5",
        "dim": 1024,
        "vectors": "new",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "document_prefix": "",
        "note": "largest BGE model in the gate",
    },
]


def _pct(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return round(ordered[index], 3)


def _pin_cache() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    temp = CACHE.parent / "tmp"
    temp.mkdir(parents=True, exist_ok=True)
    os.environ["FASTEMBED_CACHE_PATH"] = str(CACHE)
    os.environ["HF_HOME"] = str(CACHE.parent / "hf")
    os.environ["HF_HUB_CACHE"] = str(CACHE.parent / "hf" / "hub")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE.parent / "hf" / "hub")
    os.environ["TMP"] = str(temp)
    os.environ["TEMP"] = str(temp)
    os.environ["TMPDIR"] = str(temp)


class ArmEmbedder:
    """FastEmbed model with separate query and document encoders."""

    def __init__(
        self,
        model: str,
        dim: int,
        name: str | None = None,
        query_prefix: str = "",
        document_prefix: str = "",
        threads: int = 4,
    ) -> None:
        _pin_cache()
        from fastembed import TextEmbedding

        self.name = name or model
        self.dim = int(dim)
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self._model = TextEmbedding(
            model_name=model,
            cache_dir=str(CACHE),
            threads=threads,
            batch_size=32,
        )
        self._query = getattr(self._model, "query_embed", self._model.embed)

    @staticmethod
    def _normalise(matrix: np.ndarray, expected: int, dim: int) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.shape != (expected, dim):
            raise ValueError(f"model returned {matrix.shape}, expected ({expected}, {dim})")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def embed_query(self, text: str) -> np.ndarray:
        values = list(self._query([self.query_prefix + text]))
        return self._normalise(np.asarray(values, dtype=np.float32), 1, self.dim)[0]

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        values = [self.document_prefix + text for text in texts]
        if not values:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._normalise(
            np.asarray(list(self._model.embed(values)), dtype=np.float32),
            len(values),
            self.dim,
        )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        values = list(texts)
        if len(values) == 1:
            return self.embed_query(values[0]).reshape(1, self.dim)
        return self.embed_documents(values)


def _quality(fabric: MemoryFabric, questions: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for question in questions:
        hits = fabric.search(question["question"], limit=20, live_check=False)[:20]
        rows.append(
            {
                "id": question["id"],
                "split": question["split"],
                "gold_ids": list(question["gold_ids"]),
                "top20": [str(hit["record_id"]) for hit in hits],
            }
        )
    result: dict[str, Any] = {"questions": rows}
    for split in ("same_words", "different_words"):
        part = [row for row in rows if row["split"] == split]
        result[split] = {
            "questions": len(part),
            "r5": round(
                sum(bool(set(row["top20"][:5]) & set(row["gold_ids"])) for row in part)
                / len(part),
                6,
            ),
            "r20": round(
                sum(bool(set(row["top20"]) & set(row["gold_ids"])) for row in part)
                / len(part),
                6,
            ),
        }
    return result


def _search_timing(fabric: MemoryFabric, queries: Sequence[str]) -> dict[str, Any]:
    embed_times: list[float] = []
    search_times: list[float] = []
    original = fabric.embedder.embed_query

    def timed_embed(text: str) -> np.ndarray:
        started = time.perf_counter()
        try:
            return original(text)
        finally:
            embed_times.append((time.perf_counter() - started) * 1000.0)

    fabric.embedder.embed_query = timed_embed
    try:
        for _ in range(3):
            fabric.search(queries[0], limit=20, live_check=False)
        for query in queries:
            started = time.perf_counter()
            fabric.search(query, limit=20, live_check=False)
            search_times.append((time.perf_counter() - started) * 1000.0)
    finally:
        fabric.embedder.embed_query = original
    return {
        "query_embed_ms": {
            "median": _pct(embed_times, 0.5),
            "p95": _pct(embed_times, 0.95),
        },
        "search_ms": {
            "median": _pct(search_times, 0.5),
            "p95": _pct(search_times, 0.95),
        },
    }


def _doc_embed_timing(embedder: ArmEmbedder, texts: Sequence[str]) -> dict[str, Any]:
    times: list[float] = []
    for text in texts:
        started = time.perf_counter()
        embedder.embed_documents([text])
        times.append((time.perf_counter() - started) * 1000.0)
    return {
        "samples": len(times),
        "median": _pct(times, 0.5),
        "p95": _pct(times, 0.95),
    }


def _rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return None


def run_arm(arm: dict[str, Any], questions: list[dict[str, Any]], work: Path) -> dict[str, Any]:
    if not (work / "memory.sqlite3").exists():
        if work.exists():
            shutil.rmtree(work)
        shutil.copytree(BASE_STORE, work)
    config = _config_for(ROOT, work)
    started = time.perf_counter()
    rss_before = _rss_mb()
    embedder = ArmEmbedder(
        arm["model"],
        int(arm["dim"]),
        name=arm.get("vector_name", arm["arm"]),
        query_prefix=arm.get("query_prefix", ""),
        document_prefix=arm.get("document_prefix", ""),
    )
    rss_model = _rss_mb()
    fabric = MemoryFabric(config, embedder=embedder)
    rss_fabric = _rss_mb()
    try:
        rows = fabric.con.execute(
            "SELECT id, content, content_hash FROM memory_record "
            "WHERE tombstoned = 0 AND status IN ('active', 'disputed') ORDER BY id"
        ).fetchall()
        record_ids = [str(row["id"]) for row in rows]
        texts = [str(row["content"]) for row in rows]
        hashes = [str(row["content_hash"]) for row in rows]
        if len(record_ids) != 6103:
            raise RuntimeError(f"expected 6103 records, got {len(record_ids)}")

        embed_seconds = 0.0
        store_seconds = 0.0
        if arm["vectors"] == "new":
            checkpoint = work / "_candidate_vectors.npy"
            checkpoint_meta = work / "_candidate_vectors.json"
            done = 0
            prior_seconds = 0.0
            if checkpoint.exists() and checkpoint_meta.exists():
                meta = json.loads(checkpoint_meta.read_text(encoding="utf-8"))
                if int(meta.get("total", 0)) == len(texts):
                    done = int(meta.get("done", 0))
                    prior_seconds = float(meta.get("embed_seconds", 0.0))
                    print(f"{arm['arm']}: resume at {done}/{len(texts)}", flush=True)
            if done:
                vectors = np.load(checkpoint)[:done]
            else:
                vectors = np.zeros((0, int(arm["dim"])), dtype=np.float32)
            embed_started = time.perf_counter()
            batch_size = 32
            for start in range(done, len(texts), batch_size):
                parts = [vectors] if len(vectors) else []
                parts.append(embedder.embed_documents(texts[start : start + batch_size]))
                vectors = np.vstack(parts)
                done = min(start + batch_size, len(texts))
                temporary = checkpoint.with_suffix(".tmp.npy")
                np.save(temporary, vectors)
                temporary.replace(checkpoint)
                checkpoint_meta.write_text(
                    json.dumps(
                        {
                            "done": done,
                            "total": len(texts),
                            "embed_seconds": prior_seconds + time.perf_counter() - embed_started,
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                if done % 512 == 0 or done == len(texts):
                    print(
                        f"{arm['arm']}: embedded {done}/{len(texts)} in "
                        f"{prior_seconds + time.perf_counter() - embed_started:.1f}s",
                        flush=True,
                    )
            embed_seconds = prior_seconds + time.perf_counter() - embed_started
            if vectors.shape[0] != len(texts):
                raise RuntimeError(f"got {vectors.shape[0]} vectors, expected {len(texts)}")
            candidate_dir = work / "vectors" / arm["arm"]
            if candidate_dir.exists():
                shutil.rmtree(candidate_dir)
            fabric.con.execute("DELETE FROM vector_entry WHERE model = ?", (arm["arm"],))
            index = VectorIndex(work, fabric.con, arm["arm"], int(arm["dim"]))
            store_started = time.perf_counter()
            with fabric.con:
                index.upsert_many(
                    [(record_id, vectors[pos], hashes[pos]) for pos, record_id in enumerate(record_ids)]
                )
            store_seconds = time.perf_counter() - store_started
            fabric.vector = index
            fabric.retriever.vector_index = index
        else:
            index = fabric.vector
            if len(record_ids) != len(fabric.vector._matrix().record_ids):
                raise RuntimeError("the baseline vector rows do not match the records")

        for _ in range(2):
            embedder.embed_documents([texts[0]])
        warm = texts[:20]
        doc_ms = _doc_embed_timing(embedder, warm)
        timing = _search_timing(fabric, [row["question"] for row in questions])
        quality = _quality(fabric, questions)
        vector_bytes = index.path.stat().st_size
        db_bytes = (work / "memory.sqlite3").stat().st_size
        store_bytes = sum(
            item.stat().st_size
            for item in work.rglob("*")
            if item.is_file()
            and not item.name.startswith("_candidate_vectors")
        )
        rss_after = _rss_mb()
        elapsed = time.perf_counter() - started
        return {
            "ok": True,
            "arm": arm["arm"],
            "model": arm["model"],
            "dim": int(arm["dim"]),
            "vectors": arm["vectors"],
            "note": arm["note"],
            "records": len(record_ids),
            "embed_seconds": round(embed_seconds, 3),
            "store_seconds": round(store_seconds, 3),
            "total_seconds": round(elapsed, 3),
            "full_reembed_seconds": round(embed_seconds + store_seconds, 3),
            "document_embed_ms": doc_ms,
            **timing,
            "vector_bytes": vector_bytes,
            "matrix_bytes": vector_bytes,
            "db_bytes": db_bytes,
            "store_bytes": store_bytes,
            "rss_mb": {
                "before_model": rss_before,
                "after_model": rss_model,
                "after_fabric": rss_fabric,
                "after_quality": rss_after,
                "model_delta": None
                if rss_before is None or rss_model is None
                else round(rss_model - rss_before, 1),
            },
            "quality": quality,
        }
    finally:
        fabric.close()
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", action="append", choices=[row["arm"] for row in ARMS])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    questions = frozen["questions"]
    wanted = set(args.arm or [row["arm"] for row in ARMS])
    results: list[dict[str, Any]] = []
    for arm in ARMS:
        if arm["arm"] not in wanted:
            continue
        work = args.work / arm["arm"]
        started = time.perf_counter()
        try:
            result = run_arm(arm, questions, work)
        except Exception as exc:  # keep the losing arm's failure visible
            result = {
                "ok": False,
                "arm": arm["arm"],
                "model": arm["model"],
                "dim": int(arm["dim"]),
                "note": arm["note"],
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": round(time.perf_counter() - started, 3),
            }
        results.append(result)
        summary = {
            key: result.get(key)
            for key in (
                "ok", "arm", "model", "dim", "records", "full_reembed_seconds",
                "document_embed_ms", "query_embed_ms", "search_ms", "vector_bytes",
                "matrix_bytes", "store_bytes", "rss_mb", "error",
            )
        }
        if "quality" in result:
            summary["quality"] = {
                key: result["quality"][key] for key in ("same_words", "different_words")
            }
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    args.out.write_text(
        json.dumps(
            {
                "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "frozen": str(FROZEN.relative_to(ROOT)),
                "source_store": str(BASE_STORE),
                "fusion": "vector_first",
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
