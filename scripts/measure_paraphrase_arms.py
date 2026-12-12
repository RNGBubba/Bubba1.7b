"""Measure one paraphrase-retrieval arm on the frozen 40-question set.

Run one arm at a time:

    <S1 venv>/Scripts/python.exe scripts/measure_paraphrase_arms.py --arm baseline
    ... --arm weighted
    ... --arm stem
    ... --arm prf
    ... --arm rerank

The same frozen file, store, gold record ids and scoring code are used for every
arm. The output is ``data/eval/memory/paraphrase_arms.json`` and is updated in
place. Search latency includes query embedding, lexical/vector retrieval, any
second search and any rerank. It excludes model loading and gold lookup.

The fixed adoption gate is:

* different-words R@5 rises,
* same-words R@5 does not fall,
* both R@20 values do not fall,
* median search <= 150 ms and p95 search <= 250 ms on this CPU.

The last rule keeps a local assistant below a quarter of a second at p95. The
6,103-record baseline already costs more than the old 223-record 9.9 ms, so the
ceiling is set against the real store, not the small fixture. A cross-encoder
is measured against it, not excused from it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault(
    "NLTK_DATA", str(ROOT.parent / "BubbaAIv2-cache" / "nltk_data")
)

from bubba.cognition.memory.config import DEFAULT_PROJECT  # noqa: E402
from bubba.cognition.memory.embeddings import embed_query  # noqa: E402
from bubba.cognition.memory.real_store import load_real_fabric  # noqa: E402
from bubba.cognition.memory.retrieval import STOPWORDS, _content_terms  # noqa: E402

FROZEN = ROOT / "data" / "eval" / "memory" / "real_questions_frozen_2026-12-12.json"
STORE = ROOT / "real-store" / "store" / "memory.sqlite3"
OUT = ROOT / "data" / "eval" / "memory" / "paraphrase_arms.json"
RERANK_MODEL = (
    ROOT.parent
    / "BubbaAIv2-cache"
    / "rerank"
    / "fastembed"
    / "models--Xenova--ms-marco-MiniLM-L-6-v2"
    / "snapshots"
    / "a09144355adeed5f58c8ed011d209bf8ee5a1fec"
)
RERANK_QUANT_MODEL = ROOT.parent / "BubbaAIv2-cache" / "rerank" / "ms-marco-MiniLM-L-6-v2-int8.onnx"
TINY_RERANK_DIR = (
    ROOT.parent
    / "BubbaAIv2-cache"
    / "rerank"
    / "tinybert"
    / "models--Xenova--ms-marco-TinyBERT-L-2-v2"
    / "snapshots"
    / "b76bb5e1fefd66aa36cd108622d768e86c015ff1"
)
TINY_RERANK_MODEL = TINY_RERANK_DIR / "onnx" / "model_int8.onnx"
LATENCY_MEDIAN_MS = 150.0
LATENCY_P95_MS = 250.0
ARMS = (
    "baseline",
    "bge-instruction",
    "bge-union",
    "safe",
    "conditional",
    "score-fusion",
    "weighted",
    "stem",
    "synonym",
    "prf",
    "rerank",
    "rerank10",
    "rerank-tiny",
    "rerank-tiny10",
)
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SUFFIXES = (
    "ingly",
    "edly",
    "ations",
    "ation",
    "ments",
    "ment",
    "ness",
    "ing",
    "ies",
    "ied",
    "ed",
    "es",
    "s",
    "ly",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return round(ordered[index], 3)


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if not total:
        return {"questions": 0, "recall_at_5": 0.0, "recall_at_20": 0.0, "mrr": 0.0}
    return {
        "questions": total,
        "recall_at_5": round(sum(row["hit_at_5"] for row in rows) / total, 4),
        "recall_at_20": round(sum(row["hit_at_20"] for row in rows) / total, 4),
        "mrr": round(sum(row["reciprocal_rank"] for row in rows) / total, 4),
    }


def _rank(ids: list[str], gold: set[str]) -> int | None:
    return next((index for index, record_id in enumerate(ids, start=1) if record_id in gold), None)


def _stem_key(word: str) -> str:
    value = word.casefold()
    if len(value) <= 4:
        return value
    for suffix in _SUFFIXES:
        if value.endswith(suffix) and len(value) - len(suffix) >= 4:
            value = value[: -len(suffix)]
            break
    if value.endswith("e") and len(value) > 4:
        value = value[:-1]
    return value


def _vocabulary(connection: sqlite3.Connection) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in connection.execute(
        "SELECT content FROM memory_record WHERE tombstoned = 0 AND status = 'active'"
    ):
        counts.update(word for word in _TOKEN_RE.findall(row[0].casefold()) if len(word) > 1)
    return dict(counts)


def _stem_expand(query: str, vocabulary: dict[str, int]) -> str:
    by_stem: dict[str, list[tuple[int, str]]] = {}
    for word, count in vocabulary.items():
        if word in STOPWORDS or len(word) < 4 or count < 2:
            continue
        by_stem.setdefault(_stem_key(word), []).append((count, word))
    additions: list[str] = []
    for word in _TOKEN_RE.findall(query.casefold()):
        if word in STOPWORDS or len(word) < 4 or word in additions:
            continue
        variants = sorted(by_stem.get(_stem_key(word), []), reverse=True)
        for _count, variant in variants[:2]:
            if variant != word and variant not in additions and len(additions) < 8:
                additions.append(variant)
    return " ".join([query, *additions]) if additions else query


def _synonym_expand(query: str, vocabulary: dict[str, int]) -> str:
    from nltk.corpus import wordnet as wn

    additions: list[str] = []
    for word in _TOKEN_RE.findall(query.casefold()):
        if word in STOPWORDS or len(word) < 4:
            continue
        for synset in wn.synsets(word)[:3]:
            for lemma in synset.lemmas():
                variant = lemma.name().replace("_", " ").casefold()
                if " " in variant or variant == word:
                    continue
                if variant in STOPWORDS or vocabulary.get(variant, 0) < 2:
                    continue
                if variant not in additions and len(additions) < 6:
                    additions.append(variant)
    return " ".join([query, *additions]) if additions else query


def _prf_expand(fabric: Any, query: str) -> tuple[str, list[str]]:
    seeds = fabric.search(query, limit=3)
    documents = [hit["content"] for hit in seeds]
    counts: Counter[str] = Counter()
    for document in documents:
        counts.update(
            word
            for word in _TOKEN_RE.findall(document.casefold())
            if word not in STOPWORDS and len(word) > 2 and word not in _content_terms(query)
        )
    # Terms that occur in more than one seed are stronger evidence than one
    # document's incidental word. Keep the query itself and add at most six.
    additions = [
        word
        for word, count in counts.most_common()
        if count >= 2 and word not in _TOKEN_RE.findall(query.casefold())
    ][:6]
    return (" ".join([query, *additions]) if additions else query), additions


def _score_fusion_search(fabric: Any, query: str, limit: int = 20) -> list[str]:
    lexical = fabric.lexical.search(query, limit=limit * 2, project_id=DEFAULT_PROJECT)
    vector = fabric.vector.search(
        embed_query(fabric.embedder, query),
        limit=limit * 2,
        project_id=DEFAULT_PROJECT,
    )
    lexical_max = max((score for _record_id, score in lexical), default=1.0) or 1.0
    vector_max = max((score for _record_id, score in vector), default=1.0) or 1.0
    fused: dict[str, float] = {}
    for record_id, score in vector:
        fused[record_id] = fused.get(record_id, 0.0) + 0.75 * (score / vector_max)
    for record_id, score in lexical:
        fused[record_id] = fused.get(record_id, 0.0) + 0.25 * (score / lexical_max)
    records = fabric.records.get_many(fused, project_id=DEFAULT_PROJECT)
    valid = {
        record_id
        for record_id, record in records.items()
        if not record["tombstoned"] and record["status"] in ("active", "disputed")
    }
    ordered = sorted(
        (score, record_id) for record_id, score in fused.items() if record_id in valid
    )
    ordered.reverse()
    return [record_id for _score, record_id in ordered[:limit]]


def _instruction_union_search(fabric: Any, query: str, limit: int = 20) -> list[str]:
    original = fabric.vector.search(
        embed_query(fabric.embedder, query), limit=limit * 2, project_id=DEFAULT_PROJECT
    )
    instructed = fabric.vector.search(
        embed_query(fabric.embedder, BGE_QUERY_INSTRUCTION + query),
        limit=limit * 2,
        project_id=DEFAULT_PROJECT,
    )
    lexical = fabric.lexical.search(query, limit=limit * 2, project_id=DEFAULT_PROJECT)
    fused: dict[str, float] = {}
    for rank, (record_id, _score) in enumerate(original, start=1):
        fused[record_id] = fused.get(record_id, 0.0) + 2.0 / (60.0 + rank)
    for rank, (record_id, _score) in enumerate(instructed, start=1):
        fused[record_id] = fused.get(record_id, 0.0) + 1.0 / (60.0 + rank)
    for rank, (record_id, _score) in enumerate(lexical, start=1):
        fused[record_id] = fused.get(record_id, 0.0) + 1.0 / (60.0 + rank)
    records = fabric.records.get_many(fused, project_id=DEFAULT_PROJECT)
    valid = {
        record_id
        for record_id, record in records.items()
        if not record["tombstoned"] and record["status"] in ("active", "disputed")
    }
    ordered = sorted(
        (score, record_id) for record_id, score in fused.items() if record_id in valid
    )
    ordered.reverse()
    return [record_id for _score, record_id in ordered[:limit]]


def _weighted_search(fabric: Any, query: str, limit: int = 20) -> list[str]:
    lexical = fabric.lexical.search(query, limit=limit * 2, project_id=DEFAULT_PROJECT)
    vector = fabric.vector.search(
        embed_query(fabric.embedder, query),
        limit=limit * 2,
        project_id=DEFAULT_PROJECT,
    )
    fused: dict[str, float] = {}
    for rank, (record_id, _score) in enumerate(vector, start=1):
        fused[record_id] = fused.get(record_id, 0.0) + 2.0 / (60.0 + rank)
    for rank, (record_id, _score) in enumerate(lexical, start=1):
        fused[record_id] = fused.get(record_id, 0.0) + 1.0 / (60.0 + rank)
    records = fabric.records.get_many(fused, project_id=DEFAULT_PROJECT)
    valid = {
        record_id
        for record_id, record in records.items()
        if not record["tombstoned"] and record["status"] in ("active", "disputed")
    }
    ordered = sorted(
        (score, record_id) for record_id, score in fused.items() if record_id in valid
    )
    ordered.reverse()
    return [record_id for _score, record_id in ordered[:limit]]


class CrossEncoder:
    def __init__(
        self, model_dir: Path, model_path: Path | None = None, *, threads: int = 2
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(threads))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path or (model_dir / "onnx" / "model.onnx")),
            options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.model_path = str(model_path or (model_dir / "onnx" / "model.onnx"))

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        encodings = self.tokenizer.encode_batch([(query, document) for document in documents])
        width = max(len(encoding.ids) for encoding in encodings)
        ids = []
        masks = []
        types = []
        for encoding in encodings:
            padding = width - len(encoding.ids)
            ids.append(encoding.ids + [0] * padding)
            masks.append(encoding.attention_mask + [0] * padding)
            types.append(encoding.type_ids + [0] * padding)
        import numpy as np

        feeds: dict[str, Any] = {
            "input_ids": np.asarray(ids, dtype=np.int64),
            "attention_mask": np.asarray(masks, dtype=np.int64),
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.asarray(types, dtype=np.int64)
        output = self.session.run(None, feeds)[0]
        return [float(value) for value in np.asarray(output).reshape(-1)]


def _arm_ids(
    arm: str,
    fabric: Any,
    query: str,
    vocabulary: dict[str, int] | None,
    reranker: CrossEncoder | None,
) -> tuple[list[str], dict[str, Any]]:
    if arm == "baseline":
        return [hit["record_id"] for hit in fabric.search(query, limit=20)], {}
    if arm == "bge-instruction":
        from dataclasses import replace

        from bubba.cognition.memory.retrieval import Retriever

        class InstructionEmbedder:
            name = fabric.embedder.name
            dim = fabric.embedder.dim

            def embed_query(self, text: str) -> Any:
                return fabric.embedder.embed_query(BGE_QUERY_INSTRUCTION + text)

            def embed_documents(self, texts: list[str]) -> Any:
                return fabric.embedder.embed_documents(texts)

            def embed(self, texts: list[str]) -> Any:
                return fabric.embedder.embed(texts)

        retriever = Retriever(
            replace(fabric.config, fusion="vector_first"),
            fabric.records,
            fabric.lexical,
            InstructionEmbedder(),
            connection=fabric.con,
            vector_index=fabric.vector,
        )
        return [hit.record_id for hit in retriever.search(query, limit=20)], {
            "instruction": BGE_QUERY_INSTRUCTION.strip()
        }
    if arm == "bge-union":
        return _instruction_union_search(fabric, query, limit=20), {
            "fusion": "original2:instruction1:lexical1"
        }
    if arm == "score-fusion":
        return _score_fusion_search(fabric, query, limit=20), {
            "fusion": "vector0.75:lexical0.25"
        }
    if arm in ("safe", "conditional"):
        from dataclasses import replace

        from bubba.cognition.memory.retrieval import Retriever

        # The procedure prepend is not part of this ranking comparison. Use
        # the same retriever with only the fusion flag replaced.
        retriever = Retriever(
            replace(fabric.config, fusion=arm),
            fabric.records,
            fabric.lexical,
            fabric.embedder,
            connection=fabric.con,
            vector_index=fabric.vector,
        )
        return [hit.record_id for hit in retriever.search(query, limit=20)], {
            "fusion": arm
        }
    if arm == "weighted":
        return _weighted_search(fabric, query, limit=20), {"fusion": "vector2:lexical1"}
    if arm == "stem":
        assert vocabulary is not None
        expanded = _stem_expand(query, vocabulary)
        return [hit["record_id"] for hit in fabric.search(expanded, limit=20)], {
            "expanded": expanded
        }
    if arm == "synonym":
        assert vocabulary is not None
        confidence = fabric.retriever.conditional_confidence(query)
        if confidence["confident"]:
            expanded = query
        else:
            expanded = _synonym_expand(query, vocabulary)
        return [hit["record_id"] for hit in fabric.search(expanded, limit=20)], {
            "expanded": expanded,
            "lexical_confident": confidence["confident"],
        }
    if arm == "prf":
        expanded, additions = _prf_expand(fabric, query)
        return [hit["record_id"] for hit in fabric.search(expanded, limit=20)], {
            "expanded": expanded,
            "additions": additions,
        }
    if arm in ("rerank", "rerank10", "rerank-tiny", "rerank-tiny10"):
        assert reranker is not None
        tiny = arm.startswith("rerank-tiny")
        candidate_limit = 20 if arm in ("rerank10", "rerank-tiny", "rerank-tiny10") else 40
        candidates = fabric.search(query, limit=candidate_limit)
        bounded = arm in ("rerank10", "rerank-tiny10")
        scored = candidates[:10] if bounded else candidates
        scores = reranker.score(query, [hit["content"] for hit in scored])
        order = sorted(range(len(scored)), key=lambda index: scores[index], reverse=True)
        ranked = [scored[index] for index in order]
        if bounded:
            ranked.extend(candidates[10:])
        return [hit["record_id"] for hit in ranked[:20]], {
            "candidates": len(candidates),
            "scored": len(scored),
            "model": reranker.model_path,
        }
    raise ValueError(f"unknown arm: {arm}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--exact-vector",
        action="store_true",
        help="use the old per-query shard path instead of the cached exact matrix",
    )
    parser.add_argument(
        "--rerank-threads",
        type=int,
        default=2,
        help="ONNX intra-op threads for a cross-encoder arm",
    )
    args = parser.parse_args()
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    frozen = json.loads(args.frozen.read_text(encoding="utf-8"))
    if frozen["store_sha256"] != _sha256(STORE):
        raise SystemExit("the store changed since the set was frozen")
    questions = frozen["questions"]
    before = _sha256(STORE)
    fabric, config = load_real_fabric(ROOT)
    if args.exact_vector:
        fabric.vector.matrix_cache_enabled = False
    if args.arm == "rerank":
        reranker = CrossEncoder(RERANK_MODEL, threads=args.rerank_threads)
    elif args.arm == "rerank10":
        reranker = CrossEncoder(
            RERANK_MODEL, RERANK_QUANT_MODEL, threads=args.rerank_threads
        )
    elif args.arm in ("rerank-tiny", "rerank-tiny10"):
        reranker = CrossEncoder(
            TINY_RERANK_DIR, TINY_RERANK_MODEL, threads=args.rerank_threads
        )
    else:
        reranker = None
    vocabulary = (
        _vocabulary(fabric.con) if args.arm in ("stem", "synonym") else None
    )
    load_seconds = 0.0
    started = time.perf_counter()
    try:
        # Warm the encoder and the SQLite page cache. These calls are not timed.
        for _ in range(3):
            fabric.search("memory store", limit=1)
        if reranker is not None:
            warm = [hit["content"] for hit in fabric.search("memory store", limit=3)]
            reranker.score("warm the reranker", warm[:3])
        load_seconds = time.perf_counter() - started
        rows: list[dict[str, Any]] = []
        times: list[float] = []
        for question in questions:
            gold = set(question["gold_ids"])
            start = time.perf_counter()
            ids, extra = _arm_ids(args.arm, fabric, question["question"], vocabulary, reranker)
            times.append((time.perf_counter() - start) * 1000.0)
            rank = _rank(ids, gold)
            rows.append(
                {
                    "id": question["id"],
                    "split": question["split"],
                    "rank": rank,
                    "ranked": ids,
                    "hit_at_5": rank is not None and rank <= 5,
                    "hit_at_20": rank is not None and rank <= 20,
                    "reciprocal_rank": round(1.0 / rank, 4) if rank else 0.0,
                    **extra,
                }
            )
        same = [row for row in rows if row["split"] == "same_words"]
        different = [row for row in rows if row["split"] == "different_words"]
        counts = {
            "records": int(
                fabric.con.execute(
                    "SELECT COUNT(*) FROM memory_record WHERE tombstoned = 0"
                ).fetchone()[0]
            ),
            "active": int(
                fabric.con.execute(
                    "SELECT COUNT(*) FROM memory_record "
                    "WHERE tombstoned = 0 AND status = 'active'"
                ).fetchone()[0]
            ),
            "bge_rows": int(
                fabric.con.execute(
                    "SELECT COUNT(*) FROM vector_entry WHERE model = ?",
                    (fabric.embedder.name,),
                ).fetchone()[0]
            ),
        }
    finally:
        fabric.close()
    after = _sha256(STORE)
    if before != after:
        raise SystemExit("the measurement changed the store")
    result = {
        "ok": True,
        "arm": args.arm,
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "frozen": str(args.frozen),
        "frozen_sha256": _sha256(args.frozen),
        "store": str(config.db_path),
        "store_sha256": before,
        "counts": counts,
        "load_seconds": round(load_seconds, 3),
        "latency_ms": {
            "count": len(times),
            "median": _percentile(times, 0.5),
            "p95": _percentile(times, 0.95),
        },
        "budget_ms": {"median": LATENCY_MEDIAN_MS, "p95": LATENCY_P95_MS},
        "overall": _metrics(rows),
        "same_words": _metrics(same),
        "different_words": _metrics(different),
        "questions": rows,
    }
    payload = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {
        "ok": False,
        "arms": {},
        "budget_ms": {"median": LATENCY_MEDIAN_MS, "p95": LATENCY_P95_MS},
    }
    payload["ok"] = True
    payload["when"] = result["when"]
    payload["frozen"] = {
        "path": str(args.frozen),
        "sha256": result["frozen_sha256"],
        "store": str(STORE),
        "store_sha256": before,
        "questions": len(questions),
    }
    payload.setdefault("arms", {})[args.arm] = result
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "arm": args.arm,
                "load_seconds": result["load_seconds"],
                "latency_ms": result["latency_ms"],
                "overall": result["overall"],
                "same_words": result["same_words"],
                "different_words": result["different_words"],
                "out": str(args.out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
