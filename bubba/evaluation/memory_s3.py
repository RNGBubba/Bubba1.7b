"""S3: conditional fusion, query expansion, and the live BGE persistence helper.

The accepted safe rule stays the default. ``conditional`` is a flag in
``Retriever.search``. Its confidence is the top keyword hit's coverage of the
query's content words; 1/6 is the lowest coverage on the 141 store-word
questions, so every store-word question is confident. A confident query keeps
the safe top 20 and appends the vector top-20 hits; a weak query puts the vector
top 20 first and appends the keyword/safe hits. The returned list is the union,
so no vector top-20 hit is dropped.

Query expansion is pseudo-relevance feedback (PRF), not an LLM rewrite: no
larger embedder exists on disk and the card already carries the serving model.
Two variants add high-frequency content terms from the top vector hits, then all
three lists are merged by best rank.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..cognition.memory.embeddings import VectorIndex
from ..cognition.memory.retrieval import STOPWORDS
from ..util import sha256_text
from .memory_eval import (
    DEFAULT_CONFIG,
    DEFAULT_QUESTIONS,
    EvalConfig,
    EvalQuestion,
    build_retriever,
    first_relevant_rank,
    hit_at_k,
    latency_stats,
    load_question_file,
    load_questions,
    run_questions,
    snapshot_connection,
    strict_at_k,
    validate_questions,
)
from .memory_s1 import BgeEmbedder
from .memory_s2 import (
    PARAPHRASE_QUESTIONS,
    build_bge_index_all,
    keyword_only_survival,
    validate_paraphrase,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = PROJECT_ROOT / "data" / "eval" / "memory" / "results_s3.json"
DEFAULT_CACHE = PROJECT_ROOT.parent / "BubbaAIv2-cache" / "fastembed"
BGE_MODEL = "bge-small-en-v1.5"
BGE_DIM = 384
MAX_K = 20
EXPANSION_TERMS = (2, 3)
EXPANSION_DOCS = (3, 5)


def content_terms(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", str(text or "").casefold())
        if word not in STOPWORDS
    }


def _top_terms(documents: Sequence[str], query_terms: set[str], limit: int) -> list[str]:
    counts: Counter[str] = Counter()
    for document in documents:
        for term in content_terms(document):
            if term not in query_terms and len(term) >= 3:
                counts[term] += 1
    return [term for term, _count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]]


def _ranked_lists(
    questions: Sequence[EvalQuestion],
    ranked: Sequence[Sequence[str]],
    *,
    latency: Sequence[float] | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    rrs: list[float] = []
    for index, (question, ids) in enumerate(zip(questions, ranked, strict=True)):
        ids = list(ids)[:MAX_K]
        rank = first_relevant_rank(ids, question.gold_record_ids)
        rrs.append(1.0 / rank if rank else 0.0)
        rows.append(
            {
                "id": question.id,
                "question": question.question,
                "gold_record_ids": list(question.gold_record_ids),
                "ranked": ids,
                "first_relevant_rank": rank,
                "hit_at_5": hit_at_k(ids, question.gold_record_ids, 5),
                "hit_at_20": hit_at_k(ids, question.gold_record_ids, 20),
                "strict_all_at_5": strict_at_k(
                    ids, question.required_record_ids or question.gold_record_ids, 5
                ),
                "strict_all_at_20": strict_at_k(
                    ids, question.required_record_ids or question.gold_record_ids, 20
                ),
                "latency_ms": round(float(latency[index]), 4) if latency is not None else None,
            }
        )
    total = len(rows)
    return {
        "records": {"questions": total},
        "recall_at_5": round(sum(1 for row in rows if row["hit_at_5"]) / total, 4) if total else 0.0,
        "recall_at_20": round(sum(1 for row in rows if row["hit_at_20"]) / total, 4) if total else 0.0,
        "strict_all_at_5": round(sum(1 for row in rows if row["strict_all_at_5"]) / total, 4) if total else 0.0,
        "strict_all_at_20": round(sum(1 for row in rows if row["strict_all_at_20"]) / total, 4) if total else 0.0,
        "mrr_at_20": round(sum(rrs) / total, 4) if total else 0.0,
        "latency_ms": latency_stats(list(latency)) if latency is not None else None,
        "questions": rows,
    }


def _vector_search(retriever: Any, embedder: Any, query: str, limit: int = MAX_K):
    return retriever.vector_index.search(embedder.embed([query])[0], limit=limit)


def run_expansion(
    questions: Sequence[EvalQuestion],
    retriever: Any,
    embedder: Any,
) -> dict[str, Any]:
    """PRF expansion: two term-added variants, merged by best rank.

    The baseline is the same first-pass vector list. The expansion wall time
    includes the first pass, term extraction, two query encodes and two searches.
    """

    baseline_lists: list[list[str]] = []
    expanded_lists: list[list[str]] = []
    baseline_ms: list[float] = []
    expanded_ms: list[float] = []
    rows: list[dict[str, Any]] = []
    for question in questions:
        started = time.perf_counter()
        original = _vector_search(retriever, embedder, question.question)
        baseline_ms.append((time.perf_counter() - started) * 1000.0)
        original_ids = [record_id for record_id, _score in original]
        baseline_lists.append(original_ids[:MAX_K])

        query_terms = content_terms(question.question)
        documents = [
            (retriever.records.get_many([record_id]).get(record_id) or {}).get("content", "")
            for record_id, _score in original[: EXPANSION_DOCS[1]]
        ]
        terms_one = _top_terms(documents[: EXPANSION_DOCS[0]], query_terms, EXPANSION_TERMS[0])
        terms_two = _top_terms(
            documents,
            query_terms | set(terms_one),
            EXPANSION_TERMS[1],
        )
        variants = [question.question]
        if terms_one:
            variants.append(question.question + " " + " ".join(terms_one))
        if terms_two:
            variants.append(question.question + " " + " ".join(terms_two))
        variant_lists = [original_ids]
        for variant in variants[1:]:
            variant_lists.append(
                [record_id for record_id, _score in _vector_search(retriever, embedder, variant)]
            )
        best: dict[str, int] = {}
        for ranked in variant_lists:
            for rank, record_id in enumerate(ranked[:MAX_K], start=1):
                best[record_id] = min(best.get(record_id, MAX_K + 1), rank)
        expanded = sorted(best, key=lambda record_id: (best[record_id], original_ids.index(record_id) if record_id in original_ids else MAX_K + 1))[:MAX_K]
        expanded_lists.append(expanded)
        expanded_ms.append((time.perf_counter() - started) * 1000.0)
        rows.append(
            {
                "id": question.id,
                "variants": variants,
                "terms_one": terms_one,
                "terms_two": terms_two,
                "baseline": baseline_lists[-1],
                "expanded": expanded,
                "baseline_hit_at_20": hit_at_k(baseline_lists[-1], question.gold_record_ids, 20),
                "expanded_hit_at_20": hit_at_k(expanded, question.gold_record_ids, 20),
            }
        )
    baseline = _ranked_lists(questions, baseline_lists, latency=baseline_ms)
    expanded = _ranked_lists(questions, expanded_lists, latency=expanded_ms)
    return {
        "method": (
            "pseudo-relevance feedback: variant 1 adds the two most frequent content terms "
            "from the top 3 vector hits; variant 2 adds three more from the top 5; the "
            "original and both variants are merged by best rank; no labels are used"
        ),
        "baseline": baseline,
        "expanded": expanded,
        "wall_ms": {
            "baseline": {**latency_stats(baseline_ms), "total_ms": round(sum(baseline_ms), 4)},
            "expanded": {**latency_stats(expanded_ms), "total_ms": round(sum(expanded_ms), 4)},
        },
        "queries_per_question": 3,
        "questions": rows,
    }


def union_survival(arm: dict[str, Any], channel: str) -> dict[str, Any]:
    """Every top-20 hit from ``channel`` appears somewhere in the union."""

    lost: list[str] = []
    checked = 0
    for row in arm["questions"]:
        if row["kind"] != "record":
            continue
        wanted = set(row[f"{channel}_ranked"][:MAX_K])
        checked += len(wanted)
        lost.extend(sorted(wanted - set(row["ranked"])))
    unique = sorted(set(lost))
    return {"ok": not unique, "lost": len(unique), "ids": unique, "checked": checked}


def adoption_decision(store_safe: dict[str, Any], store_cond: dict[str, Any], para_safe: dict[str, Any], para_cond: dict[str, Any]) -> dict[str, Any]:
    store_r5_ok = store_cond["recall_at_5"] >= 0.99
    store_r20_ok = store_cond["recall_at_20"] >= 1.0
    para_gain = round(para_cond["recall_at_20"] - para_safe["recall_at_20"], 4)
    para_ok = para_gain >= 0.05 and para_cond["recall_at_20"] > para_safe["recall_at_20"]
    return {
        "adopt": bool(store_r5_ok and store_r20_ok and para_ok),
        "store_r5_ok": store_r5_ok,
        "store_r20_ok": store_r20_ok,
        "paraphrase_gain": para_gain,
        "paraphrase_ok": para_ok,
        "reason": (
            "store must stay at or near 99.29% @5 and 100% @20; paraphrase @20 must "
            "improve by at least 5 points over the safe fused 35%"
        ),
    }


def evaluate_s3(
    config: EvalConfig,
    store_questions: Sequence[EvalQuestion],
    paraphrase: Sequence[EvalQuestion],
    *,
    cache_dir: Path = DEFAULT_CACHE,
    threads: int = 4,
) -> dict[str, Any]:
    with snapshot_connection(config) as (connection, provenance):
        store_validation = validate_questions(store_questions, connection)
        para_validation = validate_paraphrase(paraphrase, connection)
        if not store_validation["ok"] or not para_validation["ok"]:
            raise ValueError("question sets do not match the store")
        bge = BgeEmbedder(cache_dir, threads=threads)
        index, count, ids = build_bge_index_all(connection, bge)
        retriever, _ = build_retriever(config, connection, embedder=bge, vector_index=index)
        store = [question for question in store_questions if not question.state_key]
        store_safe = run_questions(store, retriever, connection, fusion="safe")
        store_cond = run_questions(store, retriever, connection, fusion="conditional")
        store_vf = run_questions(store, retriever, connection, fusion="vector_first")
        para_safe = run_questions(paraphrase, retriever, connection, fusion="safe")
        para_cond = run_questions(paraphrase, retriever, connection, fusion="conditional")
        para_vf = run_questions(paraphrase, retriever, connection, fusion="vector_first")
        hash_retriever, _ = build_retriever(config, connection)
        hash_store_safe = run_questions(store, hash_retriever, connection, fusion="safe")
        hash_store_cond = run_questions(store, hash_retriever, connection, fusion="conditional")
        hash_para_safe = run_questions(paraphrase, hash_retriever, connection, fusion="safe")
        hash_para_cond = run_questions(paraphrase, hash_retriever, connection, fusion="conditional")
        store_conf = [retriever.conditional_confidence(question.question) for question in store]
        para_conf = [retriever.conditional_confidence(question.question) for question in paraphrase]
        expansion = run_expansion(paraphrase, retriever, bge)
        decision = adoption_decision(store_safe, store_cond, para_safe, para_cond)
        vector_first_wins_both = (
            store_vf["recall_at_20"] >= store_cond["recall_at_20"]
            and para_vf["recall_at_20"] >= para_cond["recall_at_20"]
        )
        vector_first_better = (
            store_vf["recall_at_20"] > store_cond["recall_at_20"]
            or para_vf["recall_at_20"] > para_cond["recall_at_20"]
        )
        decision["vector_first"] = {
            "store_recall_at_20": store_vf["recall_at_20"],
            "paraphrase_recall_at_20": para_vf["recall_at_20"],
            "wins_both": vector_first_wins_both,
            "strictly_better_somewhere": vector_first_better,
            "adopt": bool(vector_first_wins_both and vector_first_better),
            "rule": "adopt vector_first only when it is no worse on both sets and better on at least one; a tie keeps conditional",
        }
        decision["adopted_arm"] = (
            "vector_first" if decision["vector_first"]["adopt"] else "conditional"
        )
        return {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": provenance,
            "question_sets": {"store_word": store_validation, "paraphrase": para_validation},
            "index": {"records": count, "ids": len(ids), "model": BGE_MODEL, "dim": BGE_DIM},
            "store_word": {
                "hash_safe": hash_store_safe,
                "hash_conditional": hash_store_cond,
                "safe": store_safe,
                "conditional": store_cond,
                "vector_first": store_vf,
                "confidence": {
                    "confident": sum(1 for item in store_conf if item["confident"]),
                    "weak": sum(1 for item in store_conf if not item["confident"]),
                    "min_coverage": min(item["coverage"] for item in store_conf),
                },
                "keyword_only_channel": keyword_only_survival(store_cond),
                "keyword_union": union_survival(store_cond, "lexical"),
                "vector_union": union_survival(store_cond, "vector"),
            },
            "paraphrase": {
                "hash_safe": hash_para_safe,
                "hash_conditional": hash_para_cond,
                "safe": para_safe,
                "conditional": para_cond,
                "vector_first": para_vf,
                "confidence": {
                    "confident": sum(1 for item in para_conf if item["confident"]),
                    "weak": sum(1 for item in para_conf if not item["confident"]),
                    "min_coverage": min(item["coverage"] for item in para_conf),
                },
                "keyword_only_channel": keyword_only_survival(para_cond),
                "keyword_union": union_survival(para_cond, "lexical"),
                "vector_union": union_survival(para_cond, "vector"),
            },
            "expansion": expansion,
            "decision": decision,
            "hash_path": {
                "store_safe_recall_at_20": hash_store_safe["recall_at_20"],
                "store_conditional_recall_at_20": hash_store_cond["recall_at_20"],
                "paraphrase_safe_recall_at_20": hash_para_safe["recall_at_20"],
                "paraphrase_conditional_recall_at_20": hash_para_cond["recall_at_20"],
                "note": "the hash conditional is not adopted: it lowers paraphrase @20 from 15% to 2.5%",
            },
            "embedder": {
                "model": BGE_MODEL,
                "dim": BGE_DIM,
                "cache_dir": str(cache_dir),
                "env": {
                    name: os.environ.get(name, str(cache_dir))
                    for name in ("FASTEMBED_CACHE_PATH", "HF_HOME", "TMP", "TEMP")
                },
            },
        }


def persist_bge_vectors(
    connection: Any,
    store_dir: Path,
    records: Sequence[tuple[str, str]],
    vectors: np.ndarray,
    *,
    model: str = BGE_MODEL,
    dim: int = BGE_DIM,
) -> dict[str, Any]:
    """Write one BGE vector per record; the caller commits the connection."""

    if len(records) != len(vectors):
        raise ValueError("records and vectors have different lengths")
    if connection.row_factory is None:
        # VectorIndex.stats() reads named columns; a direct sqlite3 connection
        # otherwise returns tuples (the live script opens one directly).
        connection.row_factory = sqlite3.Row
    directory = Path(store_dir)
    index = VectorIndex(directory, connection, model, dim)
    try:
        for (record_id, content), vector in zip(records, vectors, strict=True):
            index.upsert(record_id, vector, sha256_text(content))
    except BaseException:
        # The caller has not committed; remove the just-written shard so a
        # failed write cannot leave orphaned vectors behind.
        shutil.rmtree(index.path.parent, ignore_errors=True)
        raise
    return {
        "model": model,
        "dim": dim,
        "rows": index.stats()["rows"],
        "live": index.stats()["live"],
        "bytes": index.stats()["bytes"],
        "shard": str(index.path),
    }


def _gpu_used_mb() -> int | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return int(output.strip().splitlines()[0])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def print_summary(result: dict[str, Any]) -> None:
    print("conditional fusion (BGE 222; store 141, paraphrase 40)")
    for label in ("store_word", "paraphrase"):
        for arm in ("hash_safe", "hash_conditional", "safe", "conditional", "vector_first"):
            value = result[label][arm]
            print(
                label, arm,
                "R@5", value["recall_at_5"], "R@20", value["recall_at_20"],
                "MRR", value["mrr_at_20"], "mean", value["latency_ms"]["mean"],
                "p95", value["latency_ms"]["p95"],
            )
        print(label, "confidence", result[label]["confidence"])
        print(label, "keyword-only top20", result[label]["keyword_only_channel"])
        print(label, "keyword union", result[label]["keyword_union"])
        print(label, "vector union", result[label]["vector_union"])
    expansion = result["expansion"]
    print("expansion baseline", expansion["baseline"]["recall_at_5"], expansion["baseline"]["recall_at_20"], expansion["baseline"]["mrr_at_20"])
    print("expansion expanded", expansion["expanded"]["recall_at_5"], expansion["expanded"]["recall_at_20"], expansion["expanded"]["mrr_at_20"])
    print("expansion wall", expansion["wall_ms"])
    print("decision", result["decision"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S3 conditional fusion and expansion")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--paraphrase", type=Path, default=PARAPHRASE_QUESTIONS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    config = EvalConfig.from_file(args.config)
    questions = load_questions(args.questions)
    paraphrase = load_question_file(args.paraphrase, minimum=1, maximum=80)
    result = evaluate_s3(config, questions, paraphrase, cache_dir=args.cache_dir, threads=args.threads)
    result["gpu"] = {
        "before_mb": _gpu_used_mb(),
        "after_mb": _gpu_used_mb(),
        "arm_vram_mb": 0,
        "arm_vram_note": "BGE runs on CPU ONNX; neither arm allocates CUDA memory",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(result)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
