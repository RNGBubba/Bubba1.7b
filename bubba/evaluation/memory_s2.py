"""S2: re-embed the 49 old records, the 40 no-shared paraphrase questions, and a reranker.

The S1 BGE index covered only the 173 records with an active vector. The 49
records written on 2026-12-06 stayed keyword-only, and the one S1 failure was
one of them. S2 embeds all 222 active records in an in-memory BGE index on the
same snapshot, so the 49 become visible to the real embedder without writing a
single byte to the live store.

It also measures a new 40-question paraphrase set. Each question targets one of
the 49 old records, uses no content word or 4-gram from that record, and has no
record identifier. The question set is a separate table and is never mixed with
the 141 store-word questions.

The reranker is ``Xenova/ms-marco-MiniLM-L-6-v2`` on ONNX Runtime through
FastEmbed, 0.08 GB, Apache-2.0. It takes the fused top 20 and reorders it. The
top-20 membership is unchanged, so the keyword-only survival rule is checked by
the same set. The reranker ships only when it raises recall@5 or MRR on both
sets, keeps every keyword-only hit, stays under 170 ms mean and 250 ms p95, and
is not worse than S1 on the store-word set.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from ..cognition.memory.retrieval import Hit, Retriever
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
from .memory_s1 import (
    ACTIVE_VECTOR_MODEL,
    CACHE_ENV,
    CHECKPOINT,
    MODEL_DIM,
    MODEL_NAME,
    BgeEmbedder,
    NumpyVectorIndex,
    build_bge_index,
    check_legacy,
    directory_size,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAPHRASE_QUESTIONS = PROJECT_ROOT / "data" / "eval" / "memory" / "questions_paraphrase.jsonl"
DEFAULT_OUT = PROJECT_ROOT / "data" / "eval" / "memory" / "results_s2.json"
DEFAULT_S0 = PROJECT_ROOT / "data" / "eval" / "memory" / "results_s0.json"
DEFAULT_S1 = PROJECT_ROOT / "data" / "eval" / "memory" / "results_s1.json"
DEFAULT_CACHE = Path(os.environ.get("BUBBA_S2_CACHE") or "E:/BubbaAIv2-cache/fastembed")
DEFAULT_RERANK_CACHE = Path(os.environ.get("BUBBA_S2_RERANK_CACHE") or "E:/BubbaAIv2-cache/rerank")
OLD_VECTOR_MODEL = "hashing-1024"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
RERANK_LICENSE = "apache-2.0"
RERANK_SIZE_GB = 0.08
RERANK_MEAN_LIMIT_MS = 170.0
RERANK_P95_LIMIT_MS = 250.0
MAX_K = 20
METRICS = (
    "recall_at_5",
    "recall_at_20",
    "strict_all_at_5",
    "strict_all_at_20",
    "mrr_at_20",
    "failed_at_20",
)
IMPROVEMENT_METRICS = ("recall_at_5", "recall_at_20", "strict_all_at_20", "mrr_at_20")

STOPWORDS = frozenset(
    """
    a an the of to in on at by for with from and or but not no as if then than so such
    this that these those it its can could will would should may might must each every
    some any more most other into over under after before between through during without
    within about against across per via how what when where which who whom whose why many
    much do does did is are was were be been being have has had also only just very one
    two
    """.split()
)


# -- record scope -----------------------------------------------------------


def old_only_ids(connection: Any) -> list[str]:
    """The 49 active records with no active vector, in a stable order."""

    return [
        str(row["id"])
        for row in connection.execute(
            """
            SELECT id FROM memory_record r
            WHERE r.tombstoned = 0
              AND NOT EXISTS (
                SELECT 1 FROM vector_entry v
                WHERE v.record_id = r.id AND v.model = ?
              )
            ORDER BY r.id
            """,
            (ACTIVE_VECTOR_MODEL,),
        )
    ]


def all_active_ids(connection: Any) -> list[str]:
    """All active and disputed records, not only those with an active vector."""

    return [
        str(row["id"])
        for row in connection.execute(
            "SELECT id FROM memory_record"
            " WHERE tombstoned = 0 AND status IN ('active', 'disputed') ORDER BY id"
        )
    ]


def build_bge_index_all(
    connection: Any, embedder: Any
) -> tuple[NumpyVectorIndex, int, list[str]]:
    """Embed every active record, including the 49 without an active vector."""

    ids = all_active_ids(connection)
    if not ids:
        raise RuntimeError("the store has no active records")
    placeholders = ", ".join("?" for _ in ids)
    rows = {
        str(row["id"]): str(row["content"])
        for row in connection.execute(
            f"SELECT id, content FROM memory_record WHERE id IN ({placeholders})",
            ids,
        )
        if str(row["content"] or "").strip()
    }
    usable = [record_id for record_id in ids if record_id in rows]
    if not usable:
        raise RuntimeError("no active record has text to embed")
    matrix = embedder.embed([rows[record_id] for record_id in usable])
    return NumpyVectorIndex(usable, matrix), len(usable), usable


def text_availability(connection: Any) -> dict[str, int]:
    old = old_only_ids(connection)
    if not old:
        return {"old_only": 0, "with_text": 0, "without_text": 0}
    placeholders = ", ".join("?" for _ in old)
    rows = {
        str(row["id"]): str(row["content"] or "")
        for row in connection.execute(
            f"SELECT id, content FROM memory_record WHERE id IN ({placeholders})", old
        )
    }
    with_text = sum(1 for record_id in old if rows.get(record_id, "").strip())
    return {"old_only": len(old), "with_text": with_text, "without_text": len(old) - with_text}


# -- paraphrase screen ------------------------------------------------------


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").casefold())


def content_words(text: str) -> set[str]:
    return {word for word in words(text) if word not in STOPWORDS}


def ngrams(tokens: Sequence[str], size: int) -> set[tuple[str, ...]]:
    return {
        tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1)
    }


def _record_text(connection: Any, record_id: str) -> str:
    row = connection.execute(
        "SELECT content FROM memory_record WHERE id = ? AND tombstoned = 0", (record_id,)
    ).fetchone()
    return str(row["content"] or "") if row is not None else ""


def paraphrase_screen(questions: Sequence[EvalQuestion], connection: Any) -> dict[str, Any]:
    """Every question must target one old-only record and share no wording with it."""

    errors: list[str] = []
    targets: list[str] = []
    old = set(old_only_ids(connection))
    for question in questions:
        if question.state_key:
            errors.append(f"{question.id}: a paraphrase question must be a record question")
            continue
        if len(question.gold_record_ids) != 1:
            errors.append(f"{question.id}: a paraphrase question needs exactly one gold record")
            continue
        target = question.gold_record_ids[0]
        targets.append(target)
        if target not in old:
            errors.append(f"{question.id}: target {target} is not one of the 49 old records")
            continue
        content = _record_text(connection, target)
        if not content.strip():
            errors.append(f"{question.id}: target {target} has no text to paraphrase")
            continue
        shared = content_words(question.question) & content_words(content)
        if shared:
            errors.append(f"{question.id}: question shares content words {sorted(shared)} with the target")
        copied = ngrams(words(question.question), 4) & ngrams(words(content), 4)
        if copied:
            errors.append(f"{question.id}: question copies a 4-gram from the target: {sorted(copied)[:3]}")
        if "rec_" in question.question.casefold():
            errors.append(f"{question.id}: question contains a record identifier")
        if not question.question.strip():
            errors.append(f"{question.id}: question is empty")
    return {
        "ok": not errors,
        "errors": errors,
        "count": len(questions),
        "distinct_targets": len(set(targets)),
        "old_only_count": len(old),
        "targets": targets,
    }


def validate_paraphrase(questions: Sequence[EvalQuestion], connection: Any) -> dict[str, Any]:
    labels = validate_questions(questions, connection)
    screen = paraphrase_screen(questions, connection)
    return {
        "ok": labels["ok"] and screen["ok"],
        "errors": [*labels["errors"], *screen["errors"]],
        "count": labels["count"],
        "labels": labels,
        "screen": screen,
    }


# -- reranker ---------------------------------------------------------------


class CrossEncoderReranker:
    """A small cross-encoder that reorders a fused top 20 without adding ids.

    One document at a time is the measured default. A 20-document batch inflated
    the first run's latency and peak memory; the ranking order was identical.
    """

    model_name = RERANK_MODEL
    license = RERANK_LICENSE
    size_gb = RERANK_SIZE_GB
    batch_size = 1

    def __init__(self, cache_dir: Path = DEFAULT_RERANK_CACHE, threads: int = 4) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        if str(self.cache_dir.drive).upper() not in {"E:", "F:"}:
            raise ValueError(f"the reranker cache must be on E: or F:, not {self.cache_dir.drive!r}")
        self.model_cache = self.cache_dir / "fastembed"
        temp_dir = self.cache_dir / "tmp"
        pinned = {
            "FASTEMBED_CACHE_PATH": self.model_cache,
            "HF_HOME": self.cache_dir / "hf",
            "HF_HUB_CACHE": self.cache_dir / "hf" / "hub",
            "HUGGINGFACE_HUB_CACHE": self.cache_dir / "hf" / "hub",
            "TMP": temp_dir,
            "TEMP": temp_dir,
            "TMPDIR": temp_dir,
        }
        for name, value in pinned.items():
            path = Path(value)
            if str(path.drive).upper() not in {"E:", "F:"}:
                raise ValueError(f"{name} must be on E: or F:, not {path.drive!r}")
            path.mkdir(parents=True, exist_ok=True)
            # Assign, not setdefault: an inherited C: temp is a breach.
            os.environ[name] = str(path)
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        kwargs: dict[str, Any] = {
            "model_name": RERANK_MODEL,
            "cache_dir": str(self.model_cache),
            "threads": threads,
        }
        try:
            self._model = TextCrossEncoder(**kwargs)
        except TypeError:
            self._model = TextCrossEncoder(model_name=RERANK_MODEL, threads=threads)
        self.threads = threads
        self.resolved_model = str(getattr(self._model, "model_name", RERANK_MODEL))

    def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        docs = list(documents)
        if not docs:
            return []
        return [
            float(score)
            for score in self._model.rerank(query, docs, batch_size=self.batch_size)
        ]


def _group(rows: Sequence[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row[key]), []).append(row)
    summary: dict[str, dict[str, Any]] = {}
    for name, items in sorted(groups.items()):
        summary[name] = {
            "questions": len(items),
            "recall_at_5": round(sum(1 for item in items if item["hit_at_5"]) / len(items), 4),
            "recall_at_20": round(sum(1 for item in items if item["hit_at_20"]) / len(items), 4),
        }
    return summary


def run_reranked(
    questions: Sequence[EvalQuestion],
    retriever: Retriever,
    reranker: Any,
    *,
    fusion: str = "safe",
) -> dict[str, Any]:
    """Rerank the fused top 20 and measure the same rank metrics and latency."""

    retriever.search("warm up the lexical and vector channels", limit=MAX_K, fusion=fusion)
    reranker.rerank("warm up the reranker", ["a warm-up passage"])
    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    search_times: list[float] = []
    rerank_times: list[float] = []
    kept_total = 0
    dropped_total = 0
    for question in questions:
        if question.state_key:
            raise ValueError("run_reranked takes record questions only")
        started = time.perf_counter()
        hits: list[Hit] = retriever.search(question.question, limit=MAX_K, fusion=fusion)
        search_ms = (time.perf_counter() - started) * 1000.0
        documents = [hit.content for hit in hits]
        started = time.perf_counter()
        scores = list(reranker.rerank(question.question, documents))
        rerank_ms = (time.perf_counter() - started) * 1000.0
        if len(scores) != len(hits):
            raise ValueError(
                f"reranker returned {len(scores)} scores for {len(hits)} hits on {question.id}"
            )
        order = sorted(range(len(hits)), key=lambda index: (-scores[index], index))
        ranked = [hits[index].record_id for index in order]
        fused_ids = [hit.record_id for hit in hits]
        if len(fused_ids) != len(set(fused_ids)):
            raise ValueError(f"the fused top 20 for {question.id} has duplicate ids")
        if set(ranked) != set(fused_ids):
            raise ValueError(f"the reranker changed the id set for {question.id}")
        kept = list(fused_ids)
        dropped: list[str] = []
        kept_total += len(kept)
        dropped_total += len(dropped)
        elapsed = search_ms + rerank_ms
        latencies.append(elapsed)
        search_times.append(search_ms)
        rerank_times.append(rerank_ms)
        rank = first_relevant_rank(ranked, question.gold_record_ids)
        rows.append(
            {
                "id": question.id,
                "tier": question.tier,
                "type": question.type,
                "question": question.question,
                "kind": "record",
                "answer": question.answer,
                "gold_record_ids": list(question.gold_record_ids),
                "required_record_ids": list(question.required_record_ids),
                "ranked": ranked,
                "fused_top_20": fused_ids,
                "kept_top_20": len(kept),
                "dropped_top_20": dropped,
                "rerank_scores": [round(float(score), 6) for score in scores],
                "hit_at_5": hit_at_k(ranked, question.gold_record_ids, 5),
                "hit_at_20": hit_at_k(ranked, question.gold_record_ids, 20),
                "strict_all_at_5": strict_at_k(
                    ranked, question.required_record_ids or question.gold_record_ids, 5
                ),
                "strict_all_at_20": strict_at_k(
                    ranked, question.required_record_ids or question.gold_record_ids, 20
                ),
                "first_relevant_rank": rank,
                "latency_ms": round(elapsed, 4),
                "search_ms": round(search_ms, 4),
                "rerank_ms": round(rerank_ms, 4),
            }
        )
    total = len(rows)
    failures = [
        {
            "id": row["id"],
            "tier": row["tier"],
            "type": row["type"],
            "question": row["question"],
            "gold_record_ids": row["gold_record_ids"],
            "top_20": row["ranked"][:20],
        }
        for row in rows
        if not row["hit_at_20"]
    ]
    misses_at_5 = [
        {
            "id": row["id"],
            "type": row["type"],
            "question": row["question"],
            "first_relevant_rank": row["first_relevant_rank"],
        }
        for row in rows
        if row["hit_at_20"] and not row["hit_at_5"]
    ]
    rrs = [
        1.0 / row["first_relevant_rank"] if row["first_relevant_rank"] is not None else 0.0
        for row in rows
    ]
    return {
        "definition": (
            "reranked recall@k is the share of questions with a gold record in the reranked top k; "
            "the fused top 20 is reordered and no id is added or dropped; latency includes the "
            "fused search and the cross-encoder call"
        ),
        "records": {"questions": total},
        "recall_at_5": round(sum(1 for row in rows if row["hit_at_5"]) / total, 4) if total else 0.0,
        "recall_at_20": round(sum(1 for row in rows if row["hit_at_20"]) / total, 4)
        if total
        else 0.0,
        "strict_all_at_5": round(sum(1 for row in rows if row["strict_all_at_5"]) / total, 4)
        if total
        else 0.0,
        "strict_all_at_20": round(sum(1 for row in rows if row["strict_all_at_20"]) / total, 4)
        if total
        else 0.0,
        "mrr_at_20": round(sum(rrs) / total, 4) if total else 0.0,
        "latency_ms": latency_stats(latencies),
        "search_ms": latency_stats(search_times),
        "rerank_ms": latency_stats(rerank_times),
        "top_20_ids_kept": kept_total,
        "top_20_ids_dropped": dropped_total,
        "by_type": _group(rows, "type"),
        "by_tier": _group(rows, "tier"),
        "failed_at_20": len(failures),
        "failures": failures,
        "missed_at_5_but_found_by_20": len(misses_at_5),
        "misses_at_5": misses_at_5,
        "questions": rows,
    }


# -- comparisons ------------------------------------------------------------


def _metric_diff(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {
        metric: round(float(left[metric]) - float(right[metric]), 6)
        if metric in left and metric in right
        else None
        for metric in METRICS
    }


def _same_questions(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return [item["id"] for item in left.get("questions", [])] == [
        item["id"] for item in right.get("questions", [])
    ]


def check_s1(
    s1: dict[str, Any],
    safe_hash: dict[str, Any],
    safe_bge_173: dict[str, Any],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    reference = s1.get("arms", {})
    s1_hash = reference.get("safe_hash", {})
    s1_bge = reference.get("safe_bge", {})
    same_snapshot = s1.get("source", {}).get("snapshot_sha256") == provenance.get("snapshot_sha256")
    return {
        "same_snapshot": same_snapshot,
        "hash": {
            "diff": _metric_diff(safe_hash, s1_hash),
            "same_questions": _same_questions(safe_hash, s1_hash),
        },
        "bge_173": {
            "diff": _metric_diff(safe_bge_173, s1_bge),
            "same_questions": _same_questions(safe_bge_173, s1_bge),
        },
        "s1": {
            "safe_hash": {metric: s1_hash.get(metric) for metric in METRICS},
            "safe_bge": {metric: s1_bge.get(metric) for metric in METRICS},
        },
    }


def not_worse(arm: dict[str, Any], reference: dict[str, Any]) -> bool:
    for metric in IMPROVEMENT_METRICS:
        if metric not in arm or metric not in reference:
            return False
        if float(arm[metric]) < float(reference[metric]):
            return False
    return int(arm.get("failed_at_20", 0)) <= int(reference.get("failed_at_20", 0))


def _record_rows(arm: dict[str, Any]) -> list[dict[str, Any]]:
    return [row for row in arm["questions"] if row["kind"] == "record"]


def keyword_only_survival(no_rerank: dict[str, Any]) -> dict[str, Any]:
    """The accepted rule: every lexical top-20 record absent from the vector
    top 20 must stay in the fused top 20. A dual hit is not protected."""

    lost: list[str] = []
    checked = 0
    for row in _record_rows(no_rerank):
        protected = set(row["lexical_ranked"][:MAX_K]) - set(row["vector_ranked"][:MAX_K])
        checked += len(protected)
        lost.extend(sorted(protected - set(row["ranked"][:MAX_K])))
    unique = sorted(set(lost))
    return {"ok": not unique, "lost": len(unique), "ids": unique, "checked": checked}


def lexical_hit_survival(no_rerank: dict[str, Any]) -> dict[str, Any]:
    """The broader question-level claim: every lexical hit at 20 is also in the
    fused 20. Under keyword-first a dual hit can still be pushed out; this is
    reported as a limitation, not as a failure of the keyword-only rule."""

    rows = _record_rows(no_rerank)
    lost = [row["id"] for row in rows if row["lexical_hit_at_20"] and not row["hit_at_20"]]
    return {"ok": not lost, "lost": len(lost), "ids": lost, "checked": len(rows)}


def reranker_survival(
    no_rerank: dict[str, Any], reranked: dict[str, Any]
) -> dict[str, Any]:
    """Every question the fused arm hit at 20 must still hit after the rerank."""

    before = _record_rows(no_rerank)
    lost = [
        row["id"]
        for row, after in zip(before, reranked["questions"], strict=True)
        if row["hit_at_20"] and not after["hit_at_20"]
    ]
    return {"ok": not lost, "lost": len(lost), "ids": lost, "checked": len(before)}


def decision(
    store_s1: dict[str, Any],
    store_safe: dict[str, Any],
    store_rerank: dict[str, Any],
    para_safe: dict[str, Any],
    para_rerank: dict[str, Any],
    keyword_store: dict[str, Any],
    keyword_para: dict[str, Any],
    rerank_store: dict[str, Any],
    rerank_para: dict[str, Any],
    limits: dict[str, Any],
) -> dict[str, Any]:
    checks = {
        "store_recall_at_5_not_worse": store_rerank["recall_at_5"] >= store_safe["recall_at_5"],
        "store_recall_at_20_not_worse": store_rerank["recall_at_20"] >= store_safe["recall_at_20"],
        "store_strict_at_20_not_worse": store_rerank["strict_all_at_20"]
        >= store_safe["strict_all_at_20"],
        "store_mrr_not_worse": store_rerank["mrr_at_20"] >= store_safe["mrr_at_20"],
        "para_recall_at_5_not_worse": para_rerank["recall_at_5"] >= para_safe["recall_at_5"],
        "para_recall_at_20_not_worse": para_rerank["recall_at_20"] >= para_safe["recall_at_20"],
        "para_strict_at_20_not_worse": para_rerank["strict_all_at_20"]
        >= para_safe["strict_all_at_20"],
        "para_mrr_not_worse": para_rerank["mrr_at_20"] >= para_safe["mrr_at_20"],
        "not_worse_than_s1": not_worse(store_rerank, store_s1),
        "keyword_only_store": keyword_store["ok"],
        "keyword_only_paraphrase": keyword_para["ok"],
        "reranker_keeps_store_hits": rerank_store["ok"],
        "reranker_keeps_paraphrase_hits": rerank_para["ok"],
        "latency_mean_under_170": limits["mean_ok"],
        "latency_p95_under_250": limits["p95_ok"],
        "top_20_kept": store_rerank["top_20_ids_dropped"] == 0
        and para_rerank["top_20_ids_dropped"] == 0,
    }
    pays = (
        (store_rerank["recall_at_5"] > store_safe["recall_at_5"]
         or store_rerank["mrr_at_20"] > store_safe["mrr_at_20"])
        and (para_rerank["recall_at_5"] > para_safe["recall_at_5"]
             or para_rerank["mrr_at_20"] > para_safe["mrr_at_20"])
    )
    return {
        "ship": pays and all(checks.values()),
        "pays": pays,
        "checks": checks,
        "diff": {
            "store_recall_at_5": round(store_rerank["recall_at_5"] - store_safe["recall_at_5"], 4),
            "store_mrr_at_20": round(store_rerank["mrr_at_20"] - store_safe["mrr_at_20"], 4),
            "paraphrase_recall_at_5": round(para_rerank["recall_at_5"] - para_safe["recall_at_5"], 4),
            "paraphrase_mrr_at_20": round(para_rerank["mrr_at_20"] - para_safe["mrr_at_20"], 4),
        },
        "reason": (
            "the reranker must improve recall@5 or MRR on both sets, keep every top-20 id "
            "and every base hit, keep the keyword-only rule, stay inside the latency limits "
            "and not be worse than S1"
        ),
    }


# -- evaluator --------------------------------------------------------------


def _stage(message: str) -> None:
    print(f"[s2] {message}", file=sys.stderr, flush=True)


def evaluate_s2(
    config: EvalConfig,
    questions: Sequence[EvalQuestion],
    paraphrase: Sequence[EvalQuestion],
    *,
    cache_dir: Path = DEFAULT_CACHE,
    rerank_cache_dir: Path = DEFAULT_RERANK_CACHE,
    s0_path: Path | None = None,
    s1_path: Path | None = None,
    threads: int = 4,
    keep_snapshot: bool = False,
) -> dict[str, Any]:
    """Run the S1 comparison, the 49 re-embed, the paraphrase set and the rerank."""

    with snapshot_connection(config, keep_snapshot=keep_snapshot) as (connection, provenance):
        validation = validate_questions(questions, connection)
        if not validation["ok"]:
            raise ValueError(
                "the store-word set does not match the store:\n"
                + "\n".join(validation["errors"][:20])
            )
        para_validation = validate_paraphrase(paraphrase, connection)
        if not para_validation["ok"]:
            raise ValueError(
                "the paraphrase set does not match the store:\n"
                + "\n".join(para_validation["errors"][:20])
            )
        retrieval = [question for question in questions if not question.state_key]

        hash_retriever, _hash_embedder = build_retriever(config, connection)
        legacy = run_questions(questions, hash_retriever, connection, fusion="legacy")
        safe_hash = run_questions(questions, hash_retriever, connection, fusion="safe")

        load_started = time.perf_counter()
        bge = BgeEmbedder(cache_dir, threads=threads)
        # Capture the BGE env here. The reranker pins its own cache and would
        # otherwise overwrite this map before the result is recorded.
        embedder_env = {name: os.environ.get(name, "") for name in CACHE_ENV}
        load_seconds = time.perf_counter() - load_started
        _stage(f"BGE loaded in {load_seconds:.1f} s")
        docs_started = time.perf_counter()
        bge_173, count_173 = build_bge_index(connection, bge)
        documents_173_seconds = time.perf_counter() - docs_started
        bge_173_retriever, _ = build_retriever(
            config, connection, embedder=bge, vector_index=bge_173
        )
        safe_bge_173 = run_questions(questions, bge_173_retriever, connection, fusion="safe")

        all_started = time.perf_counter()
        bge_all, count_all, index_ids = build_bge_index_all(connection, bge)
        documents_all_seconds = time.perf_counter() - all_started
        _stage(f"222-record index in {documents_all_seconds:.1f} s")
        bge_all_retriever, _ = build_retriever(
            config, connection, embedder=bge, vector_index=bge_all
        )
        safe_bge_222 = run_questions(questions, bge_all_retriever, connection, fusion="safe")

        rerank_started = time.perf_counter()
        reranker = CrossEncoderReranker(rerank_cache_dir, threads=threads)
        rerank_load_seconds = time.perf_counter() - rerank_started
        _stage(f"reranker loaded in {rerank_load_seconds:.1f} s")
        bge_rerank = run_reranked(retrieval, bge_all_retriever, reranker)
        _stage("store-word BGE rerank done")
        hash_rerank = run_reranked(retrieval, hash_retriever, reranker)
        _stage("store-word hash rerank done")

        para_hash = run_questions(paraphrase, hash_retriever, connection, fusion="safe")
        para_bge = run_questions(paraphrase, bge_all_retriever, connection, fusion="safe")
        _stage("paraphrase fused arms done")
        para_hash_rerank = run_reranked(paraphrase, hash_retriever, reranker)
        para_bge_rerank = run_reranked(paraphrase, bge_all_retriever, reranker)
        _stage("paraphrase rerank done")

        keyword_store = keyword_only_survival(safe_bge_222)
        keyword_para = keyword_only_survival(para_bge)
        lexical_store = lexical_hit_survival(safe_bge_222)
        lexical_para = lexical_hit_survival(para_bge)
        rerank_store = reranker_survival(safe_bge_222, bge_rerank)
        rerank_para = reranker_survival(para_bge, para_bge_rerank)
        old_ids = old_only_ids(connection)
        old_text = text_availability(connection)
        sem_038 = next(
            (row for row in safe_bge_222["questions"] if row["id"] == "S0-SEM-038"), None
        )
        rerank_cache_bytes = directory_size(Path(rerank_cache_dir))
        rerank_env = {name: os.environ.get(name, "") for name in CACHE_ENV}
        query_embedding = {
            "store_word": latency_stats(
                [
                    _embed_ms(bge, question.question)
                    for question in retrieval
                ]
            ),
            "paraphrase": latency_stats(
                [_embed_ms(bge, question.question) for question in paraphrase]
            ),
        }

    s0 = json.loads(Path(s0_path).read_text(encoding="utf-8")) if s0_path and Path(s0_path).is_file() else None
    s1 = json.loads(Path(s1_path).read_text(encoding="utf-8")) if s1_path and Path(s1_path).is_file() else None
    legacy_check = check_legacy(legacy, s0, provenance) if s0 else None
    s1_check = check_s1(s1, safe_hash, safe_bge_173, provenance) if s1 else None
    s1_reference = s1["arms"]["safe_bge"] if s1 else None
    limits = {
        "mean_limit_ms": RERANK_MEAN_LIMIT_MS,
        "p95_limit_ms": RERANK_P95_LIMIT_MS,
        "store_mean_ms": bge_rerank["latency_ms"]["mean"],
        "store_p95_ms": bge_rerank["latency_ms"]["p95"],
        "paraphrase_mean_ms": para_bge_rerank["latency_ms"]["mean"],
        "paraphrase_p95_ms": para_bge_rerank["latency_ms"]["p95"],
        "worst_mean_ms": max(
            bge_rerank["latency_ms"]["mean"],
            hash_rerank["latency_ms"]["mean"],
            para_bge_rerank["latency_ms"]["mean"],
            para_hash_rerank["latency_ms"]["mean"],
        ),
        "worst_p95_ms": max(
            bge_rerank["latency_ms"]["p95"],
            hash_rerank["latency_ms"]["p95"],
            para_bge_rerank["latency_ms"]["p95"],
            para_hash_rerank["latency_ms"]["p95"],
        ),
    }
    limits["mean_ok"] = limits["worst_mean_ms"] < RERANK_MEAN_LIMIT_MS
    limits["p95_ok"] = limits["worst_p95_ms"] < RERANK_P95_LIMIT_MS
    verdict = decision(
        s1_reference or safe_bge_173,
        safe_bge_222,
        bge_rerank,
        para_bge,
        para_bge_rerank,
        keyword_store,
        keyword_para,
        rerank_store,
        rerank_para,
        limits,
    )
    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": provenance,
        "question_sets": {"store_word": validation, "paraphrase": para_validation},
        "store_word": {
            "legacy": legacy,
            "safe_hash": safe_hash,
            "safe_bge_173": safe_bge_173,
            "safe_bge_222": safe_bge_222,
            "safe_hash_rerank": hash_rerank,
            "safe_bge_222_rerank": bge_rerank,
            "legacy_check": legacy_check,
            "s1_check": s1_check,
            "keyword_only_survival": keyword_store,
            "lexical_hit_survival": lexical_store,
            "reranker_survival": rerank_store,
            "reembed": {
                **old_text,
                "active_records": len(index_ids),
                "indexed": count_all,
                "old_only_indexed": count_all - count_173,
                "old_only_reembedded": count_all - count_173,
                "old_only_without_text": old_text["without_text"],
                "same_snapshot": provenance.get("snapshot_sha256"),
                "sem_038": {
                    "hit_at_20": bool(sem_038 and sem_038["hit_at_20"]),
                    "rank": sem_038["first_relevant_rank"] if sem_038 else None,
                    "vector_rank": (
                        first_relevant_rank(sem_038["vector_ranked"], sem_038["gold_record_ids"])
                        if sem_038
                        else None
                    ),
                    "gold_record_ids": sem_038["gold_record_ids"] if sem_038 else [],
                },
                "failure_before": safe_bge_173["failed_at_20"],
                "failure_after": safe_bge_222["failed_at_20"],
                "closed": safe_bge_173["failed_at_20"] == 1 and safe_bge_222["failed_at_20"] == 0,
            },
            "decision": verdict,
        },
        "paraphrase": {
            "safe_hash": para_hash,
            "safe_bge_222": para_bge,
            "safe_hash_rerank": para_hash_rerank,
            "safe_bge_222_rerank": para_bge_rerank,
            "keyword_only_survival": keyword_para,
            "lexical_hit_survival": lexical_para,
            "reranker_survival": rerank_para,
        },
        "embedder": {
            "name": MODEL_NAME,
            "checkpoint": CHECKPOINT,
            "dim": MODEL_DIM,
            "threads": threads,
            "cache_dir": str(cache_dir),
            "model_bytes": directory_size(Path(cache_dir)),
            "load_seconds": round(load_seconds, 4),
            "documents_173": count_173,
            "documents_173_seconds": round(documents_173_seconds, 4),
            "documents_222": count_all,
            "documents_222_seconds": round(documents_all_seconds, 4),
            "old_only_reembedded": count_all - count_173,
            "old_only_targets": len(old_ids),
            "index_bytes": int(bge_all.matrix.nbytes),
            "query_embedding_ms": query_embedding,
            "env": embedder_env,
        },
        "reranker": {
            "model": RERANK_MODEL,
            "resolved_model": getattr(reranker, "resolved_model", RERANK_MODEL),
            "license": RERANK_LICENSE,
            "size_gb": RERANK_SIZE_GB,
            "batch_size": getattr(reranker, "batch_size", 1),
            "cache_dir": str(rerank_cache_dir),
            "model_bytes": rerank_cache_bytes,
            "load_seconds": round(rerank_load_seconds, 4),
            "threads": threads,
            "store_rerank_ms": bge_rerank["rerank_ms"],
            "store_search_ms": bge_rerank["search_ms"],
            "store_total_ms": bge_rerank["latency_ms"],
            "paraphrase_rerank_ms": para_bge_rerank["rerank_ms"],
            "paraphrase_search_ms": para_bge_rerank["search_ms"],
            "paraphrase_total_ms": para_bge_rerank["latency_ms"],
            "env": rerank_env,
        },
        "limits": limits,
        "decision": verdict,
    }
    return result


def _embed_ms(embedder: Any, text: str) -> float:
    started = time.perf_counter()
    embedder.embed([text])
    return (time.perf_counter() - started) * 1000.0


# -- command line -----------------------------------------------------------


def print_summary(result: dict[str, Any]) -> None:
    print("store-word (141 retrieval of 150; separate from the paraphrase set)")
    print("arm                       recall@5  recall@20  strict@20    mrr   mean ms  p95 ms  failed")
    for name in ("safe_hash", "safe_bge_173", "safe_bge_222", "safe_bge_222_rerank"):
        arm = result["store_word"][name]
        print(
            f"{name:25s} {arm['recall_at_5']:.4f}    {arm['recall_at_20']:.4f}     "
            f"{arm['strict_all_at_20']:.4f}   {arm['mrr_at_20']:.4f}  "
            f"{arm['latency_ms']['mean']:7.3f}  {arm['latency_ms']['p95']:7.3f}  "
            f"{arm['failed_at_20']:5d}"
        )
    print("paraphrase (40; never mixed with the store-word set)")
    for name in ("safe_hash", "safe_bge_222", "safe_bge_222_rerank"):
        arm = result["paraphrase"][name]
        print(
            f"{name:25s} {arm['recall_at_5']:.4f}    {arm['recall_at_20']:.4f}     "
            f"{arm['strict_all_at_20']:.4f}   {arm['mrr_at_20']:.4f}  "
            f"{arm['latency_ms']['mean']:7.3f}  {arm['latency_ms']['p95']:7.3f}  "
            f"{arm['failed_at_20']:5d}"
        )
    if result["store_word"].get("s1_check"):
        print(f"S1 check: {result['store_word']['s1_check']}")
    print(f"reembed: {result['store_word']['reembed']}")
    print(f"limits: {result['limits']}")
    print(f"reranker: {result['reranker']['model']} {result['reranker']['model_bytes']} bytes")
    print(f"decision: {result['decision']}")


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="S2 re-embed, paraphrase and reranker evaluation")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--paraphrase", type=Path, default=PARAPHRASE_QUESTIONS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--s0", type=Path, default=DEFAULT_S0)
    parser.add_argument("--s1", type=Path, default=DEFAULT_S1)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--rerank-cache-dir", type=Path, default=DEFAULT_RERANK_CACHE)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--keep-snapshot", action="store_true")
    args = parser.parse_args(argv)
    questions = load_questions(args.questions)
    paraphrase = load_question_file(args.paraphrase, minimum=1, maximum=80)
    config = EvalConfig.from_file(args.config)
    result = evaluate_s2(
        config,
        questions,
        paraphrase,
        cache_dir=args.cache_dir,
        rerank_cache_dir=args.rerank_cache_dir,
        s0_path=args.s0,
        s1_path=args.s1,
        threads=args.threads,
        keep_snapshot=args.keep_snapshot,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(result)
    print(f"wrote {args.out}")
    return 0


__all__ = [
    "DEFAULT_CACHE",
    "DEFAULT_OUT",
    "DEFAULT_RERANK_CACHE",
    "PARAPHRASE_QUESTIONS",
    "RERANK_LICENSE",
    "RERANK_MEAN_LIMIT_MS",
    "RERANK_MODEL",
    "RERANK_P95_LIMIT_MS",
    "RERANK_SIZE_GB",
    "CrossEncoderReranker",
    "all_active_ids",
    "build_bge_index_all",
    "check_s1",
    "content_words",
    "decision",
    "evaluate_s2",
    "keyword_only_survival",
    "lexical_hit_survival",
    "main",
    "not_worse",
    "old_only_ids",
    "paraphrase_screen",
    "print_summary",
    "reranker_survival",
    "run_reranked",
    "text_availability",
    "validate_paraphrase",
]
