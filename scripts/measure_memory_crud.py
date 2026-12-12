"""Measure the real-store search and write paths.

The real store is copied first so a measurement never changes the evidence
store. Search cost is split into query embedding, exact vector compare, SQLite
reads and rerank. Writes are add, edit-through-supersede and delete, each end
to end, then 50 adds and 50 edits as a batch.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.api import MemoryFabric
from bubba.cognition.memory.embeddings import BgeEmbedder
from bubba.cognition.memory.real_store import _config_for

BASE_STORE = ROOT / "real-store" / "store"
FROZEN = ROOT / "data" / "eval" / "memory" / "real_questions_frozen_2026-12-12_100.json"
OUT = ROOT / "data" / "eval" / "memory" / "crud_baseline.json"
WORK = ROOT / ".cache" / "s12-crud-work"


def _pct(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return round(ordered[index], 3)


def _timed(call: Callable[..., Any], values: list[float]):
    def wrapped(*args: Any, **kwargs: Any):
        started = time.perf_counter()
        try:
            return call(*args, **kwargs)
        finally:
            values.append((time.perf_counter() - started) * 1000.0)

    return wrapped


def _quality(fabric: MemoryFabric, questions: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for question in questions:
        hits = fabric.search(question["question"], limit=20, live_check=False)[:20]
        ids = [str(hit["record_id"]) for hit in hits]
        rows.append({"id": question["id"], "split": question["split"], "top20": ids})
    result = {"questions": rows}
    for split in ("same_words", "different_words"):
        part = [row for row in rows if row["split"] == split]
        result[split] = {
            "questions": len(part),
            "r5": round(
                sum(
                    bool(set(row["top20"][:5]) & set(question["gold_ids"]))
                    for row, question in zip(part, [q for q in questions if q["split"] == split])
                )
                / len(part),
                6,
            ),
            "r20": round(
                sum(
                    bool(set(row["top20"]) & set(question["gold_ids"]))
                    for row, question in zip(part, [q for q in questions if q["split"] == split])
                )
                / len(part),
                6,
            ),
        }
    return result


def _search_timing(fabric: MemoryFabric, queries: list[str]) -> dict[str, Any]:
    embed_times: list[float] = []
    vector_times: list[float] = []
    sql_times: list[float] = []
    rerank_times: list[float] = []
    total_times: list[float] = []
    original_embed = fabric.embedder.embed_query
    original_vector = fabric.vector.search
    original_lexical = fabric.lexical.search
    original_fetch = fabric.retriever._get_many_with_project
    fabric.embedder.embed_query = _timed(original_embed, embed_times)
    fabric.vector.search = _timed(original_vector, vector_times)
    fabric.lexical.search = _timed(original_lexical, sql_times)
    fabric.retriever._get_many_with_project = _timed(original_fetch, sql_times)
    reranker = getattr(fabric.retriever, "reranker", None)
    if reranker is not None and hasattr(reranker, "rerank"):
        det = getattr(reranker, "rerank")
        reranker.rerank = _timed(det, rerank_times)
    try:
        for query in queries:
            started = time.perf_counter()
            fabric.search(query, limit=20, live_check=False)
            total_times.append((time.perf_counter() - started) * 1000.0)
    finally:
        fabric.embedder.embed_query = original_embed
        fabric.vector.search = original_vector
        fabric.lexical.search = original_lexical
        fabric.retriever._get_many_with_project = original_fetch
    return {
        "count": len(total_times),
        "total": {"median": _pct(total_times, 0.5), "p95": _pct(total_times, 0.95)},
        "embedding": {"median": _pct(embed_times, 0.5), "p95": _pct(embed_times, 0.95)},
        "vector_compare": {"median": _pct(vector_times, 0.5), "p95": _pct(vector_times, 0.95)},
        "sqlite_read": {"median": _pct(sql_times, 0.5), "p95": _pct(sql_times, 0.95)},
        "rerank": {
            "median": _pct(rerank_times, 0.5),
            "p95": _pct(rerank_times, 0.95),
            "note": "no reranker is installed on the production path" if not rerank_times else "",
        },
    }


def _batch_timing(call: Callable[[], Any], count: int) -> dict[str, Any]:
    started = time.perf_counter()
    call()
    total = (time.perf_counter() - started) * 1000.0
    return {
        "count": count,
        "total": round(total, 3),
        "median_per_record": round(total / count, 3),
        "p95": None,
        "mode": "one batch call",
    }


def _write_timing(fabric: MemoryFabric, calls: list[Callable[[int], Any]]) -> dict[str, Any]:
    times = []
    for index, call in enumerate(calls):
        started = time.perf_counter()
        call(index)
        times.append((time.perf_counter() - started) * 1000.0)
    return {
        "count": len(times),
        "median": _pct(times, 0.5),
        "p95": _pct(times, 0.95),
        "total": round(sum(times), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--batch-api", action="store_true")
    parser.add_argument("--add-samples", type=int, default=1)
    parser.add_argument("--search-only", action="store_true")
    args = parser.parse_args()
    if args.work.exists():
        shutil.rmtree(args.work)
    shutil.copytree(BASE_STORE, args.work)
    config = _config_for(ROOT, args.work)
    fabric = MemoryFabric(config, embedder=BgeEmbedder())
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    questions = frozen["questions"]
    queries = [row["question"] for row in questions[: args.repeats]]
    try:
        for _ in range(3):
            fabric.embedder.embed_documents(["warm the write and search path"])
        for query in queries[:3]:
            fabric.search(query, limit=20, live_check=False)
        before = _quality(fabric, questions)
        search = _search_timing(fabric, queries)
        if args.search_only:
            payload = {
                "ok": True,
                "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "source_store": str(BASE_STORE),
                "search": search,
                "quality": before,
                "note": "read-only search measurement; no writes",
            }
            args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"search": search, "quality": before}, indent=2))
            return 0

        add_ids: list[str] = []
        add_text = "S12 baseline add record {index}; copper lantern tide marker."
        add = _write_timing(
            fabric,
            [
                lambda index: add_ids.append(
                    fabric.observe(
                        add_text.format(index=index),
                        kind="semantic",
                        source="s12-baseline",
                        record_id=f"rec_s12_add_{index:03d}",
                        extract=False,
                        check_near=False,
                    )["record_id"]
                )
                for index in range(args.add_samples)
            ],
        )
        old_id = add_ids[0]
        new_id = "rec_s12_edit_new"
        edit = _write_timing(
            fabric,
            [
                lambda _index: (
                    fabric.observe(
                        "S12 baseline edit new value; copper lantern tide marker.",
                        kind="semantic",
                        source="s12-baseline",
                        record_id=new_id,
                        extract=False,
                        check_near=False,
                    ),
                    fabric.supersede(old_id, new_id, reason="s12-baseline-edit"),
                )
            ],
        )
        delete = _write_timing(
            fabric,
            [
                lambda _index: fabric.forget(
                    new_id, reason="s12-baseline-delete", confirm=True
                )
            ],
        )

        batch_ids: list[str] = []
        batch_texts = [
            f"S12 batch add {index}; amber ferry north pier." for index in range(50)
        ]
        if args.batch_api:
            batch_add = _batch_timing(
                lambda: batch_ids.extend(
                    row["record_id"]
                    for row in fabric.add_many(
                        batch_texts,
                        kind="semantic",
                        source="s12-baseline-batch",
                        record_ids=[f"rec_s12_batch_{index:03d}" for index in range(50)],
                    )
                ),
                50,
            )
            batch_edit = _batch_timing(
                lambda: fabric.edit_many(
                    [
                        (record_id, f"S12 batch edit {index}; amber ferry south pier.")
                        for index, record_id in enumerate(batch_ids)
                    ],
                    reason="s12-baseline-batch-edit",
                ),
                50,
            )
        else:
            batch_add = _write_timing(
                fabric,
                [
                    lambda index: batch_ids.append(
                        fabric.observe(
                            batch_texts[index],
                            kind="semantic",
                            source="s12-baseline-batch",
                            record_id=f"rec_s12_batch_{index:03d}",
                            extract=False,
                            check_near=False,
                        )["record_id"]
                    )
                    for index in range(50)
                ],
            )
            batch_edit = _write_timing(
                fabric,
                [
                    lambda index: fabric.edit(
                        batch_ids[index],
                        content=f"S12 batch edit {index}; amber ferry south pier.",
                        reason="s12-baseline-batch-edit",
                    )
                    for index in range(50)
                ],
            )
        after = _quality(fabric, questions)
        payload = {
            "ok": True,
            "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source_store": str(BASE_STORE),
            "work_store": str(args.work),
            "records_before": len(questions),
            "search": search,
            "add": add,
            "edit_supersede": edit,
            "delete": delete,
            "batch_50_adds": batch_add,
            "batch_50_edits": batch_edit,
            "quality_before": before,
            "quality_after": after,
            "answers_changed": sum(
                row["top20"] != other["top20"]
                for row, other in zip(before["questions"], after["questions"])
            ),
            "quality_after_note": (
                "the benchmark writes are present in this after-store; use a fresh "
                "copy for lever quality, not this polluted comparison"
            ),
            "note": "Search excludes model loading and gold lookup; writes include embedding and commit.",
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: payload[key] for key in (
            "search", "add", "edit_supersede", "delete", "batch_50_adds", "batch_50_edits", "answers_changed"
        )}, indent=2))
        print(f"wrote {args.out}")
        return 0
    finally:
        fabric.close()
        shutil.rmtree(args.work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
