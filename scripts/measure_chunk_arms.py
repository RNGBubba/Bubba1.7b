"""Measure four real-content chunk arms on the same 40 questions.

Arms
----
* 96 characters / 16 overlap, heading kept (the current rule)
* 256 / 32, heading kept
* 512 / 64, heading kept
* the best kept size with the heading dropped from the text

Every arm reads one frozen source snapshot with all unique chunk bodies. The
snapshot hash is recorded; the store, embedder (BGE on CPU) and ranking rule
(vector_first) are otherwise the same. The question gold is matched by the original path and full heading; the
heading-dropped arm retains both in metadata for that check, but not in the
text sent to retrieval.

Run one arm at a time with ``--arm 256-32`` or run all arms with no argument.
The output is ``data/eval/memory/chunk_arms.json``. A final store is only
rebuilt after a rule qualifies:

    different-words R@5 rises, and same-words R@5 does not fall.

The script never writes the live store.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.embeddings import BgeEmbedder  # noqa: E402
from bubba.cognition.memory.real_corpus import corpus_digest  # noqa: E402
from bubba.cognition.memory.real_store import (  # noqa: E402
    _config_for,
    build_store,
    store_bytes,
)
from bubba.cognition.memory.api import MemoryFabric  # noqa: E402

OUT = ROOT / "data" / "eval" / "memory" / "chunk_arms.json"
QUESTIONS = ROOT / "data" / "eval" / "memory" / "real_questions.json"
SNAPSHOT = ROOT / "data" / "eval" / "memory" / "corpus_snapshot.json"
TEMP = ROOT / ".cache" / "chunk-arms"
ARMS: tuple[tuple[str, int, int], ...] = (
    ("96-16", 96, 16),
    ("256-32", 256, 32),
    ("512-64", 512, 64),
)


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if not total:
        return {"questions": 0, "recall_at_5": 0.0, "recall_at_20": 0.0, "mrr": 0.0}
    return {
        "questions": total,
        "recall_at_5": round(sum(1 for row in rows if row["hit_at_5"]) / total, 4),
        "recall_at_20": round(sum(1 for row in rows if row["hit_at_20"]) / total, 4),
        "mrr": round(sum(row["reciprocal_rank"] for row in rows) / total, 4),
    }


def _evaluate(store: Path, questions: list[dict[str, Any]]) -> dict[str, Any]:
    config = _config_for(ROOT, store)
    fabric = MemoryFabric(config, embedder=BgeEmbedder())
    started = time.perf_counter()
    try:
        fabric.search("memory store", limit=1)
        rows_by_key: dict[tuple[str, str], list[str]] = {}
        for row in fabric.con.execute(
            "SELECT id, meta FROM memory_record WHERE tombstoned = 0 AND status = 'active'"
        ):
            meta = json.loads(row["meta"] or "{}")
            key = (str(meta.get("path") or ""), str(meta.get("heading") or ""))
            rows_by_key.setdefault(key, []).append(str(row["id"]))
        missing = [
            (question["path"], question["heading"])
            for question in questions
            if (question["path"], question["heading"]) not in rows_by_key
        ]
        if missing:
            raise RuntimeError(f"gold headings have no chunks: {missing[:5]}")
        rows: list[dict[str, Any]] = []
        for question in questions:
            gold = rows_by_key[(question["path"], question["heading"])]
            hits = fabric.search(question["question"], limit=20)[:20]
            ids = [str(hit["record_id"]) for hit in hits]
            rank = next(
                (index for index, record_id in enumerate(ids, start=1) if record_id in gold),
                None,
            )
            rows.append(
                {
                    "id": question["id"],
                    "split": question["split"],
                    "first_relevant_rank": rank,
                    "hit_at_5": rank is not None and rank <= 5,
                    "hit_at_20": rank is not None and rank <= 20,
                    "reciprocal_rank": round(1.0 / rank, 4) if rank else 0.0,
                }
            )
        same = [row for row in rows if row["split"] == "same_words"]
        different = [row for row in rows if row["split"] == "different_words"]
        return {
            "load_seconds": round(time.perf_counter() - started, 3),
            "overall": _metrics(rows),
            "same_words": _metrics(same),
            "different_words": _metrics(different),
            "questions": rows,
        }
    finally:
        fabric.close()


def _build_arm(
    name: str,
    chunk_chars: int,
    overlap: int,
    keep_heading: bool,
    questions: list[dict[str, Any]],
    corpus_root: Path,
    corpus_sha256: str,
) -> dict[str, Any]:
    store = TEMP / name
    built = build_store(
        ROOT,
        limit=10_000_000,
        store=store,
        clear=True,
        chunk_chars=chunk_chars,
        overlap=overlap,
        keep_heading=keep_heading,
        required=False,
        corpus_root=corpus_root,
    )
    result: dict[str, Any] = {
        "arm": name,
        "chunk_chars": chunk_chars,
        "chunk_overlap": overlap,
        "keep_heading": keep_heading,
        "candidate_chunks": built["candidates_seen"],
        "unique_chunks": built["records"],
        "records": built["records"],
        "bge_rows": built["records"],
        "store_bytes": store_bytes(store),
        "ingest_seconds": built["ingest_seconds"],
        "source_files": built["source_files"],
        "corpus_sha256": corpus_sha256,
        "store": str(store),
    }
    result.update(_evaluate(store, questions))
    return result


def _qualifies(candidate: dict[str, Any], baseline: dict[str, Any]) -> bool:
    return (
        candidate["different_words"]["recall_at_5"]
        > baseline["different_words"]["recall_at_5"]
        and candidate["same_words"]["recall_at_5"]
        >= baseline["same_words"]["recall_at_5"]
    )


def _load() -> dict[str, Any]:
    if OUT.is_file():
        return json.loads(OUT.read_text(encoding="utf-8"))
    return {"ok": False, "arms": {}, "adopted": None}


def _save(payload: dict[str, Any]) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=[name for name, _, _ in ARMS], default=None)
    parser.add_argument(
        "--finalize",
        action="store_true",
        help="compute the winner and the heading-drop arm from saved arms only",
    )
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=None,
        help="a frozen source snapshot; defaults to the recorded snapshot",
    )
    args = parser.parse_args()
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    if not SNAPSHOT.is_file():
        raise SystemExit(f"run scripts/freeze_corpus.py first: {SNAPSHOT} is missing")
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    corpus_root = (args.corpus_root or Path(snapshot["snapshot_root"])).resolve()
    digest = corpus_digest(corpus_root)
    if digest["sha256"] != snapshot["sha256"]:
        raise SystemExit(
            f"the corpus snapshot changed: {digest['sha256']} != {snapshot['sha256']}"
        )
    payload = _load()
    payload["when"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    payload["questions"] = str(QUESTIONS)
    payload["corpus"] = {
        "root": str(corpus_root),
        "sha256": digest["sha256"],
        "file_count": digest["file_count"],
        "files": digest["files"],
        "snapshot_json": str(SNAPSHOT),
    }
    TEMP.mkdir(parents=True, exist_ok=True)
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    wanted = [] if args.finalize else [
        arm for arm in ARMS if args.arm is None or arm[0] == args.arm
    ]
    for name, size, overlap in wanted:
        print(f"building {name}...", flush=True)
        result = _build_arm(
            name,
            size,
            overlap,
            True,
            questions,
            corpus_root,
            digest["sha256"],
        )
        payload["arms"][name] = result
        _save(payload)
        print(
            f"{name}: records={result['records']} bytes={result['store_bytes']} "
            f"ingest={result['ingest_seconds']}s diffR@5={result['different_words']['recall_at_5']} "
            f"sameR@5={result['same_words']['recall_at_5']}",
            flush=True,
        )
        shutil.rmtree(TEMP / name, ignore_errors=True)
    if wanted and args.arm is not None:
        _save(payload)
        return 0
    base = payload["arms"].get("96-16")
    if base is None:
        _save(payload)
        return 0
    kept = [base]
    for name, _, _ in ARMS[1:]:
        arm = payload["arms"].get(name)
        if arm is not None and _qualifies(arm, base):
            kept.append(arm)
    best = max(
        kept,
        key=lambda row: (
            row["different_words"]["recall_at_5"],
            row["same_words"]["recall_at_5"],
            row["different_words"]["mrr"],
        ),
    )
    # One extra arm at the best kept size with the heading dropped.
    drop_name = f"{best['chunk_chars']}-{best['chunk_overlap']}-no-heading"
    if drop_name not in payload["arms"]:
        print(f"building {drop_name}...", flush=True)
        drop = _build_arm(
            drop_name,
            best["chunk_chars"],
            best["chunk_overlap"],
            False,
            questions,
            corpus_root,
            digest["sha256"],
        )
        payload["arms"][drop_name] = drop
        _save(payload)
        shutil.rmtree(TEMP / drop_name, ignore_errors=True)
    drop = payload["arms"][drop_name]
    finalists = kept + ([drop] if _qualifies(drop, base) else [])
    adopted = max(
        finalists,
        key=lambda row: (
            row["different_words"]["recall_at_5"],
            row["same_words"]["recall_at_5"],
            row["different_words"]["mrr"],
        ),
    )
    payload["ok"] = True
    payload["adopted"] = {
        "arm": adopted["arm"],
        "chunk_chars": adopted["chunk_chars"],
        "chunk_overlap": adopted["chunk_overlap"],
        "keep_heading": adopted["keep_heading"],
        "reason": (
            "different-words R@5 rose and same-words R@5 did not fall"
            if adopted is not base
            else "no arm passed the rule; the current 96/16 heading-kept rule stays"
        ),
        "baseline": "96-16",
    }
    _save(payload)
    print(json.dumps(payload["adopted"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
