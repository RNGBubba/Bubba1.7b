"""Persist the 222-record BGE index into the live store, then verify it.

    <S1 venv>/Scripts/python.exe scripts/reembed_live_bge.py --dry-run
    <S1 venv>/Scripts/python.exe scripts/reembed_live_bge.py --apply --backup <verified-store-backup>

The live store has 173 active hashing vectors and no BGE vectors. Writing only
the 49 old records would leave a 49-row BGE index that cannot answer 141/141;
this script writes all 222 so the BGE namespace is coherent. The 49 are included
and are the reason for the write.

The script does not create a backup. It refuses ``--apply`` unless a verified
store backup is passed and contains ``memory.sqlite3``. It holds a private
snapshot open while it writes, records the DB/WAL hashes before and after, and
then verifies the fresh store through a second snapshot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.evaluation.memory_eval import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_QUESTIONS,
    EvalConfig,
    build_retriever,
    load_questions,
    run_questions,
    snapshot_connection,
    validate_questions,
)
from bubba.evaluation.memory_s1 import BgeEmbedder  # noqa: E402
from bubba.evaluation.memory_s2 import build_bge_index_all, old_only_ids  # noqa: E402
from bubba.evaluation.memory_s3 import (  # noqa: E402
    BGE_DIM,
    BGE_MODEL,
    persist_bge_vectors,
)
from bubba.cognition.memory.embeddings import VectorIndex  # noqa: E402


def _sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hashes(config: EvalConfig) -> dict[str, str | None]:
    db = Path(config.store_db)
    return {"db": _sha(db), "wal": _sha(Path(str(db) + "-wal"))}


def _live_content(connection: sqlite3.Connection, record_id: str) -> str | None:
    row = connection.execute(
        "SELECT content FROM memory_record WHERE id = ? AND tombstoned = 0", (record_id,)
    ).fetchone()
    return str(row[0]) if row is not None else None


def _wait_for_backup(path: Path) -> None:
    database = path / "memory.sqlite3"
    if not database.is_file():
        raise SystemExit(f"no verified store backup at {database}")
    for suffix in ("-wal", "-shm"):
        if Path(str(database) + suffix).exists():
            raise SystemExit(f"backup has a stray {suffix}; it is not a clean copy")
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        result = connection.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        connection.close()
    if result != "ok":
        raise SystemExit(f"backup integrity_check said {result!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="write the BGE index to the live memory store")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--cache-dir", type=Path, default=ROOT.parent / "BubbaAIv2-cache" / "fastembed"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--backup", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="build and print, write nothing")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "eval" / "memory" / "results_s3_live.json")
    args = parser.parse_args(argv)
    if args.apply and args.dry_run:
        raise SystemExit("--apply and --dry-run are mutually exclusive")
    if args.apply and args.backup is None:
        raise SystemExit("--apply requires --backup <verified store backup directory>")
    if args.backup is not None:
        _wait_for_backup(args.backup)

    config = EvalConfig.from_file(args.config)
    before = _hashes(config)
    questions = [q for q in load_questions(DEFAULT_QUESTIONS) if not q.state_key]
    started = time.perf_counter()
    with snapshot_connection(config) as (snap, provenance):
        validation = validate_questions(load_questions(DEFAULT_QUESTIONS), snap)
        if not validation["ok"]:
            raise SystemExit("the store does not match the question labels")
        old = old_only_ids(snap)
        bge = BgeEmbedder(args.cache_dir, threads=args.threads)
        index, count, ids = build_bge_index_all(snap, bge)
        if count != 222:
            raise SystemExit(f"expected 222 active records, built {count}")
        placeholders = ",".join("?" for _ in ids)
        content = {
            str(row["id"]): str(row["content"])
            for row in snap.execute(
                f"SELECT id, content FROM memory_record WHERE id IN ({placeholders})", ids
            )
        }
        if any(not content.get(record_id, "").strip() for record_id in ids):
            raise SystemExit("an active record has no text to embed")
        records = [(record_id, content[record_id]) for record_id in index.record_ids]
        shard_dir = config.store_db.parent / "vectors" / BGE_MODEL
        if shard_dir.exists():
            raise SystemExit(
                f"{shard_dir} already exists; refusing to append a second BGE shard"
            )

        if not args.apply:
            print(
                json.dumps(
                    {
                        "mode": "dry-run",
                        "active": count,
                        "old_only": len(old),
                        "source": provenance,
                        "before": before,
                        "backup": str(args.backup) if args.backup else None,
                    },
                    indent=2,
                )
            )
            return 0

        live = sqlite3.connect(
            f"file:{Path(config.store_db).as_posix()}?mode=rw", uri=True, timeout=30
        )
        try:
            live.execute("PRAGMA busy_timeout=30000")
            for record_id, text in records:
                current = _live_content(live, record_id)
                if current != text:
                    raise SystemExit(f"live content changed for {record_id}; aborting before write")
            existing = int(
                live.execute(
                    "SELECT COUNT(*) FROM vector_entry WHERE model = ?", (BGE_MODEL,)
                ).fetchone()[0]
            )
            if existing:
                raise SystemExit(f"the live store already has {existing} BGE vector rows")
            try:
                write = persist_bge_vectors(
                    live,
                    Path(config.store_db).parent,
                    records,
                    index.matrix,
                    model=BGE_MODEL,
                    dim=BGE_DIM,
                )
                live.commit()
            except BaseException:
                live.rollback()
                shutil.rmtree(shard_dir, ignore_errors=True)
                raise
            print(json.dumps({"write": write, "before": before}, indent=2))
        finally:
            live.close()

    after = _hashes(config)
    with snapshot_connection(config) as (check, check_provenance):
        check_index = VectorIndex(
            Path(config.store_db).parent, check, BGE_MODEL, BGE_DIM
        )
        retriever, _ = build_retriever(
            config, check, embedder=bge, vector_index=check_index
        )
        safe = run_questions(questions, retriever, check, fusion="safe")
        sem = next((row for row in safe["questions"] if row["id"] == "S0-SEM-038"), None)
        bge_missing = int(
            check.execute(
                "SELECT COUNT(*) FROM memory_record r WHERE r.tombstoned=0 AND NOT EXISTS "
                "(SELECT 1 FROM vector_entry v WHERE v.record_id=r.id AND v.model=?)",
                (BGE_MODEL,),
            ).fetchone()[0]
        )
        hash_missing = len(old_only_ids(check))
        verify = {
            "records": safe["records"]["questions"],
            "recall_at_5": safe["recall_at_5"],
            "recall_at_20": safe["recall_at_20"],
            "strict_all_at_20": safe["strict_all_at_20"],
            "mrr_at_20": safe["mrr_at_20"],
            "failed_at_20": safe["failed_at_20"],
            "sem_038": {
                "rank": sem["first_relevant_rank"] if sem else None,
                "hit_at_20": bool(sem and sem["hit_at_20"]),
                "vector_rank": (
                    next(
                        (
                            rank
                            for rank, record_id in enumerate(sem["vector_ranked"], 1)
                            if record_id in set(sem["gold_record_ids"])
                        ),
                        None,
                    )
                    if sem
                    else None
                ),
            },
            "bge_missing": bge_missing,
            "hash_missing_old": hash_missing,
            "vector_rows": int(
                check.execute(
                    "SELECT COUNT(*) FROM vector_entry WHERE model=?", (BGE_MODEL,)
                ).fetchone()[0]
            ),
            "snapshot": check_provenance,
        }
    payload: dict[str, Any] = {
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "apply",
        "backup": str(args.backup),
        "model": BGE_MODEL,
        "dim": BGE_DIM,
        "source": provenance,
        "before": before,
        "after": after,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "verify": verify,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"wrote {args.out}")
    expected = {
        "recall_at_5": 0.9929,
        "recall_at_20": 1.0,
        "strict_all_at_20": 0.9787,
        "mrr_at_20": 0.8853,
        "failed_at_20": 0,
        "bge_missing": 0,
        "vector_rows": 222,
        "hash_missing_old": 49,
        "sem_038_rank": 1,
    }
    actual = {
        "recall_at_5": verify["recall_at_5"],
        "recall_at_20": verify["recall_at_20"],
        "strict_all_at_20": verify["strict_all_at_20"],
        "mrr_at_20": verify["mrr_at_20"],
        "failed_at_20": verify["failed_at_20"],
        "bge_missing": verify["bge_missing"],
        "vector_rows": verify["vector_rows"],
        "hash_missing_old": verify["hash_missing_old"],
        "sem_038_rank": verify["sem_038"]["rank"],
    }
    problems = [
        f"{name}: expected {expected[name]!r}, got {actual[name]!r}"
        for name in expected
        if actual[name] != expected[name]
    ]
    if problems:
        print(
            "live verification failed; the store was written and the verified backup is "
            f"{args.backup}: " + "; ".join(problems),
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
