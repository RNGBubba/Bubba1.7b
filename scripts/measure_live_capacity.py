"""Measure the live memory store as it is now, without writing it.

The live database is copied with the SQLite backup API, the raw and vector
stores are copied beside it, and the copy is checked before the measurement.
The add sample writes only to that copy. BGE runs on the CPU.

Usage::

    python scripts/measure_live_capacity.py
    python scripts/measure_live_capacity.py --searches 40 --adds 50
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from _bootstrap import ROOT

from backup_memory import backup, verify
from bubba.cognition.memory.real_store import measure_store

QUESTIONS_FILE = ROOT / "data" / "eval" / "memory" / "questions.jsonl"
REPORT = ROOT / "data" / "eval" / "memory" / "live_capacity.json"


def _counts(database: Path) -> dict[str, int]:
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        return {
            "active_records": int(
                connection.execute(
                    "SELECT count(*) FROM memory_record "
                    "WHERE tombstoned = 0 AND status = 'active'"
                ).fetchone()[0]
            ),
            "all_records": int(
                connection.execute("SELECT count(*) FROM memory_record").fetchone()[0]
            ),
            "bge_rows": int(
                connection.execute(
                    "SELECT count(*) FROM vector_entry WHERE model = ?",
                    ("bge-small-en-v1.5",),
                ).fetchone()[0]
            ),
            "procedures": int(connection.execute("SELECT count(*) FROM procedure").fetchone()[0]),
        }
    finally:
        connection.close()


def _questions(count: int) -> list[str]:
    values = []
    for line in QUESTIONS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        question = str(item.get("question") or "").strip()
        if question:
            values.append(question)
        if len(values) >= count:
            break
    if len(values) < count:
        raise RuntimeError(f"{QUESTIONS_FILE} has only {len(values)} questions; {count} needed")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default=str(ROOT / "store"))
    parser.add_argument("--adds", type=int, default=50)
    parser.add_argument("--searches", type=int, default=40)
    parser.add_argument("--out", default=str(REPORT))
    parser.add_argument("--keep", action="store_true", help="keep the temporary copy")
    args = parser.parse_args(argv)

    live = Path(args.store).resolve()
    live_counts = _counts(live / "memory.sqlite3")
    work = Path(tempfile.mkdtemp(prefix="bubba-live-capacity-"))
    base = work / "live-snapshot"
    try:
        record = backup(live, work, stamp="live-snapshot")
        target = Path(record["target"])
        checked = verify(target / "memory.sqlite3", source=live / "memory.sqlite3")
        if not checked["ok"]:
            raise RuntimeError(f"live backup failed verification: {checked['problems']}")
        for name in ("raw", "vectors"):
            source = live / name
            if source.is_dir():
                shutil.copytree(source, target / name)
        copy_counts = _counts(target / "memory.sqlite3")
        if copy_counts["active_records"] != live_counts["active_records"]:
            raise RuntimeError(
                f"copy has {copy_counts['active_records']} active records; "
                f"live has {live_counts['active_records']}"
            )
        measured = measure_store(
            ROOT,
            store=work / "measured-store",
            target=live_counts["active_records"],
            questions=_questions(args.searches),
            adds=args.adds,
            base_store=target,
        )
        payload = {
            "ok": True,
            "date": time.strftime("%Y-%m-%d"),
            "ran_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "store": str(live),
            "source": "live store snapshot; the live database was opened read-only",
            "snapshot_counts": live_counts,
            "copy_counts": copy_counts,
            "backup": {
                "database": record["database"],
                "bytes": record["database_bytes"],
                "verify": checked,
            },
            "measurement": measured,
            "search_record_count": live_counts["active_records"],
            "add_record_count": live_counts["active_records"],
            "after_add_record_count": measured["after_adds"]["active_records"],
            "embedder": "bge-small-en-v1.5 on CPU; CUDA_VISIBLE_DEVICES is empty",
        }
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0
    finally:
        if args.keep:
            print(f"kept temporary copy at {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
