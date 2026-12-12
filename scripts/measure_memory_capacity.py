"""Measure add-one time, store bytes and vector rows at 222 and 2,000 records.

The benchmark copies the live v2 store to a temporary folder on E: and adds
synthetic records to the copy with BGE. It never opens the live store for
writing and it removes the temporary copy afterwards.

Run with the S1 venv:
    <S1 venv>/Scripts/python.exe scripts/measure_memory_capacity.py
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TMP = ROOT.parent / "BubbaAIv2-tmp"
OUT = ROOT / "data" / "eval" / "memory" / "capacity.json"
BGE = "bge-small-en-v1.5"


def _copytree(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target)


def _bytes(path: Path) -> int:
    return sum(
        item.stat().st_size
        for item in path.rglob("*")
        if item.is_file() and not any(part.startswith("backup-") for part in item.parts)
    )


def _counts(con: sqlite3.Connection) -> dict[str, int]:
    con.row_factory = sqlite3.Row
    return {
        "active_records": int(
            con.execute("SELECT COUNT(*) AS n FROM memory_record WHERE tombstoned = 0").fetchone()["n"]
        ),
        "all_records": int(
            con.execute("SELECT COUNT(*) AS n FROM memory_record").fetchone()["n"]
        ),
        "bge_rows": int(
            con.execute(
                "SELECT COUNT(*) AS n FROM vector_entry WHERE model = ?", (BGE,)
            ).fetchone()["n"]
        ),
        "all_vector_rows": int(
            con.execute("SELECT COUNT(*) AS n FROM vector_entry").fetchone()["n"]
        ),
    }


def main() -> int:
    if ROOT.name != "BubbaAIv2" or not (ROOT / "store").is_dir():
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    TMP.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="memory-capacity-", dir=str(TMP)))
    copy_root = work / "root"
    copy_store = copy_root / "store"
    try:
        _copytree(ROOT / "store", copy_store)
        sys.path.insert(0, str(ROOT))
        from bubba.cognition.memory.api import MemoryFabric
        from bubba.cognition.memory.config import MemoryConfig
        from bubba.cognition.memory.embeddings import BgeEmbedder
        from bubba.util import normalize_text, sha256_text

        config = MemoryConfig(
            root=copy_root,
            store=copy_store,
            vault=copy_root / "vault",
            inbox=copy_root / "inbox",
            reports=copy_root / "reports",
            db_path=copy_store / "memory.sqlite3",
            embedder=BGE,
        )
        if config.db_path.resolve() == (ROOT / "store" / "memory.sqlite3").resolve():
            raise SystemExit("refusing: the benchmark resolved to the live store")
        fabric = MemoryFabric(config, embedder=BgeEmbedder())
        try:
            before = _counts(fabric.con)
            size_222 = _bytes(copy_store)
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            started = time.perf_counter()
            first = fabric.observe(
                f"Capacity probe {stamp} at two hundred twenty two: the amber buoy is north.",
                kind="semantic",
                source="capacity-benchmark",
                record_id=f"rec_capacity_{stamp}_0223",
                extract=False,
            )
            add_222_ms = (time.perf_counter() - started) * 1000.0
            after_222 = _counts(fabric.con)
            start_count = after_222["active_records"]
            if start_count != 223:
                raise SystemExit(f"expected 223 active records after the first add, got {start_count}")
            batch_started = time.perf_counter()
            # Fill to 2,000 with one batched BGE encode per chunk. The two timed
            # probes below still use the normal ``observe`` path; this middle
            # batch exists only to reach the target without 1,778 Python calls.
            for chunk_start in range(start_count + 1, 2001, 64):
                indexes = list(range(chunk_start, min(chunk_start + 64, 2001)))
                texts = [
                    f"Capacity record {index} is synthetic; the marker is CAP-{index:04d}."
                    for index in indexes
                ]
                vectors = fabric.embedder.embed(texts)
                with fabric.transaction():
                    for offset, index in enumerate(indexes):
                        content = texts[offset]
                        raw_id = fabric.raw.put_text(
                            content,
                            media_type="text/plain",
                            meta={"kind": "observation", "source": "capacity-benchmark"},
                        )
                        record_id = f"rec_capacity_{index:04d}"
                        fabric.records.create(
                            "semantic",
                            content,
                            raw_id=raw_id,
                            meta={"source": "capacity-benchmark"},
                            extractor_version=fabric.config.extractor_version,
                            record_id=record_id,
                        )
                        fabric.vector.upsert(
                            record_id,
                            vectors[offset],
                            sha256_text(normalize_text(content)),
                        )
            at_2000 = _counts(fabric.con)
            batch_ms = (time.perf_counter() - batch_started) * 1000.0
            size_2000 = _bytes(copy_store)
            if at_2000["active_records"] != 2000:
                raise SystemExit(f"expected 2,000 active records, got {at_2000['active_records']}")
            # Add one more while the store already holds 2,000 records.
            started = time.perf_counter()
            fabric.observe(
                f"Capacity probe {stamp} at two thousand: the copper marker is east.",
                kind="semantic",
                source="capacity-benchmark",
                record_id=f"rec_capacity_{stamp}_2001",
                extract=False,
            )
            add_2000_ms = (time.perf_counter() - started) * 1000.0
            after_2000 = _counts(fabric.con)
            result = {
                "ok": True,
                "embedder": BGE,
                "at_222": {
                    "records": before["active_records"],
                    "vector_rows": before["all_vector_rows"],
                    "bge_rows": before["bge_rows"],
                    "store_bytes": size_222,
                    "add_one_ms": round(add_222_ms, 3),
                    "record_id": first["record_id"],
                },
                "at_2000": {
                    "records": at_2000["active_records"],
                    "vector_rows": at_2000["all_vector_rows"],
                    "bge_rows": at_2000["bge_rows"],
                    "store_bytes": size_2000,
                    "add_one_ms": round(add_2000_ms, 3),
                    "record_id": f"rec_capacity_{stamp}_2001",
                },
                "after_add_at_2000": after_2000,
                "batch_to_2000_ms": round(batch_ms, 3),
                "note": "The 2,000-store add-one time is the 2,001st record, measured while 2,000 records existed; the 2,000 row is the state before that add. The temporary copy is removed.",
            }
        finally:
            fabric.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
