"""Prove the live v2 memory store is writable with BGE, then clean up.

Run with the S1 venv (it has fastembed):
    <S1 venv>/Scripts/python.exe scripts/verify_memory_write.py

The proof record has a unique id and source, both indexes must hold it before
success, an unconfirmed forget must refuse, and a confirmed forget plus vector
compaction must leave no path back to it. The live active record count returns
to 222. The file is a verification artifact; it does not copy the store.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.api import open_memory  # noqa: E402

STORE = ROOT / "store"
OUT = ROOT / "data" / "eval" / "memory" / "write_proof.json"
BGE = "bge-small-en-v1.5"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def size(path: Path) -> int:
    return sum(
        item.stat().st_size
        for item in path.rglob("*")
        if item.is_file() and not any(part.startswith("backup-") for part in item.parts)
    )


def counts(fabric) -> dict[str, int]:
    return {
        "active_records": int(
            fabric.con.execute(
                "SELECT COUNT(*) AS n FROM memory_record WHERE tombstoned = 0"
            ).fetchone()["n"]
        ),
        "all_records": int(
            fabric.con.execute("SELECT COUNT(*) AS n FROM memory_record").fetchone()["n"]
        ),
        "bge_rows": int(
            fabric.con.execute(
                "SELECT COUNT(*) AS n FROM vector_entry WHERE model = ?", (BGE,)
            ).fetchone()["n"]
        ),
        "all_vector_rows": int(
            fabric.con.execute("SELECT COUNT(*) AS n FROM vector_entry").fetchone()["n"]
        ),
    }


def main() -> int:
    if ROOT.name != "BubbaAIv2" or not (ROOT / "store").is_dir():
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    before_db = sha256(STORE / "memory.sqlite3")
    before = counts(open_memory(ROOT))
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    record_id = f"rec_runtime_proof_{stamp}"
    source = "live-runtime-proof"
    phrase = f"Runtime proof {stamp}: the glass ferry docks at pier nine with token ORION-9274."
    fabric = open_memory(ROOT)
    if fabric.config.embedder != BGE:
        raise SystemExit(f"refusing: live embedder is {fabric.config.embedder!r}, not {BGE}")
    try:
        written = fabric.observe(
            phrase,
            kind="semantic",
            source=source,
            record_id=record_id,
            extract=False,
        )
        if not written["created"] or written["record_id"] != record_id:
            raise SystemExit(f"write did not create the requested id: {written}")
        if fabric.vector.entry(record_id) is None:
            raise SystemExit("vector row is missing after a successful write")
        keyword = fabric.con.execute(
            "SELECT 1 FROM doc WHERE record_id = ?", (record_id,)
        ).fetchone()
        if keyword is None:
            raise SystemExit("keyword row is missing after a successful write")
        hits = fabric.search("ORION-9274 glass ferry pier nine", limit=5)
        top = hits[0] if hits else {}
        if top.get("record_id") != record_id:
            raise SystemExit(f"new record is not the top hit: {top}")
        channels = sorted(set(top.get("channels") or []))
        if "lexical" not in channels or "vector" not in channels:
            raise SystemExit(f"new record was not found by both arms: {channels}")
        refused = False
        try:
            fabric.forget(record_id)
        except PermissionError:
            refused = True
        if not refused:
            raise SystemExit("unconfirmed forget was not refused")
        if fabric.vector.entry(record_id) is None:
            raise SystemExit("unconfirmed forget removed the vector despite refusal")
        deleted = fabric.forget(record_id, reason="live-write-proof", confirm=True)
        if fabric.vector.entry(record_id) is not None:
            raise SystemExit("confirmed forget left the vector entry")
        if any(hit["record_id"] == record_id for hit in fabric.search("ORION-9274", limit=20)):
            raise SystemExit("forgotten record is still returned")
        compact = fabric.vector.compact()
        after = counts(fabric)
        result = {
            "ok": True,
            "record_id": record_id,
            "source": source,
            "kind": "semantic",
            "top_hit": top.get("record_id"),
            "top_channels": channels,
            "unconfirmed_forget_refused": refused,
            "confirmed_forget": deleted["deleted"],
            "vector_after_forget": fabric.vector.entry(record_id),
            "compact": compact,
            "before": before,
            "after": after,
            "db_sha256_before": before_db,
            "db_sha256_after": sha256(STORE / "memory.sqlite3"),
            "store_bytes_after": size(STORE),
            "bge_shard_bytes_after": (STORE / "vectors" / BGE / "vectors.f32").stat().st_size,
        }
    finally:
        fabric.close()
    if result["after"]["active_records"] != before["active_records"]:
        raise SystemExit("active record count changed after cleanup")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
