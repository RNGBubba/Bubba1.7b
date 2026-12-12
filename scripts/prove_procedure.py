"""Save one real finished task as procedural memory in the live store.

Before any write, the whole live store is copied with the SQLite backup API
and the backup is verified against the source's table counts. The raw files
and the vector shard are copied too. The script then uses the normal
``MemoryFabric.save_procedure`` writer; it never writes a record by hand.

Run with the S1 venv:
    <S1 venv>/Scripts/python.exe scripts/prove_procedure.py
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.config import ProjectPaths  # noqa: E402
from bubba.cognition.memory.api import MemoryFabric  # noqa: E402
from bubba.cognition.memory.config import MemoryConfig  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from backup_memory import backup, verify  # noqa: E402

OUT = ROOT / "data" / "eval" / "memory" / "procedure_writer.json"
BACKUP_ROOT = ROOT / ".cache" / "procedure-backup"

TASK = (
    "Correct the 222/2,000/10,000 capacity table after the one-add pair was "
    "withdrawn, then rebuild the real store and re-run recall, restart and serving."
)
STEPS = (
    "Warm the encoder and discard three document encodes and three searches.",
    "Measure 50 real adds and 40 searches at 222, 2,000 and 10,000 records.",
    "Report median and p95 for add and search, and withdraw any single-add number.",
    "Rebuild the real-content store and re-run the 40-question recall split.",
    "Re-run the restart proof and one served answer, then record the results.",
)
NAME = "Correct the memory capacity measurement"
TRIGGER = "How do I correct the memory capacity measurement?"


def _copy_vectors(source: Path, target: Path) -> dict[str, int]:
    vectors = source / "vectors"
    if not vectors.is_dir():
        return {"files": 0, "bytes": 0, "source_files": 0, "source_bytes": 0}
    destination = target / "vectors"
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(vectors, destination)
    files = [path for path in destination.rglob("*") if path.is_file()]
    source_files = [path for path in vectors.rglob("*") if path.is_file()]
    result = {
        "files": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "source_files": len(source_files),
        "source_bytes": sum(path.stat().st_size for path in source_files),
    }
    if (result["files"], result["bytes"]) != (
        result["source_files"],
        result["source_bytes"],
    ):
        raise RuntimeError("the vector shard copy does not match the source")
    return result


def main() -> int:
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    paths = ProjectPaths.from_env(ROOT)
    live_store = paths.store
    config = MemoryConfig.from_paths(paths)
    if config.store.resolve() != live_store.resolve():
        raise SystemExit(f"refusing: {config.store} is not the live store")
    started = time.time()
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("procedure-before-%Y%m%d-%H%M%S")
    copied = backup(live_store, BACKUP_ROOT, stamp=stamp)
    verified = verify(
        Path(copied["database"]), source=live_store / "memory.sqlite3"
    )
    vectors = _copy_vectors(live_store, Path(copied["target"]))
    if not verified["ok"]:
        raise SystemExit(f"backup failed verification: {verified['problems']}")
    if copied["tables"].get("procedure") != copied["source_tables"].get("procedure"):
        raise SystemExit("procedures changed during the backup")
    if copied["tables"].get("memory_record") != copied["source_tables"].get("memory_record"):
        raise SystemExit("records changed during the backup")

    fabric = MemoryFabric(config)
    try:
        before = fabric.stats()
        before_procedures = fabric.procedures()
        result = fabric.save_procedure(
            NAME,
            STEPS,
            task=TASK,
            outcome="success",
            confidence=0.9,
            trigger=TRIGGER,
            source="vault/30 Memory/S5 Real Content Memory 2026-12-12.md",
        )
        after = fabric.stats()
        after_procedures = fabric.procedures()
    finally:
        fabric.close()

    payload = {
        "ok": True,
        "store": str(live_store),
        "database": str(config.db_path),
        "task": TASK,
        "backup": {
            "target": copied["target"],
            "database": copied["database"],
            "raw_archive": copied["raw_archive"],
            "vectors": vectors,
            "verify": verified,
        },
        "before": {
            "records": before["records"],
            "procedures": len(before_procedures),
            "by_kind": before["by_kind"],
        },
        "writer": result,
        "procedure": next(
            (
                row
                for row in after_procedures
                if row["id"] == result["procedure_id"]
            ),
            None,
        ),
        "after": {
            "records": after["records"],
            "procedures": len(after_procedures),
            "by_kind": after["by_kind"],
        },
        "elapsed_seconds": round(time.time() - started, 3),
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("before", "writer", "after", "backup")}, indent=2))
    print(f"wrote {OUT}")
    return 0 if payload["writer"].get("created") or payload["writer"].get("duplicate") else 1


if __name__ == "__main__":
    raise SystemExit(main())
