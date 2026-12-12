"""Restore a whole-store snapshot over the live memory store.

The caller must close every database handle first. This command is used after
the project proof child exits, so Windows has no open memory.sqlite3 handle.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from pathlib import Path

from _bootstrap import ROOT


def restore(snapshot: Path, store: Path | None = None) -> dict:
    live = (store or ROOT / "store").resolve()
    snapshot = snapshot.resolve()
    database = snapshot / "memory.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(f"no database in snapshot {snapshot}")
    check = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
        counts = {
            name: int(check.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
            for name in (
                "memory_record",
                "assertion",
                "graph_node",
                "graph_edge",
                "procedure",
                "vector_entry",
            )
        }
    finally:
        check.close()
    if integrity != "ok":
        raise RuntimeError(f"snapshot integrity_check said {integrity!r}")
    if live.exists():
        shutil.rmtree(live)
    shutil.copytree(snapshot, live)
    for suffix in ("-wal", "-shm"):
        Path(str(live / "memory.sqlite3") + suffix).unlink(missing_ok=True)
    return {
        "restored": str(live),
        "snapshot": str(snapshot),
        "integrity": integrity,
        "counts": counts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Restore a whole memory-store snapshot")
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--store", default=None)
    args = parser.parse_args(argv)
    payload = restore(Path(args.snapshot), Path(args.store) if args.store else None)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
