"""Migrate the live memory store to per-project rows and print the counts.

The backup is verified against the source before the migration starts. Every
old row goes to the named default project. Counts are measured before and
after, so a lost row is visible instead of assumed away.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from _bootstrap import ROOT

from backup_memory import verify
from bubba.cognition.memory.config import DEFAULT_PROJECT
from bubba.cognition.memory.db import SCHEMA_VERSION, connect, table_counts


def _counts_read_only(database: Path) -> dict[str, int]:
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        return table_counts(connection)
    finally:
        connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Migrate memory rows to projects")
    parser.add_argument("--store", default=str(ROOT / "store"))
    parser.add_argument("--backup", required=True, help="backup directory with memory.sqlite3")
    parser.add_argument("--out", default=str(ROOT / "data" / "eval" / "memory" / "project_migration.json"))
    args = parser.parse_args(argv)

    store = Path(args.store)
    database = store / "memory.sqlite3"
    backup_db = Path(args.backup) / "memory.sqlite3"
    check = verify(backup_db, source=database)
    if not check["ok"]:
        raise SystemExit(f"backup is not verified: {check['problems']}")

    before = _counts_read_only(database)
    connection = connect(database)
    try:
        after = table_counts(connection)
        project_rows = {}
        for table in (
            "memory_record",
            "assertion",
            "contradiction",
            "graph_node",
            "graph_edge",
            "procedure",
        ):
            rows = connection.execute(
                f"SELECT project_id, COUNT(*) AS n FROM {table} GROUP BY project_id ORDER BY project_id"
            ).fetchall()
            project_rows[table] = {row["project_id"]: int(row["n"]) for row in rows}
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    finally:
        connection.close()

    changed = {name: (before[name], after[name]) for name in before if before[name] != after[name]}
    payload = {
        "ok": not changed,
        "default_project": DEFAULT_PROJECT,
        "schema_version": version,
        "expected_schema_version": SCHEMA_VERSION,
        "backup": str(backup_db),
        "backup_verified": check["ok"],
        "before": before,
        "after": after,
        "changed_counts": changed,
        "project_rows": project_rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
