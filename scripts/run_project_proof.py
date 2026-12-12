"""Run the project proof in a child, then restore the live store from its parent.

The proof child writes to the live store. The parent starts it with an existing
verified snapshot, waits for every child handle to close, and only then swaps
the snapshot back. That avoids Windows keeping memory.sqlite3 open in the same
process that tries to delete it.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backup_memory import verify  # noqa: E402
from prove_memory_projects import OUT, _snapshot_store  # noqa: E402
from restore_memory_store import restore  # noqa: E402

STORE = ROOT / "store"
PROOF = ROOT / "scripts" / "prove_memory_projects.py"


def _counts(database: Path) -> dict[str, int]:
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        names = (
            "raw_blob",
            "memory_record",
            "record_revision",
            "session",
            "assertion",
            "contradiction",
            "graph_node",
            "graph_edge",
            "procedure",
            "evidence_pack",
            "pass_run",
            "vector_entry",
        )
        return {
            name: int(connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
            for name in names
        }
    finally:
        connection.close()


def _active(database: Path) -> int:
    connection = sqlite3.connect(f"file:{database.as_posix()}?mode=ro", uri=True)
    try:
        return int(
            connection.execute(
                "SELECT COUNT(*) FROM memory_record WHERE status='active' AND tombstoned=0"
            ).fetchone()[0]
        )
    finally:
        connection.close()


def _proof_rows(ids: list[str]) -> int:
    if not ids:
        return -1
    connection = sqlite3.connect(
        f"file:{(STORE / 'memory.sqlite3').as_posix()}?mode=ro", uri=True
    )
    try:
        placeholders = ",".join("?" for _ in ids)
        return int(
            connection.execute(
                f"SELECT COUNT(*) FROM memory_record WHERE id IN ({placeholders})", ids
            ).fetchone()[0]
        )
    finally:
        connection.close()


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="bubba-project-proof-run-"))
    snapshot = work / "store"
    _snapshot_store(snapshot)
    check = verify(snapshot / "memory.sqlite3", source=STORE / "memory.sqlite3")
    result: dict = {
        "snapshot": "<temporary verified snapshot; removed after proof>",
        "snapshot_verified": check["ok"],
        "pre_counts": _counts(STORE / "memory.sqlite3"),
        "pre_active": _active(STORE / "memory.sqlite3"),
    }
    child = subprocess.run(
        [
            sys.executable,
            str(PROOF),
            "--no-restore",
            "--snapshot",
            str(snapshot),
        ],
        cwd=str(ROOT),
        timeout=300,
    )
    result["proof_child_exit"] = child.returncode
    try:
        proof = json.loads(OUT.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        proof = {"ok": False, "error": f"proof did not write a result: {exc}"}
    result.update(proof)
    result["snapshot_verified"] = check["ok"]
    result["pre_counts"] = _counts(STORE / "memory.sqlite3") if "pre_counts" not in result else result["pre_counts"]
    result["pre_active"] = _active(STORE / "memory.sqlite3") if "pre_active" not in result else result["pre_active"]
    try:
        restored = restore(snapshot)
        result["restore"] = {
            key: value for key, value in restored.items() if key != "snapshot"
        }
        result["restored"] = True
        result["post_counts"] = _counts(STORE / "memory.sqlite3")
        result["post_active"] = _active(STORE / "memory.sqlite3")
        ids = [
            value
            for key in (
                "alpha_record_id",
                "beta_record_id",
                "shared_record_id",
                "alpha_procedure_record_id",
                "beta_procedure_record_id",
                "shared_procedure_record_id",
            )
            if (value := result.get(key))
        ]
        result["restored_proof_rows"] = _proof_rows(ids)
        result["ok"] = bool(
            result.get("proof_ok")
            and result["restored"]
            and result.get("snapshot_verified")
            and result.get("restored_proof_rows") == 0
            and result.get("post_counts") == result.get("pre_counts")
            and result.get("post_active") == result.get("pre_active")
        )
    except Exception as exc:  # noqa: BLE001 - keep the snapshot and the reason
        result["restore_error"] = f"{type(exc).__name__}: {exc}"
        result["ok"] = False
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: result.get(key)
                for key in (
                    "ok",
                    "proof_ok",
                    "proof_child_exit",
                    "snapshot_verified",
                    "restored",
                    "restored_proof_rows",
                    "post_counts",
                    "answer",
                    "answer_ms",
                    "restore_error",
                )
            },
            indent=2,
        )
    )
    if result.get("ok"):
        shutil.rmtree(work, ignore_errors=True)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
