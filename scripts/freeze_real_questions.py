"""Freeze the 40 real questions with their gold record ids.

Run once against the current real-content store, before any retrieval arm:

    <S1 venv>/Scripts/python.exe scripts/freeze_real_questions.py

The frozen file is the test set for every later arm. It records the store
path, database hash, active/BGE counts and the 256/32 chunk rule. Gold is the
record id set for the path and full heading named by the question. The
different-words half is the paraphrase set; the same-words half runs beside it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

QUESTIONS = ROOT / "data" / "eval" / "memory" / "real_questions.json"
MANIFEST = ROOT / "data" / "eval" / "memory" / "real_store.json"
STORE = ROOT / "real-store" / "store" / "memory.sqlite3"
OUT = ROOT / "data" / "eval" / "memory" / "real_questions_frozen_2026-12-12.json"
BGE = "bge-small-en-v1.5"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _gold_by_heading(
    connection: sqlite3.Connection,
) -> dict[tuple[str, str], list[str]]:
    rows: dict[tuple[str, str], list[str]] = {}
    for row in connection.execute(
        "SELECT id, meta FROM memory_record "
        "WHERE tombstoned = 0 AND status IN ('active','disputed')"
    ):
        meta = json.loads(row["meta"] or "{}")
        key = (str(meta.get("path") or ""), str(meta.get("heading") or ""))
        rows.setdefault(key, []).append(str(row["id"]))
    return rows


def _length_bucket(question: str) -> str:
    words = len(question.split())
    if words <= 8:
        return "short"
    if words >= 18:
        return "long"
    return "medium"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=QUESTIONS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--expected", type=int, default=40)
    args = parser.parse_args()
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    if not STORE.is_file():
        raise SystemExit(f"missing real store: {STORE}")
    source = json.loads(args.source.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    questions = source["questions"]
    if len(questions) != args.expected:
        raise SystemExit(f"expected {args.expected} questions, got {len(questions)}")
    if len({row["id"] for row in questions}) != len(questions):
        raise SystemExit("question ids are not unique")
    if {row["split"] for row in questions} != {"same_words", "different_words"}:
        raise SystemExit("the frozen set needs both splits")
    half = args.expected // 2
    if sum(row["split"] == "same_words" for row in questions) != half:
        raise SystemExit(f"expected {half} same-words questions")
    if sum(row["split"] == "different_words" for row in questions) != half:
        raise SystemExit(f"expected {half} different-words questions")
    before = _sha256(STORE)
    connection = sqlite3.connect(f"file:{STORE.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        gold = _gold_by_heading(connection)
        frozen: list[dict[str, Any]] = []
        for question in questions:
            source_heading = str(question["heading"])
            store_heading = str(question.get("store_heading") or source_heading)
            key = (str(question["path"]), store_heading)
            ids = gold.get(key, [])
            if not ids:
                raise SystemExit(f"gold heading has no records: {key}")
            frozen.append(
                {
                    "id": question["id"],
                    "split": question["split"],
                    "question": question["question"],
                    "path": question["path"],
                    "heading": store_heading,
                    "source_heading": source_heading,
                    "length": _length_bucket(str(question["question"])),
                    "multi_gold": len(ids) > 1,
                    "gold_ids": sorted(ids),
                }
            )
        counts = {
            "records": int(
                connection.execute(
                    "SELECT COUNT(*) FROM memory_record WHERE tombstoned = 0"
                ).fetchone()[0]
            ),
            "active": int(
                connection.execute(
                    "SELECT COUNT(*) FROM memory_record "
                    "WHERE tombstoned = 0 AND status = 'active'"
                ).fetchone()[0]
            ),
            "bge_rows": int(
                connection.execute(
                    "SELECT COUNT(*) FROM vector_entry WHERE model = ?", (BGE,)
                ).fetchone()[0]
            ),
        }
    finally:
        connection.close()
    after = _sha256(STORE)
    if before != after:
        raise SystemExit("the read-only open changed the database hash")
    payload = {
        "note": (
            "Frozen before the S10/S11 paraphrase arms. Gold is the set of records "
            "for the named path and full heading. Same words is the control; "
            "different words is the paraphrase set. Length is computed from the "
            "question; multi_gold means the heading has more than one record."
        ),
        "frozen_on": "2026-12-12",
        "source": str(args.source.resolve()),
        "source_sha256": _sha256(args.source),
        "store": str(STORE),
        "store_sha256": before,
        "counts": counts,
        "chunk_chars": int(manifest["chunk_chars"]),
        "chunk_overlap": int(manifest["chunk_overlap"]),
        "embedder": BGE,
        "questions": frozen,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    length_counts = {
        bucket: sum(row["length"] == bucket for row in frozen)
        for bucket in ("short", "medium", "long")
    }
    print(
        json.dumps(
            {
                "out": str(args.out),
                "questions": len(frozen),
                "same": sum(row["split"] == "same_words" for row in frozen),
                "different": sum(
                    row["split"] == "different_words" for row in frozen
                ),
                "length": length_counts,
                "multi_gold": sum(row["multi_gold"] for row in frozen),
                "counts": counts,
                "store_sha256": before,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
