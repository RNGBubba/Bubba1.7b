"""Measure the real-content store on 40 project questions.

Run with the S1 venv:
    <S1 venv>/Scripts/python.exe scripts/eval_real_memory.py

The question file names a file and a full Markdown heading. Gold record ids are
all chunks from that file and heading. The split is the honest number:
``same_words`` reuses the document's terms, ``different_words`` asks the same
thing in other terms.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.real_store import load_real_fabric  # noqa: E402

QUESTIONS = ROOT / "data" / "eval" / "memory" / "real_questions.json"
OUT = ROOT / "data" / "eval" / "memory" / "real_recall.json"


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


def main() -> int:
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    payload = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    questions = payload["questions"]
    if len(questions) != 40:
        raise SystemExit(f"expected 40 questions, got {len(questions)}")
    load_started = time.perf_counter()
    fabric, config = load_real_fabric(ROOT)
    load_seconds = time.perf_counter() - load_started
    # The fabric constructor loads BGE. This second search is a real warmup;
    # the load time above is the time to open the saved store and load BGE.
    fabric.search("memory store", limit=1)
    try:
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
            raise SystemExit(f"question gold headings have no chunks: {missing[:5]}")
        rows: list[dict[str, Any]] = []
        for question in questions:
            gold = rows_by_key[(question["path"], question["heading"])]
            hits = fabric.search(question["question"], limit=20)[:20]
            ids = [str(hit["record_id"]) for hit in hits]
            rank = next((index for index, record_id in enumerate(ids, start=1) if record_id in gold), None)
            rows.append(
                {
                    **question,
                    "gold_ids": gold,
                    "ranked": ids,
                    "first_relevant_rank": rank,
                    "hit_at_5": rank is not None and rank <= 5,
                    "hit_at_20": rank is not None and rank <= 20,
                    "reciprocal_rank": round(1.0 / rank, 4) if rank else 0.0,
                }
            )
        same = [row for row in rows if row["split"] == "same_words"]
        different = [row for row in rows if row["split"] == "different_words"]
        result = {
            "ok": True,
            "store": str(config.db_path),
            "serving_root": str(config.store.parent),
            "embedder": fabric.embedder.name,
            "fusion": config.fusion,
            "load_seconds": round(load_seconds, 3),
            "counts": {
                "records": int(
                    fabric.con.execute(
                        "SELECT COUNT(*) FROM memory_record WHERE tombstoned = 0"
                    ).fetchone()[0]
                ),
                "bge_rows": int(
                    fabric.con.execute(
                        "SELECT COUNT(*) FROM vector_entry WHERE model = ?",
                        (fabric.embedder.name,),
                    ).fetchone()[0]
                ),
            },
            "overall": _metrics(rows),
            "same_words": _metrics(same),
            "different_words": _metrics(different),
            "questions": rows,
            "note": "Recall is any gold chunk at k; MRR uses the first gold at 20. The gold is the file and full heading named by the question.",
        }
    finally:
        fabric.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("store", "load_seconds", "overall", "same_words", "different_words")}, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
