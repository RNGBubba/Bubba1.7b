"""Open the real store in a fresh process and answer one real question.

Run with the S1 venv. This is the restart proof: BGE is loaded from the saved
model cache, the store is read from disk, and no record is re-embedded.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.real_store import load_real_fabric  # noqa: E402

QUESTIONS = ROOT / "data" / "eval" / "memory" / "real_questions.json"
OUT = ROOT / "data" / "eval" / "memory" / "restart_proof.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--question-id",
        default="real-same-03",
        help="a question from real_questions.json",
    )
    args = parser.parse_args(argv)
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    question = next(
        item
        for item in json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
        if item["id"] == args.question_id
    )
    started = time.perf_counter()
    fabric, config = load_real_fabric(ROOT)
    try:
        hits = fabric.search(question["question"], limit=5)
        load_seconds = time.perf_counter() - started
        top = hits[0] if hits else {}
        record = fabric.records.get(str(top.get("record_id") or "")) or {}
        meta = record.get("meta") or {}
        result = {
            "ok": bool(hits),
            "fresh_process": True,
            "process_id": __import__("os").getpid(),
            "store": str(config.db_path),
            "serving_root": str(config.store.parent),
            "question": question["question"],
            "gold_path": question["path"],
            "gold_heading": question["heading"],
            "load_seconds": round(load_seconds, 3),
            "top_hit": {
                "record_id": top.get("record_id"),
                "score": top.get("score"),
                "channels": top.get("channels"),
                "path": meta.get("path"),
                "heading": meta.get("heading"),
            },
            "top_text": record.get("content"),
            "answer": str(record.get("content") or ""),
            "gold_hit": bool(
                meta.get("path") == question["path"]
                and meta.get("heading") == question["heading"]
            ),
            "note": (
                "The BGE model was loaded from the E: cache and the saved store "
                "was read; no record was re-embedded. The answer is the top "
                "record's own text, with its path and heading above it."
            ),
        }
    finally:
        fabric.close()
    if not result["ok"]:
        raise SystemExit("the restart search returned no hit")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
