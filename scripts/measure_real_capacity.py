"""Warm, repeated capacity measurement at 222, 2,000 and 10,000 real records.

Run with the S1 venv after ``build_real_memory.py``:
    <S1 venv>/Scripts/python.exe scripts/measure_real_capacity.py

Each size is a real-content store. The 222 and 2,000 stores are built from the
first N unique chunks. The 10,000 store is a copy of the built real store, so
the main store is not modified. Each copy is deleted after its run.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.real_store import (  # noqa: E402
    load_real_fabric,
    measure_store,
)

TMP = ROOT / ".cache" / "real-capacity"
OUT = ROOT / "data" / "eval" / "memory" / "real_capacity.json"
SIZES = (222, 2_000, 10_000)
QUESTIONS = tuple(
    question["question"]
    for question in json.loads(
        (ROOT / "data" / "eval" / "memory" / "real_questions.json").read_text(
            encoding="utf-8"
        )
    )["questions"]
)


def main() -> int:
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    real, _config = load_real_fabric(ROOT)
    try:
        main_counts = {
            "records": int(
                real.con.execute(
                    "SELECT COUNT(*) FROM memory_record WHERE tombstoned = 0"
                ).fetchone()[0]
            ),
            "bge_rows": int(
                real.con.execute(
                    "SELECT COUNT(*) FROM vector_entry WHERE model = 'bge-small-en-v1.5'"
                ).fetchone()[0]
            ),
        }
    finally:
        real.close()
    if main_counts["records"] < SIZES[-1]:
        raise SystemExit(f"the real store has {main_counts['records']} records; 10,000 needed")
    TMP.mkdir(parents=True, exist_ok=True)
    results = []
    try:
        for size in SIZES:
            work = TMP / str(size)
            result = measure_store(
                ROOT,
                store=work,
                target=size,
                questions=QUESTIONS,
                adds=50,
                base_store=(ROOT / "real-store" / "store") if size == SIZES[-1] else None,
            )
            result["store"] = str(ROOT / "real-store" / "store") if size == SIZES[-1] else "temporary real prefix"
            results.append(result)
            print(json.dumps(result, indent=2))
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    payload = {
        "ok": True,
        "sizes": list(SIZES),
        "main_store": str(ROOT / "real-store" / "store"),
        "main_store_records": main_counts["records"],
        "add_count": 50,
        "search_count": len(QUESTIONS),
        "warmup": "three document encodes and three searches per size before timing",
        "note": (
            "The 222 and 2,000 stores are real-content prefixes. The 10,000 store "
            "is a copy of the main real store. Every add uses the normal observe "
            "path on real held-out chunks. Search is measured before the adds, at "
            "the stated size. The temporary copies are deleted."
        ),
        "results": results,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
