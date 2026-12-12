"""Build the separate real-content memory store from the project's own words.

Run with the S1 venv (FastEmbed/ONNX):
    <S1 venv>/Scripts/python.exe scripts/build_real_memory.py

The live store at ``<project>/store`` is never opened. The real profile is
``configs/memory-real.json``; its serving root is ``<project>/real-store`` and
its database is ``real-store/store/memory.sqlite3``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.real_corpus import MAX_RECORDS, chunk_count  # noqa: E402
from bubba.cognition.memory.real_store import build_store  # noqa: E402

OUT = ROOT / "data" / "eval" / "memory" / "real_store.json"


def main() -> int:
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    raw_total = chunk_count(ROOT, dedupe=False)
    unique_total = chunk_count(ROOT)
    result = build_store(ROOT, limit=MAX_RECORDS)
    result["candidate_chunks"] = raw_total
    result["unique_chunks"] = unique_total
    result["beyond_cap"] = max(0, raw_total - result["candidates_seen"])
    result["config"] = str(ROOT / "configs" / "memory-real.json")
    result["note"] = (
        "Real project content only: vault, README/INVENTORY/plan, project docs, "
        "code comments and docstrings. Build output, caches, binaries, data and "
        "run folders are excluded. Chunks are 96 characters with 16 overlap and "
        "carry the file path and heading. Duplicate bodies are skipped."
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
