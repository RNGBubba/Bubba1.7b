"""Build the separate real-content memory store from the project's own words.

Run with the S1 venv (FastEmbed/ONNX):
    <S1 venv>/Scripts/python.exe scripts/build_real_memory.py

The live store at ``<project>/store`` is never opened. The real profile is
``configs/memory-real.json``; its serving root is ``<project>/real-store`` and
its database is ``real-store/store/memory.sqlite3``.

The chunk rule can be passed after the measured arm decision:
``--chunk-chars 256 --overlap 32`` and, only if that arm wins, ``--drop-heading``.
The source is read from the frozen snapshot recorded by ``freeze_corpus.py``
unless ``--corpus-root`` names another verified snapshot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.real_corpus import (  # noqa: E402
    MAX_RECORDS,
    chunk_count,
    corpus_digest,
)
from bubba.cognition.memory.real_store import build_store  # noqa: E402

OUT = ROOT / "data" / "eval" / "memory" / "real_store.json"
SNAPSHOT = ROOT / "data" / "eval" / "memory" / "corpus_snapshot.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-chars", type=int, default=96)
    parser.add_argument("--overlap", type=int, default=16)
    parser.add_argument(
        "--drop-heading",
        action="store_true",
        help="drop the heading from the chunk text; metadata still keeps it",
    )
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=None,
        help="a frozen source snapshot; defaults to the recorded snapshot",
    )
    args = parser.parse_args(argv)
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    if not SNAPSHOT.is_file():
        raise SystemExit(f"run scripts/freeze_corpus.py first: {SNAPSHOT} is missing")
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    corpus_root = (args.corpus_root or Path(snapshot["snapshot_root"])).resolve()
    digest = corpus_digest(corpus_root)
    if digest["sha256"] != snapshot["sha256"]:
        raise SystemExit(
            f"the corpus snapshot changed: {digest['sha256']} != {snapshot['sha256']}"
        )
    unique_total = chunk_count(
        corpus_root,
        dedupe=True,
        chunk_chars=args.chunk_chars,
        overlap=args.overlap,
    )
    limit = min(MAX_RECORDS, unique_total)
    result = build_store(
        ROOT,
        limit=limit,
        chunk_chars=args.chunk_chars,
        overlap=args.overlap,
        keep_heading=not args.drop_heading,
        corpus_root=corpus_root,
    )
    raw_total = chunk_count(
        corpus_root,
        dedupe=False,
        chunk_chars=args.chunk_chars,
        overlap=args.overlap,
    )
    result["candidate_chunks"] = raw_total
    result["unique_chunks"] = unique_total
    result["beyond_cap"] = max(0, raw_total - result["candidates_seen"])
    result["config"] = str(ROOT / "configs" / "memory-real.json")
    result["corpus_sha256"] = digest["sha256"]
    result["corpus_root"] = str(corpus_root)
    result["note"] = (
        f"Real project content only: vault, README/INVENTORY/plan, project docs, "
        f"code comments and docstrings. Chunks are {args.chunk_chars} characters "
        f"with {args.overlap} overlap and "
        + ("do not carry the heading in text (heading remains in metadata)."
           if args.drop_heading
           else "carry the file path and heading.")
        + " Duplicate bodies are skipped."
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
