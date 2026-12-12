"""Freeze the real-corpus source files into one hashed snapshot.

The chunk arms must read the same bytes. Other owners edit this tree while a
measurement runs, so the arm script points ``corpus_root`` at this copy and
records the snapshot hash. The snapshot holds only the files the real corpus
reads; stores, caches and data folders are not copied.

Run with the S1 venv:
    <S1 venv>/Scripts/python.exe scripts/freeze_corpus.py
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

from bubba.cognition.memory.real_corpus import _source_files, corpus_digest  # noqa: E402

OUT = ROOT / "data" / "eval" / "memory" / "corpus_snapshot.json"
SNAPSHOTS = ROOT / ".cache" / "chunk-snapshots"


def main() -> int:
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    stamp = time.strftime("%Y%m%dT%H%M%S")
    target = SNAPSHOTS / stamp
    if target.exists():
        raise SystemExit(f"snapshot already exists: {target}")
    target.mkdir(parents=True)
    source = _source_files(ROOT)
    for path in source:
        relative = path.relative_to(ROOT)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    source_digest = corpus_digest(ROOT)
    snapshot_digest = corpus_digest(target)
    if source_digest["sha256"] != snapshot_digest["sha256"]:
        raise SystemExit("the frozen snapshot does not match the source files")
    payload = {
        "ok": True,
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_root": str(ROOT),
        "snapshot_root": str(target),
        "sha256": snapshot_digest["sha256"],
        "file_count": snapshot_digest["file_count"],
        "files": snapshot_digest["files"],
        "bytes": sum(path.stat().st_size for path in target.rglob("*") if path.is_file()),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("when", "snapshot_root", "sha256", "file_count", "bytes")}, indent=2))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
