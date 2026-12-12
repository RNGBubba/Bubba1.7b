"""Measure every shard on disk and write one manifest the plan and site can read.

    python scripts/measure_mix.py --dataset <mix> [--workers 8]

This is the only number the mix has: rows are encoded the way the trainer
encodes them, the total is summed per area, and ``mix_manifest.json`` is written
next to the shards. Build counters that disagree with this file are replaced by
it, not kept beside it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "TrainWebsite", ROOT / "TrainWebsite" / "trainer"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

TOKENIZER = None


def _load() -> None:
    global TOKENIZER
    if TOKENIZER is None:
        from build_mix_v2 import default_export
        from transformers import AutoTokenizer

        TOKENIZER = AutoTokenizer.from_pretrained(
            str(default_export("bubba-7b-a1b-0125")), trust_remote_code=True
        )


def count_shard(path_str: str) -> dict:
    from data import encode_row

    _load()
    path = Path(path_str)
    rows = 0
    tokens = 0
    area = None
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            rows += 1
            area = area or row.get("area")
            tokens += len(encode_row(row, TOKENIZER, "auto")[0])
    return {"shard": path.name, "area": area or path.name.split("-")[1], "rows": rows, "tokens": tokens}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--target", type=int, default=1_200_400_000)
    args = parser.parse_args()

    folder = args.dataset / "shards"
    shards = sorted(folder.glob("area-*.parquet"))
    started = time.time()
    per_area: dict[str, dict[str, int]] = defaultdict(lambda: {"shards": 0, "rows": 0, "tokens": 0})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(count_shard, [str(path) for path in shards], chunksize=1):
            bucket = per_area[result["area"]]
            bucket["shards"] += 1
            bucket["rows"] += result["rows"]
            bucket["tokens"] += result["tokens"]
    size = sum(path.stat().st_size for path in shards)
    total_tokens = sum(bucket["tokens"] for bucket in per_area.values())
    manifest = {
        "measured_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset": str(args.dataset),
        "target_tokens": args.target,
        "total_tokens": total_tokens,
        "percent_of_target": round(total_tokens * 100 / args.target, 2),
        "rows": sum(bucket["rows"] for bucket in per_area.values()),
        "shards": len(shards),
        "bytes": size,
        "gb": round(size / 1e9, 2),
        "areas": {
            name: {
                **bucket,
                "percent_of_mix": round(bucket["tokens"] * 100 / total_tokens, 2),
            }
            for name, bucket in sorted(per_area.items())
        },
        "seconds": round(time.time() - started, 1),
    }
    out = args.dataset / "mix_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("total_tokens", "percent_of_target", "rows", "shards", "gb")}))
    for name, bucket in manifest["areas"].items():
        print(f"  {name:<9} {bucket['tokens']:>12,}  {bucket['percent_of_mix']:>5.1f}%  "
              f"{bucket['rows']:>9,} rows  {bucket['shards']:>3} shards")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
