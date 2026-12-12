"""Write a packed token cache for a dataset, so training skips text encoding.

The cache is one ``*.npy`` per parquet shard: int32 token ids in document order,
made with the model's own tokenizer. ``data.make_batches`` reads it when the
folder exists, which takes the encode step out of the step loop.

    python trainer/pretokenize.py --dataset <folder> --tokenizer <model> \
        --out <the token cache folder>/<name>

Nothing outside ``--out`` is written, and nothing on ``C:`` is touched.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import paths as common_paths  # noqa: E402

from data import shard_files  # noqa: E402

# A setting, not a drive letter (configs/paths.json).
DEFAULT_OUT = common_paths.resolve("token_cache_root")


def pretokenize(
    dataset: Path,
    tokenizer_folder: Path,
    out: Path,
    limit_rows: int = 0,
    limit_shards: int = 0,
) -> dict[str, object]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_folder), trust_remote_code=True)
    out.mkdir(parents=True, exist_ok=True)
    shards = shard_files(dataset)
    if limit_shards:
        shards = shards[:limit_shards]
    if not shards:
        raise SystemExit(f"no parquet shards under {dataset}")
    written: list[str] = []
    total_tokens = 0
    total_rows = 0
    started = time.perf_counter()
    import pyarrow.parquet as pq

    for index, shard in enumerate(shards):
        # One cache file per parquet shard keeps the area split visible on disk.
        area = shard.stem
        target = out / f"{index:03d}-{area}.npy"
        ids: list[int] = []
        reader = pq.ParquetFile(shard)
        present = set(reader.schema_arrow.names)
        columns = [name for name in ("text", "messages") if name in present]
        for batch in reader.iter_batches(batch_size=256, columns=columns):
            values = batch.to_pydict()
            texts = values.get("text") or []
            messages = values.get("messages") or []
            for row_index in range(len(texts)):
                text = texts[row_index]
                if not text and row_index < len(messages) and messages[row_index]:
                    text = "\n".join(str(item.get("content") or "") for item in messages[row_index])
                if text:
                    ids.extend(tokenizer(str(text), add_special_tokens=False)["input_ids"])
                total_rows += 1
                if limit_rows and total_rows >= limit_rows:
                    break
            if limit_rows and total_rows >= limit_rows:
                break
        array = np.asarray(ids, dtype=np.int32)
        np.save(target, array)
        written.append(target.name)
        total_tokens += int(array.size)
        if limit_rows and total_rows >= limit_rows:
            break
    seconds = time.perf_counter() - started
    manifest = {
        "dataset": str(dataset),
        "tokenizer": str(tokenizer_folder),
        "files": written,
        "rows": total_rows,
        "tokens": total_tokens,
        "seconds": round(seconds, 1),
        "tokens_per_second": round(total_tokens / seconds, 1) if seconds else None,
    }
    (out / "cache.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--limit-rows", type=int, default=0)
    parser.add_argument("--limit-shards", type=int, default=0)
    args = parser.parse_args()
    out = args.out or (DEFAULT_OUT / args.dataset.resolve().name)
    if str(out).lower().startswith("c:"):
        raise SystemExit("the token cache must not go on C:, use E: or F:")
    print(
        json.dumps(
            pretokenize(args.dataset, args.tokenizer, out, args.limit_rows, args.limit_shards),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
