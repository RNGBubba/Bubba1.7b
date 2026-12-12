"""Parquet -> token batches for the Bubba trainer.

Downloads are stored as zstd parquet shards with two columns: ``text`` and
``messages`` (a JSON string). Text datasets can be packed into fixed
``seq_len + 1`` streams; chat datasets stay conversation-aligned.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parent.parent
try:  # imported as part of the app, where TrainWebsite/ is already on the path
    from common import local_data, paths
    from common.splits import split_bounds
except ImportError:  # run as a script from TrainWebsite/: append, never prepend
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from common import local_data, paths
    from common.splits import split_bounds

LOG = logging.getLogger("trainer.data")


def dataset_manifest(config: dict[str, Any]) -> dict[str, Any]:
    folder = Path(config.get("dataset_path") or "")
    if folder.is_file():
        folder = folder.parent
    manifest = (
        folder.parent / "manifest.json" if folder.name == "shards" else folder / "manifest.json"
    )
    try:
        return json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "rows": int(config.get("dataset_rows") or 0),
            "format": config.get("dataset_format") or "text",
            "id": config.get("dataset_id"),
        }


def shard_files(folder: str | Path) -> list[Path]:
    """The row files a run reads, whatever the folder holds.

    A downloaded dataset is parquet shards; a folder the owner imported keeps
    its own files, so the same reader serves both and the run form needs no
    special step (TW-local).
    """

    return local_data.data_files(folder)


def iter_rows(
    folder: str | Path, start: int = 0, end: int | None = None
) -> Iterator[dict[str, Any]]:
    """Yield rows in file order, skipping before ``start`` and after ``end``."""

    seen = 0
    for path in shard_files(folder):
        if path.suffix.lower() == ".parquet":
            try:
                reader = pq.ParquetFile(path)
                count = reader.metadata.num_rows
            except Exception:  # noqa: BLE001 - one unreadable file must not stop a run
                continue
            if seen + count <= start:
                seen += count
                continue
            # ``tools`` is optional: shards written before tool support have no
            # such column, and asking pyarrow for a missing column is an error.
            present = set(reader.schema_arrow.names)
            columns = [name for name in ("text", "messages", "tools") if name in present]
            for batch in reader.iter_batches(batch_size=16, columns=columns):
                values = batch.to_pydict()
                texts = values.get("text") or []
                messages = values.get("messages") or []
                tools = values.get("tools") or []
                # A file may hold only one of the two: a hand-made parquet with
                # text and no messages is a dataset, not a broken shard.
                for index in range(max(len(texts), len(messages))):
                    row_index = seen
                    seen += 1
                    if row_index < start:
                        continue
                    if end is not None and row_index >= end:
                        return
                    yield {
                        "text": texts[index] if index < len(texts) else None,
                        "messages": messages[index] if index < len(messages) else None,
                        "tools": tools[index] if index < len(tools) else None,
                    }
            continue
        for record in local_data.iter_records(path):
            row = local_data.normalise(record)
            if row is None:
                continue
            row_index = seen
            seen += 1
            if row_index < start:
                continue
            if end is not None and row_index >= end:
                return
            yield row


def _chat_messages(value: Any) -> list[dict[str, Any]] | None:
    if not value:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, list):
        return None
    out: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or item.get("from") or "user")
        content = item.get("content", item.get("value", ""))
        if isinstance(content, list):
            content = " ".join(
                str(part.get("text", part)) if isinstance(part, dict) else str(part)
                for part in content
            )
        message: dict[str, Any] = {"role": role, "content": str(content)}
        # A tool row keeps its calls: the template writes them, and a chat row
        # that dropped them would train an empty assistant turn.
        calls = item.get("tool_calls")
        if isinstance(calls, list) and calls:
            message["tool_calls"] = calls
        if item.get("name"):
            message["name"] = str(item["name"])
        out.append(message)
    return out or None


def _tool_schemas(value: Any) -> list[dict[str, Any]] | None:
    """The tool definitions for one row, as the chat template expects them.

    Stored as a JSON string in the ``tools`` column so a shard keeps one schema
    for all formats. A tool-call sample without its schema teaches the model to
    call functions it was never shown, which is worse than no tool data.
    """

    if not value:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return None
    tools = [item for item in value if isinstance(item, dict)]
    return tools or None


def encode_row(
    row: dict[str, Any],
    tokenizer: Any,
    preferred: str = "auto",
) -> tuple[list[int], str]:
    """Return token ids and the format actually used (``text`` or ``chat``)."""

    messages = _chat_messages(row.get("messages")) if preferred in {"auto", "chat"} else None
    if messages:
        try:
            tools = _tool_schemas(row.get("tools"))
            if tools:
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False, tools=tools
                )
            else:
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
        except Exception:  # noqa: BLE001 - fall back to a plain role transcript
            LOG.warning("chat template failed; using a plain role transcript", exc_info=True)
            rendered = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        eos = tokenizer.eos_token_id
        if eos is not None and (not ids or ids[-1] != eos):
            ids.append(int(eos))
        return [int(value) for value in ids], "chat"

    text = row.get("text")
    if text is None:
        text = ""
    ids = tokenizer(str(text), add_special_tokens=True)["input_ids"]
    eos = tokenizer.eos_token_id
    if eos is not None and (not ids or ids[-1] != eos):
        ids.append(int(eos))
    return [int(value) for value in ids], "text"


def _shuffled(
    rows: Iterator[dict[str, Any]], buffer: int, rng: random.Random
) -> Iterator[dict[str, Any]]:
    """A small document-level shuffle without holding the dataset in RAM."""

    if buffer <= 1:
        yield from rows
        return
    pending: list[dict[str, Any]] = []
    for row in rows:
        pending.append(row)
        if len(pending) >= buffer:
            index = rng.randrange(len(pending))
            pending[index], pending[-1] = pending[-1], pending[index]
            yield pending.pop()
    while pending:
        index = rng.randrange(len(pending))
        pending[index], pending[-1] = pending[-1], pending[index]
        yield pending.pop()


def make_batches(
    config: dict[str, Any],
    tokenizer: Any,
    split: str = "train",
    shuffle: bool = True,
    skip_batches: int = 0,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield ``{input_ids, labels, tokens}`` batches forever (train) once (eval).

    ``skip_batches`` fast-forwards a resumed stream. The packed cache jumps by
    index; the parquet path still has to read the rows because the shuffle
    depends on them, so a resume there is slower by design.
    """

    manifest = dataset_manifest(config)
    total = int(manifest.get("rows") or config.get("dataset_rows") or 0)
    seq_len = int(config.get("seq_len") or 4096)
    batch_size = max(1, int(config.get("batch_size") or 1))
    preferred = str(manifest.get("format") or "auto")
    if preferred not in {"auto", "text", "chat"}:
        preferred = "auto"

    # One rule for the dashboard and the trainer (TW-19, TW-24). Eval is the
    # tail, so training keeps the head; a recorded validation split wins.
    eval_rows, train_rows = split_bounds(total, manifest.get("validation_rows"))
    if split == "eval":
        start, end = train_rows, total or None
    else:
        start, end = 0, train_rows or None
    folder = config.get("dataset_path") or ""

    cache = token_cache_dir(config)
    if cache is not None and bool(config.get("packing", True)):
        yield from packed_batches(cache, config, split, skip_batches=skip_batches)
        return

    packing = bool(config.get("packing", True)) and preferred != "chat" and split == "train"
    rng = random.Random(int(config.get("seed") or 3407) + (0 if split == "train" else 991))
    buffer = 256 if (shuffle and split == "train") else 1
    skip_remaining = max(0, int(skip_batches)) if split == "train" else 0

    while True:
        rows = iter_rows(folder, start, end)
        if split == "train" and shuffle:
            rows = _shuffled(rows, buffer, rng)
        pending: list[dict[str, torch.Tensor]] = []
        tokens: list[int] = []
        for row in rows:
            ids, used = encode_row(row, tokenizer, preferred)
            if used == "text" and packing:
                tokens.extend(ids)
                while len(tokens) >= seq_len + 1:
                    chunk = tokens[: seq_len + 1]
                    del tokens[: seq_len + 1]
                    sample = {
                        "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                        "labels": torch.tensor(chunk[1:], dtype=torch.long),
                        "tokens": len(chunk) - 1,
                    }
                    pending.append(sample)
                    if len(pending) >= batch_size:
                        if skip_remaining:
                            skip_remaining -= 1
                            pending = []
                            continue
                        yield _collate(pending)
                        pending = []
                continue

            ids = ids[: seq_len + 1]
            if len(ids) < 2:
                continue
            sample = {
                "input_ids": torch.tensor(ids[:-1], dtype=torch.long),
                "labels": torch.tensor(ids[1:], dtype=torch.long),
                "tokens": len(ids) - 1,
            }
            pending.append(sample)
            if len(pending) >= batch_size:
                if skip_remaining:
                    skip_remaining -= 1
                    pending = []
                    continue
                yield _collate(pending)
                pending = []

        if pending:
            if skip_remaining:
                skip_remaining -= 1
                pending = []
            else:
                yield _collate(pending)
        if split == "eval":
            return


def prefetched(
    stream: Iterator[dict[str, torch.Tensor]],
    workers: int = 0,
    pin: bool = False,
    depth: int = 0,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield batches ahead of the step loop on background threads.

    The generator itself is not thread safe, so one lock guards ``next(stream)``;
    the point is to overlap the *waiting* (parquet decode, tokenizer, numpy)
    with the GPU step, not to run two decoders at once. Threads, not processes:
    the batch tensors are already in memory, so nothing needs pickling, and a
    weak CPU gains nothing from a second decoder fighting the GIL.

    ``pin`` copies the batch into page-locked memory, so the copy to the card
    can be asynchronous. ``workers`` 0 keeps the plain stream.
    """

    if workers <= 0 and not pin:
        yield from stream
        return

    import queue
    import threading

    if workers <= 0:
        for batch in stream:
            yield _pinned(batch) if pin else batch
        return

    pending: queue.Queue[Any] = queue.Queue(maxsize=max(2, depth or workers * 2))
    spent = object()
    lock = threading.RLock()
    failures: list[BaseException] = []
    state = {"stopped": 0, "failed": False}

    def worker() -> None:
        try:
            while True:
                with lock:
                    try:
                        batch = next(stream)
                    except StopIteration:
                        with lock:
                            state["stopped"] += 1
                            last = state["stopped"] >= len(threads)
                            failed = state["failed"]
                        # Only the last worker ends a clean stream. A failed
                        # worker never lets this sentinel overtake its error.
                        if last and not failed:
                            pending.put(spent)
                        return
                pending.put(_pinned(batch) if pin else batch)
        except BaseException as exc:  # a bad shard must not leave the step loop waiting
            with lock:
                state["failed"] = True
                failures.append(exc)
            pending.put(exc)

    threads = [
        threading.Thread(target=worker, name=f"bubba-prefetch-{index}", daemon=True)
        for index in range(max(1, workers))
    ]
    for thread in threads:
        thread.start()
    try:
        while True:
            item = pending.get()
            if isinstance(item, BaseException):
                raise item
            if item is spent:
                if failures:
                    raise failures[0]
                return
            yield item
    finally:
        for thread in threads:
            thread.join(timeout=1.0)


def _pinned(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Page-locked copy of one batch, when the card can take an async copy."""

    if not torch.cuda.is_available():
        return batch
    out = dict(batch)
    for key in ("input_ids", "labels"):
        value = batch.get(key)
        if isinstance(value, torch.Tensor) and not value.is_pinned():
            out[key] = value.pin_memory()
    return out


def token_cache_dir(config: dict[str, Any]) -> Path | None:
    """The pre-tokenised shard folder for this dataset, when one was written.

    A cache is one ``*.npy`` per area holding int32 token ids in document order,
    packed with the model's own tokenizer. It removes the encode step from the
    step loop completely, which matters on a weak CPU and at long context.
    """

    if not bool(config.get("token_cache", True)):
        return None
    raw = config.get("token_cache_path")
    if raw:
        folder = Path(str(raw))
        return folder if any(folder.glob("*.npy")) else None
    stem = Path(str(config.get("dataset_path") or "")).name or str(config.get("dataset_id") or "")
    if not stem:
        return None
    # The cache folder is a setting like every other big folder: no drive here.
    root = Path(os.environ.get("BUBBA_TOKEN_CACHE") or paths.resolve("token_cache_root"))
    folder = root / stem
    return folder if any(folder.glob("*.npy")) else None


def packed_batches(
    folder: Path,
    config: dict[str, Any],
    split: str = "train",
    skip_batches: int = 0,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield packed batches straight from the token cache, no text encoding."""

    import numpy as np

    seq_len = int(config.get("seq_len") or 4096)
    batch_size = max(1, int(config.get("batch_size") or 1))
    shards = sorted(folder.glob("*.npy"))
    if not shards:
        return
    # Eval reads the tail of the cache, training the rest: the same rule the
    # parquet path uses, so a score stays comparable between the two paths.
    if split == "eval" and len(shards) > 1:
        shards = shards[-1:]
    elif split == "train" and len(shards) > 1:
        shards = shards[:-1]
    # A cache with one shard still trains: refusing it would leave the reader
    # with no batch forever, and a short proof cache often has one shard.
    skip_remaining = max(0, int(skip_batches)) if split == "train" else 0
    pending: list[dict[str, torch.Tensor]] = []
    while True:
        for shard in shards:
            tokens = np.load(shard, mmap_mode="r")
            usable = (len(tokens) // (seq_len + 1)) * (seq_len + 1)
            for start in range(0, usable, seq_len + 1):
                chunk = np.asarray(tokens[start : start + seq_len + 1], dtype=np.int64)
                pending.append(
                    {
                        "input_ids": torch.from_numpy(chunk[:-1]),
                        "labels": torch.from_numpy(chunk[1:]),
                        "tokens": seq_len,
                    }
                )
                if len(pending) >= batch_size:
                    if skip_remaining:
                        skip_remaining -= 1
                        pending = []
                        continue
                    yield _collate(pending)
                    pending = []
            if split == "eval":
                break
        if split == "eval":
            return


def _collate(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    width = max(int(sample["input_ids"].numel()) for sample in samples)
    # Pad to a multiple of 64 to keep kernels happy and shapes stable.
    width = max(8, ((width + 63) // 64) * 64)
    input_ids = torch.zeros((len(samples), width), dtype=torch.long)
    labels = torch.full((len(samples), width), -100, dtype=torch.long)
    for index, sample in enumerate(samples):
        length = min(width, int(sample["input_ids"].numel()))
        input_ids[index, :length] = sample["input_ids"][:length]
        labels[index, :length] = sample["labels"][:length]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "tokens": sum(int(sample["tokens"]) for sample in samples),
    }


def estimate_steps(config: dict[str, Any]) -> int:
    manifest = dataset_manifest(config)
    rows = int(manifest.get("rows") or config.get("dataset_rows") or 0)
    per_step = max(1, int(config.get("batch_size") or 1) * int(config.get("grad_accum") or 1))
    if rows and int(config.get("max_steps") or 0) == 0:
        return max(1, math.ceil(rows / per_step))
    return int(config.get("max_steps") or 0)
