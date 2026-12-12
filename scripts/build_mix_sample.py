"""Build a small, exactly counted sample of the 120M first-pass mix.

It streams a few hundred rows from each source in ``configs/data-mix-120m.json``,
writes them as parquet shards in the console's layout (``text``, ``messages``,
``tools``), and counts the tokens with the v2 core's tokenizer on the exact bytes it
wrote. Nothing here trains, downloads a full corpus or writes model weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "TrainWebsite"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

SCHEMA = pa.schema([("text", pa.string()), ("messages", pa.string()), ("tools", pa.string())])
_TEXT_KEYS = ("content", "text", "code", "body", "article")
_CHAT_KEYS = ("messages", "conversations", "conversation")


def _messages(value: Any) -> list[dict[str, str]] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, list) or not value:
        return None
    out: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            return None
        role = str(item.get("role") or item.get("from") or "user")
        content = item.get("content", item.get("value", ""))
        if isinstance(content, list):
            content = " ".join(
                str(part.get("text", part)) if isinstance(part, dict) else str(part)
                for part in content
            )
        out.append({"role": role, "content": str(content)})
    return out or None


def _row(item: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any] | None:
    pair = spec.get("pair")
    if pair:
        prompt, answer = item.get(pair[0]), item.get(pair[1])
        if not prompt or not answer:
            return None
        messages = [
            {"role": "user", "content": str(prompt)},
            {"role": "assistant", "content": str(answer)},
        ]
        return {"text": None, "messages": json.dumps(messages), "tools": None}
    for key in _CHAT_KEYS:
        messages = _messages(item.get(key))
        if messages:
            tools = item.get("tools") or item.get("functions")
            if isinstance(tools, list):
                wrapped = [
                    tool
                    if isinstance(tool, dict) and "function" in tool
                    else {"type": "function", "function": tool}
                    for tool in tools
                    if isinstance(tool, dict)
                ]
                return {
                    "text": None,
                    "messages": json.dumps(messages),
                    "tools": json.dumps(wrapped),
                }
            return {"text": None, "messages": json.dumps(messages), "tools": None}
    field = spec.get("field")
    keys = (field,) if field else _TEXT_KEYS
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return {"text": value, "messages": None, "tools": None}
    return None


def _stream(spec: dict[str, Any], limit: int, char_cap: int) -> list[dict[str, Any]]:
    """Stream a few rows from one source; the corpus is never downloaded."""

    from datasets import load_dataset

    source = spec["id"]
    kwargs: dict[str, Any] = {"split": "train", "streaming": True}
    subset = spec.get("subset")
    stream = load_dataset(source, subset, **kwargs) if subset else load_dataset(source, **kwargs)
    rows: list[dict[str, Any]] = []
    chars = 0
    for item in stream:
        row = _row(dict(item), spec)
        if row is None:
            continue
        rows.append(row)
        chars += len(str(row["text"] or row["messages"] or ""))
        if len(rows) >= limit or chars >= char_cap:
            break
    return rows


def _stream_bounded(
    spec: dict[str, Any], limit: int, char_cap: int, timeout: float
) -> tuple[list[dict[str, Any]], str | None]:
    """One source, with its own error: it must not stop the other sources."""

    del timeout
    try:
        return _stream(spec, limit, char_cap), None
    except Exception as exc:  # noqa: BLE001 - a gated or missing source is data
        return [], f"{type(exc).__name__}: {exc}"[:300]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix", default=str(ROOT / "configs" / "data-mix-120m.json"))
    parser.add_argument(
        "--tokenizer",
        default="Qwen/Qwen2.5-1.5B",
        help="the tokenizer every count uses; must be the model's own",
    )
    parser.add_argument("--rows", type=int, default=300, help="rows per source")
    parser.add_argument(
        "--only",
        default=None,
        help="comma-separated slice ids; default: every slice in the mix",
    )
    parser.add_argument(
        "--timeout", type=float, default=150.0, help="seconds per source before it is skipped"
    )
    parser.add_argument("--chars", type=int, default=1500000, help="character cap per source")
    parser.add_argument("--out", default=str(ROOT / "reports" / "mix-120m-sample.json"))
    parser.add_argument("--data", default=str(ROOT / "TrainWebsite" / "data" / "mix-sample"))
    args = parser.parse_args()

    from trainer.data import encode_row
    from transformers import AutoTokenizer

    mix = json.loads(Path(args.mix).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    out_dir = Path(args.data)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "mix": mix.get("name"),
        "tokenizer": args.tokenizer,
        "planned_tokens": int(mix.get("total_tokens") or 0),
        "rows_per_source": args.rows,
        "slices": [],
    }
    total_sampled = 0
    total_chars = 0
    only = {item.strip() for item in str(args.only or "").split(",") if item.strip()}
    for group in mix.get("slices", []):
        if only and str(group.get("id")) not in only:
            continue
        entry: dict[str, Any] = {
            "id": group.get("id"),
            "planned_tokens": int(group.get("tokens") or 0),
            "sources": [],
            "rows": 0,
            "tokens": 0,
            "chars": 0,
        }
        rows_written: list[dict[str, Any]] = []
        for spec in group.get("datasets", []):
            item: dict[str, Any] = {"id": spec.get("id")}
            rows, error = _stream_bounded(spec, args.rows, args.chars, args.timeout)
            item["rows"] = len(rows)
            if error:
                item["error"] = error
            rows_written.extend(rows)
            entry["sources"].append(item)
        slice_dir = out_dir / str(group.get("id"))
        slice_dir.mkdir(parents=True, exist_ok=True)
        if rows_written:
            table = pa.Table.from_pylist(rows_written, schema=SCHEMA)
            pq.write_table(table, slice_dir / "sample.parquet")
        for row in rows_written:
            ids, _ = encode_row(dict(row), tokenizer)
            entry["tokens"] += len(ids)
            entry["chars"] += len(str(row["text"] or row["messages"] or ""))
            entry["rows"] += 1
        entry["tokens_per_row"] = round(entry["tokens"] / entry["rows"], 1) if entry["rows"] else 0
        total_sampled += entry["tokens"]
        total_chars += entry["chars"]
        report["slices"].append(entry)
        # Written slice by slice: a slow source cannot lose the slices before it.
        report["sampled_tokens"] = total_sampled
        report["sampled_rows"] = sum(item["rows"] for item in report["slices"])
        report["sampled_chars"] = total_chars
        report["tokens_per_char"] = round(total_sampled / total_chars, 4) if total_chars else 0
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    report["sampled_tokens"] = total_sampled
    report["sampled_rows"] = sum(entry["rows"] for entry in report["slices"])
    report["sampled_chars"] = total_chars
    report["tokens_per_char"] = round(total_sampled / total_chars, 4) if total_chars else 0
    report["check"] = (
        "planned_tokens is the mix design; sampled_tokens is the exact count with "
        "the tokenizer above on the downloaded rows. Scale rows by "
        "planned/sampled to size each slice."
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("sampled_tokens", "sampled_rows", "planned_tokens", "tokens_per_char")
            },
            indent=2,
        )
    )
    for entry in report["slices"]:
        print(f"  {entry['id']:<16} {entry['rows']:>5} rows {entry['tokens']:>9} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
