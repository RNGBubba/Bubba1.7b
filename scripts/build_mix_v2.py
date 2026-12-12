"""Build the Bubba-Mix-v2 parquet shards: one builder, named slices.

Each slice in ``configs/mix-v2.json`` names its source, its row shape and its
filter. A local folder is read before the network, and a local path is relative
to ``datasets_root`` in ``configs/paths.json``, so no drive letter is written
into a script. The output is the console's layout, ``area-<area>-<number>.parquet``
with ``text``, ``messages`` and ``tools``, which is what the token cache and the
trainer both read.

Free space on the output drive is checked before the first byte is fetched: a
build that cannot finish is stopped, not half-written.

    python scripts/build_mix_v2.py --config configs/mix-v2.json \\
        --out <datasets_root>/bubba-mix-v2 --slices opencodeinstruct --budget

``--budget`` runs each slice to its planned token count; ``--rows N`` stops it
after N kept rows instead, which is the batch-0 probe.
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
for _path in (ROOT, ROOT / "TrainWebsite", ROOT / "TrainWebsite" / "trainer"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from common import paths as site_paths  # noqa: E402

try:
    from tool_rows import TOOL_FORMATS as _TOOL_FORMATS  # noqa: E402,F401
    from tool_rows import convert_tool_row  # noqa: E402
except ImportError:  # imported as scripts.build_mix_v2
    from scripts.tool_rows import convert_tool_row  # noqa: E402

SCHEMA = pa.schema(
    [
        ("text", pa.string()),
        ("messages", pa.string()),
        ("tools", pa.string()),
        ("area", pa.string()),
        ("source", pa.string()),
    ]
)
# A row whose assistant turn holds a call: the tool list has to travel with the
# row and every segment, or the model is asked to call a function it never saw.
TOOL_FORMATS = {
    "toucan_native",
    "toolace_native",
    "calc_native",
    "w2c_native",
    "nemotron_native",
}
SEGMENT_FORMATS = TOOL_FORMATS | {"trajectory"}
SHARD_ROWS = 2000
OVERSIZE_DROPPED = 0
FREE_GB = 120.0
PROGRESS_ROWS = 20000


def _messages(prompt: str, answer: str) -> str:
    return json.dumps(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
    )


def _json_score(value: Any) -> float:
    """The lowest score in OpenCodeInstruct's llm_judgement object."""

    try:
        payload = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError:
        return 0.0
    if not isinstance(payload, dict):
        return 0.0
    scores = [
        float(item.get("score") or 0)
        for item in payload.values()
        if isinstance(item, dict) and "score" in item
    ]
    return min(scores) if scores else 0.0


def _tests(value: Any) -> list[str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    return [str(item).strip() for item in value or [] if str(item).strip()]


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    return value if isinstance(value, list) else []


def convert(item: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any] | None:
    """One source row -> ``{text, messages, tools}``, or None when it fails."""

    kind = spec.get("format")
    if kind == "code_with_tests":
        # The tests belong in the prompt: the trainer keeps the head of a chat
        # row and cuts the tail, so tests after the answer are never trained on.
        tests = _tests(item.get("unit_tests"))
        if not tests:
            return None
        prompt = (
            f"{str(item.get('input') or '').strip()}\n\n"
            "Your function must pass these tests:\n" + "\n".join(tests[:10])
        )
        return {
            "text": None,
            "messages": _messages(prompt, str(item.get("output") or "")),
            "tools": None,
        }
    if kind == "tools_chat":
        messages, tools = item.get("messages"), item.get("tools")
        messages, tools = _as_list(messages), _as_list(tools)
        if not messages or not tools:
            return None
        return {"text": None, "messages": json.dumps(messages), "tools": json.dumps(tools)}
    if kind == "long_doc":
        # A long record set with one question. The answer cites the record it
        # came from, so the row tests finding it again, not recalling it.
        paragraphs = _as_list(item.get(spec.get("paragraphs") or "paragraphs"))
        question = str(item.get(spec.get("question") or "question") or "").strip()
        answer = str(item.get(spec.get("answer") or "answer") or "").strip()
        if not paragraphs or not question or not answer:
            return None
        support: set[int] = set()
        for step in _as_list(item.get("question_decomposition")):
            if isinstance(step, dict) and step.get("paragraph_support_idx") is not None:
                support.add(int(step["paragraph_support_idx"]))
        picked: list[int] = []
        for index in support:
            if 0 <= index < len(paragraphs):
                picked.append(index)
        for index in range(len(paragraphs)):
            if len(picked) >= min(8, len(paragraphs)):
                break
            if index not in picked:
                picked.append(index)
        blocks = []
        for index in sorted(picked):
            paragraph = paragraphs[index] if isinstance(paragraphs[index], dict) else {}
            text = " ".join(str(paragraph.get("paragraph_text") or "").split())[:1100]
            blocks.append(f"[{index}] {paragraph.get('title') or ''}\n{text}")
        prompt = (
            "Answer the question from the records. Cite the record numbers you used.\n\n"
            + "\n\n".join(blocks)
            + f"\n\nQuestion: {question}"
        )
        cites = ", ".join(f"[{index}]" for index in sorted(support) if index < len(paragraphs))
        body = f"{answer}\n\nEvidence: {cites}" if cites else answer
        return {"text": None, "messages": _messages(prompt, body), "tools": None}
    if kind in TOOL_FORMATS:
        return convert_tool_row(item, spec)
    if kind == "trajectory":
        # A coding-agent trajectory. The trainer's chat reader keeps role and
        # content only, so a tool call has to become text here or it is lost:
        # the call goes in a fenced json block right after the assistant's own
        # words. The real schema still goes in the ``tools`` column, ready for
        # the day the chat template can render one (plan 13.10).
        raw = item.get(spec.get("messages_key") or "messages") or item.get("trajectory")
        messages = _as_list(raw)
        if len(messages) < 3:
            return None
        out: list[dict[str, str]] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or "user")
            content = str(message.get("content") or "")
            for call in _as_list(message.get("tool_calls")):
                function = (call or {}).get("function") or call
                if isinstance(function, dict) and function.get("name"):
                    content += (
                        "\n```json\n"
                        + json.dumps(
                            {
                                "name": function.get("name"),
                                "arguments": function.get("arguments"),
                            }
                        )
                        + "\n```"
                    )
            out.append({"role": role, "content": content})
        if not any(message["role"] == "assistant" for message in out):
            return None
        tools = _as_list(item.get("tools"))
        normalised = []
        for tool in tools:
            if isinstance(tool, str):
                try:
                    tool = json.loads(tool)
                except json.JSONDecodeError:
                    continue
            if isinstance(tool, dict):
                normalised.append(
                    tool if "function" in tool else {"type": "function", "function": tool}
                )
        return {
            "text": None,
            "messages": json.dumps(out),
            "tools": json.dumps(normalised) if normalised else None,
        }
    if kind in {"replay", "sharegpt"}:
        messages = item.get("messages")
        if kind == "sharegpt":
            turns = _as_list(item.get("conversations") or item.get("conversation"))
            messages = [
                {
                    "role": {"human": "user", "gpt": "assistant"}.get(
                        str(turn.get("from") or "user"), str(turn.get("from") or "user")
                    ),
                    "content": str(turn.get("value") or ""),
                }
                for turn in turns
                if isinstance(turn, dict)
            ]
        if messages:
            if not isinstance(messages, str):
                messages = json.dumps(messages)
            return {
                "text": None,
                "messages": messages,
                "tools": item.get("tools"),
            }
        if item.get("text"):
            return {"text": item["text"], "messages": None, "tools": None}
        return None
    if kind == "cft":
        # A critique fine-tuning row: a question, a wrong solution, and a
        # critique that names the error.
        question = str(item.get("instruction") or "").strip()
        given = str(item.get("input") or "").strip()
        critique = str(item.get("output") or "").strip()
        if not question or not critique:
            return None
        prompt = f"{question}\n\nHere is a proposed solution:\n{given}\n\nCheck it step by step."
        return {"text": None, "messages": _messages(prompt, critique), "tools": None}
    if kind == "pair":
        first, second = spec.get("pair") or ()
        prompt, answer = item.get(first), item.get(second)
        if not prompt or not answer:
            return None
        return {"text": None, "messages": _messages(str(prompt), str(answer)), "tools": None}
    if kind == "list_pair":
        first, second = spec.get("pair") or ()
        prompt = item.get(first)
        answers = _as_list(item.get(second))
        if not prompt or not answers or not isinstance(answers[0], str):
            return None
        return {"text": None, "messages": _messages(str(prompt), answers[0]), "tools": None}
    if kind == "taco":
        # TACO's tests are stdin/stdout pairs, so they cannot sit in the prompt
        # as asserts. Keep the row only when it has a test at all.
        if not _as_list(item.get("input_output")):
            return None
        solutions = _as_list(item.get("solutions"))
        question = item.get("question")
        if not question or not solutions:
            return None
        prompt = f"{str(question).strip()}\n\nRead the input from stdin and write the answer to stdout."
        return {"text": None, "messages": _messages(prompt, str(solutions[0])), "tools": None}
    if kind == "text":
        value = item.get(spec.get("field") or "text")
        if not isinstance(value, str) or not value.strip():
            return None
        return {"text": value, "messages": None, "tools": None}
    raise ValueError(f"unknown format {kind!r}")


def _search_first(item: dict[str, Any]) -> bool:
    """True when the agent looks before it edits: the step-0 agentic miss."""

    messages = _as_list(item.get("messages")) or _as_list(item.get("trajectory"))
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        text = str(message.get("content") or "").lower()
        for call in _as_list(message.get("tool_calls")):
            function = (call or {}).get("function") or call
            if isinstance(function, dict):
                text += " " + str(function.get("name") or "").lower()
                text += " " + str(function.get("arguments") or "").lower()
        return any(
            hint in text
            for hint in ("search", "grep", "glob", "find", "list_dir", "ls ", "rg ")
        )
    return False


def keeps(item: dict[str, Any], name: str | None) -> bool:
    if name in (None, "", "non_empty"):
        return True
    if name == "tests_pass_and_judged":
        return float(item.get("average_test_score") or 0) >= 1.0 and _json_score(
            item.get("llm_judgement")
        ) >= 4.5
    if name == "has_tools":
        return bool(item.get("tools"))
    if name == "has_tests":
        return bool(_as_list(item.get("input_output")) or item.get("unit_tests"))
    if name in {"resolved", "resolved_search_first"}:
        status = item.get("resolved")
        if status is None:
            status = item.get("verified")
        if str(status).lower() not in {"1", "true"}:
            return False
        if name == "resolved":
            return True
        return _search_first(item)
    if name == "correct_true":
        return str(item.get("correct")).lower() in {"1", "true"}
    if name == "not_orca_math":
        # NuminaMath carries 153,334 orca_math rows; keeping them would count
        # the same questions twice once Orca-Math is added.
        return str(item.get("source") or "") != "orca_math"
    raise ValueError(f"unknown filter {name!r}")


def _local(path_glob: str) -> Iterator[dict[str, Any]]:
    files = sorted(glob.glob(path_glob))
    if not files:
        raise FileNotFoundError(f"no file matches {path_glob}")
    for path in files:
        if path.endswith(".parquet"):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
                yield from batch.to_pylist()
        else:
            text = Path(path).read_text(encoding="utf-8", errors="ignore")
            if path.endswith(".json"):
                payload = json.loads(text)
                if isinstance(payload, list):
                    yield from (item for item in payload if isinstance(item, dict))
                    continue
                if isinstance(payload, dict):
                    yield payload
                    continue
            for line in text.splitlines():
                if line.strip():
                    yield json.loads(line)


def _remote(spec: dict[str, Any]) -> Iterator[dict[str, Any]]:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": spec.get("split") or "train", "streaming": True}
    if spec.get("subset"):
        stream = load_dataset(spec["repo"], spec["subset"], **kwargs)
    else:
        stream = load_dataset(spec["repo"], **kwargs)
    for item in stream:
        yield dict(item)


def source_path(spec: dict[str, Any]) -> tuple[str, str]:
    """The glob to read, and where it came from. Local paths read paths.json."""

    if spec.get("local"):
        root = site_paths.resolve("datasets_root")
        return str(Path(root) / str(spec["local"])), "local"
    return "", "network"


def segment_row(
    row: dict[str, Any],
    encode: Any,
    budget: int = 1800,
    head: int | None = None,
    floor: int = 300,
) -> list[dict[str, Any]]:
    """Cut one long trajectory into rows the trainer can actually use.

    The trainer keeps the head of a chat row (``ids[:seq_len + 1]``) and cuts the
    tail, so a 15,000-token trajectory trains only its first 2,048 tokens. Each
    segment repeats the system and task turns, then as many later turns as fit
    under ``budget``, and is kept only when it holds an assistant turn. A tool
    result whose call sits in an earlier segment is dropped: it is meaningless
    on its own.
    """

    messages = _as_list(row.get("messages"))
    if head is None:
        head = 2 if messages and messages[0].get("role") == "system" else 1
    head = max(1, min(head, len(messages)))
    if len(messages) <= head:
        return [row]
    prefix = messages[:head]
    prefix_tokens = len(encode({"text": None, "messages": json.dumps(prefix), "tools": row.get("tools")}))
    pieces: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    size = 0
    for message in messages[head:]:
        cost = len(
            encode({"text": None, "messages": json.dumps([message]), "tools": row.get("tools")})
        )
        if current and prefix_tokens + size + cost > budget:
            if any(item.get("role") == "assistant" for item in current):
                pieces.append(current)
            current, size = [], 0
        current.append(message)
        size += cost
    if current and any(item.get("role") == "assistant" for item in current):
        pieces.append(current)

    rows: list[dict[str, Any]] = []
    for piece in pieces:
        while piece and piece[0].get("role") == "tool":
            piece = piece[1:]  # its call is not in this row
        if not piece:
            continue
        segment = prefix + piece
        messages_json = json.dumps(segment)
        if len(encode({"text": None, "messages": messages_json, "tools": row.get("tools")})) < floor:
            continue
        rows.append({"text": None, "messages": messages_json, "tools": row.get("tools")})
    return rows


def segment_tool_row(
    row: dict[str, Any], encode: Any, budget: int = 1800, floor: int = 120
) -> list[dict[str, Any]]:
    """Cut a tool conversation at a turn where nothing is left dangling.

    A tool call and its results must stay in one row: a result without its call
    teaches the model that a tool answer falls out of the sky. So a cut goes
    after an assistant turn that is not followed by a tool result, which keeps
    every call next to its answer, and the next row starts at the next turn.
    """

    messages = _as_list(row.get("messages"))
    head = 2 if messages and messages[0].get("role") == "system" else 1
    head = max(1, min(head, len(messages)))
    if len(messages) <= head:
        return [row]
    prefix = messages[:head]
    tools = row.get("tools")
    prefix_tokens = len(encode({"text": None, "messages": json.dumps(prefix), "tools": tools}))
    rest = messages[head:]
    # A group is one turn that must not be split: a call with its results, or a
    # single message. Cutting between groups keeps every call beside its answer.
    groups: list[list[dict[str, Any]]] = []
    for message in rest:
        if (
            groups
            and message.get("role") == "tool"
            and groups[-1][-1].get("role") == "assistant"
            and groups[-1][-1].get("tool_calls")
        ):
            groups[-1].append(message)
        else:
            groups.append([message])
    # The schema is counted once, in the prefix. Counting it again for every
    # group would cut rows at a third of the budget they really have.
    costs = [
        len(encode({"text": None, "messages": json.dumps(group), "tools": None}))
        for group in groups
    ]
    rows: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    size = prefix_tokens
    global OVERSIZE_DROPPED
    for group, cost in zip(groups, costs, strict=True):
        if cost > budget - prefix_tokens:
            # One tool result fills the whole row. Cutting it would ship broken
            # JSON, so the group goes, and the caller reports the loss.
            OVERSIZE_DROPPED += 1
            continue
        if current and size + cost > budget:
            segment = prefix + current
            if any(message.get("role") == "assistant" for message in current):
                rows.append(segment)
            current, size = [], prefix_tokens
        current.extend(group)
        size += cost
    if current and any(message.get("role") == "assistant" for message in current):
        rows.append(prefix + current)

    # An answer that could not fit keeps its call: a bare answer with no turn
    # before it is a row with nothing to learn from.
    merged: list[list[dict[str, Any]]] = []
    for segment in rows:
        body = segment[head:]
        if (
            merged
            and len(body) == 1
            and body[0].get("role") == "assistant"
            and not body[0].get("tool_calls")
        ):
            candidate = merged[-1] + body
            if len(encode({"text": None, "messages": json.dumps(candidate), "tools": tools})) <= budget + 200:
                merged[-1] = candidate
            # Either way the bare answer is not a row of its own.
            continue
        merged.append(segment)

    out: list[dict[str, Any]] = []
    for segment in merged:
        messages_json = json.dumps(segment)
        length = len(encode({"text": None, "messages": messages_json, "tools": tools}))
        if length < floor or length > budget + 250:
            continue
        out.append({"text": None, "messages": messages_json, "tools": tools})
    # No fallback to the whole row: an oversize row would train on its head only.
    return out


def read_slice(
    spec: dict[str, Any], rows: int, budget: int, encode: Any
) -> tuple[list[dict[str, Any]], int, str, int]:
    """Keep rows until the row limit or the token budget; return them and counts."""

    glob_path, origin = source_path(spec)
    source = _local(glob_path) if glob_path else _remote(spec)
    kept: list[dict[str, Any]] = []
    seen = 0
    converted = 0
    skip = int(spec.get("skip_rows") or 0)
    tokens = 0
    started = time.time()
    for item in source:
        seen += 1
        if not keeps(item, spec.get("filter")):
            continue
        row = convert(item, spec)
        if row is None:
            continue
        converted += 1
        if converted <= skip:
            # The first N rows are already in the mix; this run adds the rest.
            continue
        pieces = [row]
        if spec.get("format") in TOOL_FORMATS and spec.get("segment", True):
            pieces = segment_tool_row(row, encode)
        elif spec.get("format") in SEGMENT_FORMATS and spec.get("segment", True):
            pieces = segment_row(row, encode)
        origin_name = str(spec.get("repo") or spec.get("local") or "unknown")
        for piece in pieces:
            piece["area"] = str(spec.get("area") or "unknown")
            piece["source"] = origin_name
            kept.append(piece)
            tokens += len(encode(piece))
        if rows and len(kept) >= rows:
            break
        if budget and tokens >= budget:
            break
        if len(kept) % PROGRESS_ROWS == 0 and kept:
            print(
                f"  {spec.get('id')}: {len(kept):,} rows, {tokens:,} tokens, "
                f"{time.time() - started:.0f}s",
                flush=True,
            )
    return kept, seen, origin, tokens


def pop_oversize_dropped() -> int:
    """How many oversize tool groups the last slice dropped, and reset it."""

    global OVERSIZE_DROPPED
    value = OVERSIZE_DROPPED
    OVERSIZE_DROPPED = 0
    return value


def default_export(name: str) -> Path:
    """The first folder that really holds the export, from paths.json.

    ``model_roots`` is a list and its first entry is where a *new* model goes,
    so it may not hold an older export. A folder that is not there is a name,
    not a path, and transformers then reads it as a repo id.
    """

    payload = site_paths.read()
    roots = payload.get("model_roots") or []
    candidates = [Path(str(root)) / name for root in roots]
    candidates.append(ROOT / "exports" / name)
    for candidate in candidates:
        if (candidate / "config.json").is_file():
            return candidate
    return candidates[0]


def free_gb(path: Path) -> float:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return round(shutil.disk_usage(str(probe)).free / 1e9, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "mix-v2.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=0, help="kept rows per slice")
    parser.add_argument(
        "--budget", action="store_true", help="run each slice to its planned token count"
    )
    parser.add_argument("--slices", default=None, help="comma-separated slice ids")
    parser.add_argument("--shard-rows", type=int, default=SHARD_ROWS)
    parser.add_argument("--shard-offset", type=int, default=0)
    parser.add_argument(
        "--tokenizer", type=Path, default=None, help="default: the model root's newest export"
    )
    parser.add_argument("--min-free-gb", type=float, default=FREE_GB)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    from data import encode_row

    config = json.loads(args.config.read_text(encoding="utf-8"))
    wanted = {item.strip() for item in str(args.slices or "").split(",") if item.strip()}
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    available = free_gb(out)
    print(f"free on the output drive: {available} GB", flush=True)
    if available < args.min_free_gb:
        print(
            f"stop: {available} GB free is under the {args.min_free_gb} GB this build needs",
            file=sys.stderr,
        )
        return 1

    tokenizer_path = args.tokenizer or default_export("bubba-7b-a1b-0125")
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=True)

    def encode(row: dict[str, Any]) -> list[int]:
        return encode_row(row, tokenizer, "auto")[0]

    started = time.time()
    shard_numbers: dict[str, int] = {}
    scan = sorted((out / "shards").glob("area-*.parquet")) if (out / "shards").is_dir() else []
    for path in scan:
        parts = path.stem.split("-")
        if len(parts) > 2 and parts[2].isdigit():
            shard_numbers[parts[1]] = max(shard_numbers.get(parts[1], 0), int(parts[2]) + 1)

    report: dict[str, Any] = {
        "mix": config.get("name"),
        "config": str(args.config),
        "out": str(out),
        "tokenizer": str(tokenizer_path),
        "rows_per_slice": args.rows,
        "budget_mode": bool(args.budget),
        "slices": [],
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    for spec in config.get("slices", []):
        name = str(spec.get("id"))
        if wanted and name not in wanted:
            continue
        entry: dict[str, Any] = {
            "id": name,
            "area": spec.get("area"),
            "planned_tokens": spec.get("planned_tokens"),
        }
        if spec.get("source") == "self":
            # A self-built slice comes from its own generator, not from one
            # source, so this tool has nothing to read. Say so, and move on.
            entry["status"] = "self-built: not produced by this script"
            report["slices"].append(entry)
            print(f"{name}: skipped, it is self-built", flush=True)
            continue
        try:
            kept, seen, origin, tokens = read_slice(
                spec, args.rows, int(spec.get("planned_tokens") or 0), encode
            )
        except Exception as exc:  # noqa: BLE001 - a missing source is data, not a crash
            entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
            report["slices"].append(entry)
            print(f"{name}: FAILED {entry['error']}", flush=True)
            continue
        entry.update(
            {"origin": origin, "seen": seen, "rows": len(kept), "tokens": tokens}
        )
        entry["tokens_per_row"] = round(tokens / len(kept), 1) if kept else 0.0
        entry["dropped_oversize_tool_results"] = pop_oversize_dropped()
        entry["kept_share"] = round(len(kept) / seen, 4) if seen else 0.0
        if kept:
            area = str(spec.get("area") or "unknown")
            folder = out / "shards"
            folder.mkdir(parents=True, exist_ok=True)
            for start in range(0, len(kept), args.shard_rows):
                number = shard_numbers.get(area, 0) + args.shard_offset
                shard_numbers[area] = shard_numbers.get(area, 0) + 1
                path = folder / f"area-{area}-{number:05d}.parquet"
                pq.write_table(
                    pa.Table.from_pylist(kept[start : start + args.shard_rows], schema=SCHEMA),
                    path,
                )
            entry["sample"] = kept[0]
        report["slices"].append(entry)
        print(
            f"{name}: kept {entry['rows']:,}/{seen:,} ({entry['kept_share']:.1%}) "
            f"{entry['tokens']:,} tokens, {entry['tokens_per_row']} tok/row from {origin}",
            flush=True,
        )

    report["totals"] = {
        "rows": sum(item.get("rows") or 0 for item in report["slices"]),
        "tokens": sum(item.get("tokens") or 0 for item in report["slices"]),
        "seconds": round(time.time() - started, 1),
    }
    by_area: dict[str, dict[str, int]] = {}
    for item in report["slices"]:
        bucket = by_area.setdefault(str(item.get("area")), {"rows": 0, "tokens": 0})
        bucket["rows"] += int(item.get("rows") or 0)
        bucket["tokens"] += int(item.get("tokens") or 0)
    report["by_area"] = by_area
    stem = str(args.slices or "all").replace(",", "-")
    (out / f"build_report_{stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"totals": report["totals"], "by_area": by_area}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
