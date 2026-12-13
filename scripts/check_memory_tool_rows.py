#!/usr/bin/env python3
"""Read the built memory-tool rows back and fail on every known defect.

    python scripts/check_memory_tool_rows.py
    python scripts/check_memory_tool_rows.py --selftest

The checks are the contract from the plan: every row has an answer, the text is
the template's own render, the tokens round-trip, every call parses and matches
its schema, every cited id was returned by a tool, every citation is supported
by the source it names, the family rules hold, the counts match, and no private
data appears. ``--selftest`` plants each defect in a copy and proves the check
catches it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _bootstrap  # noqa: E402

ROOT = _bootstrap.ROOT
if str(ROOT / "tests") not in sys.path:
    sys.path.append(str(ROOT / "tests"))

import test_public_tree as tree_guard  # noqa: E402

from bubba.serving.memory import answer_is_refusal  # noqa: E402
from bubba.serving.tool_loop import (  # noqa: E402
    READ_SPEC,
    SEARCH_MEMORY_SPEC,
    validate_arguments,
)
from scripts.measure_reasoning_memory import READ_RECORD_SPEC  # noqa: E402

PLAN_COUNTS = {
    "single_search": 7200,
    "second_search": 2880,
    "two_records": 2880,
    "honest_refusal": 2400,
    "record_conflict": 2400,
    "no_memory": 3840,
    "multi_turn": 2400,
}
TOTAL_MIN = 20000
TOTAL_MAX = 30000
MAX_ROUNDS = 4
SPECS = {
    "search_memory": SEARCH_MEMORY_SPEC,
    "read_record": READ_RECORD_SPEC,
    "read_file": READ_SPEC,
}
ALLOWED_TOOL_SETS = (
    ["search_memory", "read_record"],
    ["search_memory", "read_record", "read_file"],
)
RECORD_ID = re.compile(r"rec_syn_[0-9a-f]{12}")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
CALL_BLOCK = re.compile(
    r"<tool_call>\n<function=([^>\n]+)>\n(.*?)</function>\n</tool_call>", re.DOTALL
)
PARAM = re.compile(r"<parameter=([^>\n]+)>\n(.*?)\n</parameter>", re.DOTALL)
EVIDENCE = re.compile(
    r"\[(rec_syn_[0-9a-f]{12})\] source=(.+?) kind=([^ ]+) score=([0-9.]+)\n"
    r"(.*?)(?=\n\[rec_syn_|\n</evidence>|\Z)",
    re.DOTALL,
)
RECORD_BLOCK = re.compile(
    r"<record id=(rec_syn_[0-9a-f]{12}) source=(.+?) kind=(.+?)>\n(.*?)\n</record>",
    re.DOTALL,
)
STOP = frozenset(
    """
    a an and are as at be by can do does for from has have in is it its of on or
    the that this to was were what which with you your record records memory
    """.split()
)
PRIVATE_BYTES = tree_guard.PRIVATE_BYTES
HOME = tree_guard.HOME


def terms(text: str) -> set[str]:
    found = {token.strip(".,;:()[]/-") for token in str(text).lower().split()}
    return {
        token
        for token in found
        if token and token not in STOP and (len(token) >= 3 or any(c.isdigit() for c in token))
    }


def claim_numbers(text: str) -> set[str]:
    """Numbers a sentence claims, without its citation or a record id."""

    cleaned = re.sub(r"\[[^\]]+\]", " ", str(text))
    cleaned = RECORD_ID.sub(" ", cleaned)
    return set(NUMBER.findall(cleaned))


def sentences(text: str) -> list[str]:
    return [part for part in re.split(r"(?<=\.)\s+", str(text).strip()) if part]


def decode_sources(messages: list[dict[str, Any]]) -> dict[str, str]:
    """Every source the tools returned: record id or file path -> its text."""

    found: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "tool":
            continue
        name = str(message.get("name") or "")
        content = str(message.get("content") or "")
        if name == "search_memory":
            for match in EVIDENCE.finditer(content):
                found[match.group(1)] = match.group(5)
        elif name == "read_record":
            for match in RECORD_BLOCK.finditer(content):
                found[match.group(1)] = match.group(4)
        elif name == "read_file":
            path, _, body = content.partition(":\n")
            found[path] = body
    return found


def check_calls(row_id: str, messages: list[dict[str, Any]], text: str) -> list[str]:
    errors: list[str] = []
    calls = [
        message["tool_calls"][0]
        for message in messages
        if message.get("role") == "assistant" and message.get("tool_calls")
    ]
    if len(calls) > MAX_ROUNDS:
        errors.append(f"{row_id}: {len(calls)} calls is more than the loop's {MAX_ROUNDS} rounds")
    parsed = [(match.group(1), match.group(2)) for match in CALL_BLOCK.finditer(text)]
    if len(parsed) != len(calls):
        errors.append(
            f"{row_id}: the text has {len(parsed)} tool calls, the messages have {len(calls)}"
        )
        return errors
    for index, (message, (name, body)) in enumerate(zip(calls, parsed)):
        function = message.get("function") or {}
        if str(function.get("name")) != name:
            errors.append(f"{row_id}: call {index} names {function.get('name')!r}, text has {name!r}")
            continue
        arguments = function.get("arguments")
        if not isinstance(arguments, dict):
            errors.append(f"{row_id}: call {index} arguments are not an object")
            continue
        raw = dict(PARAM.findall(body))
        if set(raw) != set(arguments):
            errors.append(f"{row_id}: call {index} parameter names do not match the arguments")
            continue
        spec = SPECS.get(name)
        if spec is None:
            errors.append(f"{row_id}: call {index} names an unknown tool {name!r}")
            continue
        for key, value in arguments.items():
            kind = (spec["function"]["parameters"]["properties"].get(key) or {}).get("type")
            if kind == "integer":
                try:
                    if int(raw[key]) != int(value):
                        errors.append(f"{row_id}: call {index} argument {key} differs in the text")
                except ValueError:
                    errors.append(f"{row_id}: call {index} argument {key} is not an integer in the text")
            elif str(raw[key]) != str(value):
                errors.append(f"{row_id}: call {index} argument {key} differs in the text")
        problem = validate_arguments(arguments, spec["function"]["parameters"])
        if problem:
            errors.append(f"{row_id}: call {index} does not match the schema: {problem}")
    results = [m for m in messages if m.get("role") == "tool"]
    if len(results) < len(calls):
        errors.append(f"{row_id}: a tool call has no result")
    return errors


def check_citations(row_id: str, message: dict[str, Any], sources: dict[str, str]) -> list[str]:
    errors: list[str] = []
    content = str(message.get("content") or "")
    parts = sentences(content)
    for citation in message["_citations"]:
        sentence = int(citation["sentence"])
        source = str(citation["source"])
        if sentence >= len(parts):
            errors.append(f"{row_id}: a citation points at a sentence that is not there")
            continue
        text = parts[sentence]
        if f"[{source}]" not in text:
            errors.append(f"{row_id}: sentence {sentence} does not name its source {source}")
            continue
        if source not in sources:
            errors.append(f"{row_id}: {source} was not returned by a tool")
            continue
        source_text = sources[source]
        shared = terms(text) & terms(source_text)
        if len(shared) < 2:
            errors.append(f"{row_id}: sentence {sentence} is not supported by {source}")
            continue
        missing = claim_numbers(text) - claim_numbers(source_text)
        if missing:
            errors.append(
                f"{row_id}: sentence {sentence} is not supported: "
                f"{sorted(missing)} is not in {source}"
            )
    return errors


def check_row(row: dict[str, Any], tokenizer: Any) -> list[str]:
    row_id = str(row.get("id") or "?")
    errors: list[str] = []
    for key in ("id", "family", "messages", "tools", "text", "citations", "tokens", "meta"):
        if key not in row:
            errors.append(f"{row_id}: the row has no {key}")
    if errors:
        return errors
    family = row["family"]
    if family not in PLAN_COUNTS:
        errors.append(f"{row_id}: unknown family {family!r}")
    messages = row["messages"]
    tools = row["tools"]
    names = [str((tool.get("function") or {}).get("name")) for tool in tools]
    if names not in ALLOWED_TOOL_SETS:
        errors.append(f"{row_id}: the tool set {names} is not one of the shipped sets")
    for tool in tools:
        name = str((tool.get("function") or {}).get("name"))
        if name in SPECS and json.dumps(tool, sort_keys=True) != json.dumps(SPECS[name], sort_keys=True):
            errors.append(f"{row_id}: the {name} schema is not the shipped one")

    text = str(row["text"])
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tools,
            enable_thinking=False,
        )
    except Exception as exc:  # noqa: BLE001 - a row the template refuses is a defect
        errors.append(f"{row_id}: the template refused the row: {type(exc).__name__}")
        return errors
    if str(rendered) != text:
        errors.append(f"{row_id}: the text is not the template's render")
        return errors

    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) != int(row["tokens"]):
        errors.append(f"{row_id}: tokens says {row['tokens']}, the tokenizer counts {len(ids)}")
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    if decoded != text:
        errors.append(f"{row_id}: the tokens do not decode back to the text")
    elif tokenizer(decoded, add_special_tokens=False)["input_ids"] != ids:
        errors.append(f"{row_id}: the tokens are not stable when re-encoded")

    errors.extend(check_calls(row_id, messages, text))

    answers = [
        (index, message)
        for index, message in enumerate(messages)
        if message.get("role") == "assistant" and str(message.get("content") or "").strip()
    ]
    if not answers:
        errors.append(f"{row_id}: no answer")
        return errors
    if messages[-1].get("role") != "assistant" or not str(messages[-1].get("content") or "").strip():
        errors.append(f"{row_id}: the row does not end with an answer")

    sources = decode_sources(messages)
    citations = list(row["citations"])
    for citation in citations:
        target = int(citation["message"])
        if target >= len(messages) or messages[target].get("role") != "assistant":
            errors.append(f"{row_id}: a citation points at a message that is not an answer")
            continue
        message = messages[target]
        message["_citations"] = [
            item for item in citations if int(item["message"]) == target
        ]
        errors.extend(check_citations(row_id, message, sources))
        message.pop("_citations", None)

    last_user = max(
        (index for index, message in enumerate(messages) if message.get("role") == "user"),
        default=-1,
    )
    cited = {str(item["source"]) for item in citations}
    if family == "single_search":
        if not cited:
            errors.append(f"{row_id}: the answer names no source")
    elif family == "second_search":
        if not any(source in sources for source in cited):
            errors.append(f"{row_id}: the answer names no returned record")
        if not any(
            m.get("name") == "search_memory" and "no memory records found" in str(m.get("content"))
            for m in messages
            if m.get("role") == "tool"
        ):
            errors.append(f"{row_id}: the first search is not a miss")
    elif family == "two_records":
        ids_cited = {source for source in cited if source.startswith("rec_syn_")}
        if len(ids_cited) < 2:
            errors.append(f"{row_id}: the answer uses fewer than two records")
    elif family == "honest_refusal":
        answer = str(messages[-1].get("content") or "")
        if cited:
            errors.append(f"{row_id}: a refusal must not cite a source")
        if not answer_is_refusal(answer) or RECORD_ID.search(answer):
            errors.append(f"{row_id}: the refusal does not use the shipped refusal phrase")
    elif family == "record_conflict":
        file_path = str((row.get("meta") or {}).get("file") or "")
        if file_path not in cited:
            errors.append(f"{row_id}: the conflict answer does not cite the current file")
        if not any(source.startswith("rec_syn_") for source in cited):
            errors.append(f"{row_id}: the conflict answer does not name the old record")
    elif family == "no_memory":
        if any(message.get("tool_calls") for message in messages):
            errors.append(f"{row_id}: a no-memory row calls a tool")
        if cited:
            errors.append(f"{row_id}: a no-memory row cites a source")
    elif family == "multi_turn":
        if sum(1 for m in messages if m.get("role") == "user") < 2:
            errors.append(f"{row_id}: a multi-turn row has one user turn")
        if any(m.get("tool_calls") for m in messages[last_user + 1 :]):
            errors.append(f"{row_id}: the later turn calls a tool instead of using the earlier record")
        later = {str(item["source"]) for item in citations if int(item["message"]) > last_user}
        earlier = {str(item["source"]) for item in citations if int(item["message"]) < last_user}
        if not later & earlier:
            errors.append(f"{row_id}: the later turn does not use the earlier record")
    return errors


def check_global(rows: list[dict[str, Any]], manifest: dict[str, Any], raw: bytes, facts: bytes) -> list[str]:
    errors: list[str] = []
    if not TOTAL_MIN <= len(rows) <= TOTAL_MAX:
        errors.append(f"total rows {len(rows)} is outside {TOTAL_MIN} to {TOTAL_MAX}")
    totals: dict[str, int] = {}
    for row in rows:
        totals[str(row["family"])] = totals.get(str(row["family"]), 0) + 1
    for family, count in PLAN_COUNTS.items():
        if totals.get(family) != count:
            errors.append(f"family {family} has {totals.get(family)} rows, the plan says {count}")
    if len({row["id"] for row in rows}) != len(rows):
        errors.append("row ids are not unique")
    if len({row["text"] for row in rows}) != len(rows):
        errors.append("two rows render to the same text")
    if int(manifest.get("rows", -1)) != len(rows):
        errors.append("the manifest row count does not match the file")
    tokens = sum(int(row["tokens"]) for row in rows)
    if int(manifest.get("tokens", -1)) != tokens:
        errors.append("the manifest token total does not match the file")
    for family, count in PLAN_COUNTS.items():
        stated = ((manifest.get("families") or {}).get(family) or {}).get("rows")
        if stated != count:
            errors.append(f"the manifest says {stated} rows for {family}")
    if hashlib.sha256(raw).hexdigest() != (manifest.get("files") or {}).get("rows.jsonl", {}).get("sha256"):
        errors.append("the manifest rows hash does not match the file")
    if hashlib.sha256(facts).hexdigest() != (manifest.get("files") or {}).get("facts.jsonl", {}).get("sha256"):
        errors.append("the manifest facts hash does not match the file")
    for blob in (raw, facts):
        if PRIVATE_BYTES.search(blob):
            errors.append("a private name appears in the data")
        home = HOME.search(blob.decode("utf-8", errors="ignore"))
        if home:
            errors.append(f"a home path appears in the data: {home.group(0)}")
    # The shipped read_record description carries the literal "rec_real_..."
    # as an example, so match a real-looking id, not the prefix.
    if re.search(rb"rec_real_[0-9a-f]{8,}", raw):
        errors.append("a real store id appears in the data")
    if b"real-store" in raw:
        errors.append("a real store path appears in the data")
    return errors


def load(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_tokenizer() -> Any:
    from transformers import AutoTokenizer

    paths = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(
        paths["base_model"], trust_remote_code=True, local_files_only=True
    )
    if not getattr(tokenizer, "chat_template", None):
        raise SystemExit("the tokenizer has no chat template")
    return tokenizer


def selftest(rows: list[dict[str, Any]], tokenizer: Any) -> int:
    """Plant one defect at a time and prove the check names it."""

    by_family = {}
    for row in rows:
        by_family.setdefault(row["family"], row)
    cases: list[tuple[str, dict[str, Any], str]] = []

    def call_at(row: dict[str, Any]) -> int:
        for index, message in enumerate(row["messages"]):
            if message.get("role") == "assistant" and message.get("tool_calls"):
                return index
        raise SystemExit("selftest: no call to break")

    def refresh(row: dict[str, Any]) -> dict[str, Any]:
        """Re-render after a mutation, so only the planted defect remains."""

        row["text"] = str(
            tokenizer.apply_chat_template(
                row["messages"],
                tokenize=False,
                add_generation_prompt=False,
                tools=row["tools"],
                enable_thinking=False,
            )
        )
        row["tokens"] = len(tokenizer(row["text"], add_special_tokens=False)["input_ids"])
        return row

    single = json.loads(json.dumps(by_family["single_search"]))
    single["messages"][call_at(single)]["tool_calls"][0]["function"]["arguments"] = {}
    cases.append(("bad call", refresh(single), "does not match the schema"))

    invented = json.loads(json.dumps(by_family["single_search"]))
    fake = "rec_syn_000000000000"
    old = invented["citations"][0]["source"]
    invented["citations"][0]["source"] = fake
    invented["messages"][-1]["content"] = invented["messages"][-1]["content"].replace(old, fake)
    cases.append(("made-up id", refresh(invented), "was not returned by a tool"))

    unsupported = json.loads(json.dumps(by_family["single_search"]))
    returned = list(decode_sources(unsupported["messages"]))
    other = next(item for item in returned if item != unsupported["citations"][0]["source"])
    old = unsupported["citations"][0]["source"]
    unsupported["citations"][0]["source"] = other
    unsupported["messages"][-1]["content"] = unsupported["messages"][-1]["content"].replace(old, other)
    cases.append(("unsupported citation", refresh(unsupported), "not supported"))

    missing = json.loads(json.dumps(by_family["single_search"]))
    missing["messages"] = missing["messages"][:-1]
    missing["citations"] = []
    cases.append(("missing answer", refresh(missing), "no answer"))

    broken = json.loads(json.dumps(by_family["single_search"]))
    broken["tokens"] = int(broken["tokens"]) + 1
    cases.append(("broken token count", broken, "the tokenizer counts"))

    dropped = json.loads(json.dumps(by_family["single_search"]))
    tool_at = next(
        index for index, message in enumerate(dropped["messages"])
        if message.get("role") == "tool"
    )
    dropped["messages"] = [
        message for index, message in enumerate(dropped["messages"])
        if index != tool_at
    ]
    dropped["citations"] = []
    cases.append(("dropped tool result", refresh(dropped), "no result"))

    failures = 0
    for label, row, needle in cases:
        errors = check_row(row, tokenizer)
        if not any(needle in error for error in errors):
            print(f"SELFTEST FAIL: {label} was not caught (errors: {errors[:3]})")
            failures += 1
        else:
            print(f"selftest ok: {label} is caught")
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=None)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)

    paths = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
    folder = Path(paths["datasets_root"]) / "bubba-memory-tool" / "v1"
    rows_path = args.rows or (folder / "rows.jsonl")
    manifest_path = rows_path.with_name("manifest.json")
    facts_path = rows_path.with_name("facts.jsonl")
    for path in (rows_path, manifest_path, facts_path):
        if not path.is_file():
            raise SystemExit(f"missing {path}")

    rows = load(rows_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw = rows_path.read_bytes()
    facts = facts_path.read_bytes()
    tokenizer = build_tokenizer()

    if args.selftest:
        return selftest(rows, tokenizer)

    errors: list[str] = []
    for row in rows:
        errors.extend(check_row(row, tokenizer))
    errors.extend(check_global(rows, manifest, raw, facts))
    if errors:
        for error in errors[:20]:
            print(f"FAIL: {error}")
        if len(errors) > 20:
            print(f"... and {len(errors) - 20} more")
        print(f"{len(errors)} failures")
        return 1
    print(f"PASS: {len(rows):,} rows, {manifest['tokens']:,} tokens, all families on plan")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
