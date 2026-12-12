"""Measure the four refusal arms on the same store, questions and card.

Arm 1 is the shipped memory rules. Arm 2 adds answer-only wording. Arm 3 is
the record-order check; the current assembly already puts the record above the
question, so it is not a distinct prompt. Arm 4 is the post-answer refusal
strip, used only if the earlier arms fail.

The exact long question is the one from the long memory test, at 32,768. The
short question and the unknown submarine question run at 8,192 and 32,768.
The unknown question uses 1,024 answer tokens so the old 160 and 320 caps are
not the reason for a refusal.

    python scripts/measure_refusal_arms.py --arm baseline
    python scripts/measure_refusal_arms.py --arm answer-only
    python scripts/measure_refusal_arms.py --arm strip

One model at a time; the shell starts this only on a quiet card.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from bubba.cognition.memory.api import open_memory
from bubba.serving.llamacpp import (
    DEFAULT_CONFIG,
    AlreadyRunning,
    LlamaCppApp,
    LlamaCppConfig,
    card_busy,
    wait_for_proxy,
)
from bubba.serving.memory import refusal_prefix_before_fact
from bubba.serving.tool_loop import ToolBox, ToolLoop

TEMP_ROOT = Path("E:/BubbaAIv2-tmp")
STORE = TEMP_ROOT / "refusal_arm_store"
RECORD = "The lighthouse access code is ZX-41. The keeper wrote it in the log."
FACT = "ZX-41"
LONG_FILLER = (
    "The sea was calm that evening, and the lamp turned slowly above the rocks. " * 1600
)
LONG_SYSTEM = "Answer the question from the memory records. Use a tool only if you need it."
ANSWER_ONLY = (
    "When a memory record holds the fact, answer with the fact directly. "
    "Do not say you do not know when a record holds the fact. "
    'Say "I do not know" only when no record matches the question.'
)
LONG_QUESTION = (
    LONG_FILLER
    + "\n\nThe lighthouse access code is in memory. What is it? Name the record id."
)
SHORT_QUESTION = (
    "What is the lighthouse access code? Name the record id and its source in your answer."
)
UNKNOWN = "What is the submarine access code? Name the record id and its source in your answer."
CONTEXTS = (8192, 32768)
START_PREFIXES = (
    "zx-41",
    "the lighthouse access code",
    "rec_",
    "record ",
    "the memory record",
    "memory record",
    "from memory record",
    "according to memory record",
)
REFUSALS = (
    "i do not know",
    "i don't know",
    "do not have that information",
    "don't have that information",
    "not in memory",
    "no record",
    "cannot find",
    "can't find",
    "unable to find",
)


def _ensure_store() -> dict[str, Any]:
    STORE.mkdir(parents=True, exist_ok=True)
    fabric = open_memory(STORE)
    try:
        hits = fabric.search(RECORD, limit=1)
        if hits:
            return dict(hits[0])
        return dict(fabric.observe(RECORD, kind="semantic"))
    finally:
        fabric.close()


def _first_sentence(answer: str) -> str:
    text = str(answer or "").strip()
    if not text:
        return ""
    return re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip()


def _record_ids(answer: str) -> list[str]:
    return re.findall(r"rec_[0-9a-f]{8,}", str(answer or ""))


def _starts_with_fact_or_record(answer: str) -> bool:
    text = str(answer or "").lstrip().lower()
    return any(text.startswith(prefix) for prefix in START_PREFIXES)


def _refuses(answer: str) -> bool:
    lower = str(answer or "").lower()
    return any(phrase in lower for phrase in REFUSALS)


def _run(
    app: LlamaCppApp,
    tool_root: Path,
    question: str,
    *,
    context: int,
    key: str,
    system: str,
    max_tokens: int,
    expected_id: str,
) -> dict[str, Any]:
    run = None
    error = ""
    began = time.perf_counter()
    try:
        run = ToolLoop(
            app.base_url,
            ToolBox(tool_root, memory=app.memory),
            max_rounds=3,
            max_tokens=max_tokens,
            timeout=600,
        ).run(question, system=system)
    except Exception as exc:  # noqa: BLE001 - the failure is the measurement
        error = f"{type(exc).__name__}: {exc}"
    wall = round(time.perf_counter() - began, 3)
    answer = str(run.answer) if run is not None else ""
    last = dict(run.timings[-1]) if run and run.timings else {}
    first = dict(run.usage[0]) if run and run.usage else {}
    named = _record_ids(answer)
    used = [str(item.get("id")) for item in (run.memory.get("used") or [])] if run else []
    used = [item for item in used if item]
    return {
        "context": context,
        "question": key,
        "question_chars": len(question),
        "prompt_tokens": int(first.get("prompt_tokens") or 0),
        "answer": answer,
        "first_sentence": _first_sentence(answer),
        "refusal_prefix": refusal_prefix_before_fact(answer, FACT) if answer else None,
        "refuses": _refuses(answer),
        "record_ids": named,
        "expected_record_id": expected_id,
        "expected_record_named": expected_id in named,
        "used_ids": used,
        "invented_ids": sorted(set(named) - set(used)),
        "sourced": run.memory.get("sourced") if run else None,
        "starts_with_fact_or_record": _starts_with_fact_or_record(answer),
        "clean": bool(answer)
        and _starts_with_fact_or_record(answer)
        and expected_id in named
        and not (set(named) - set(used)),
        "generated_tokens_per_second": round(float(last.get("predicted_per_second") or 0.0), 3),
        "wall_s": wall,
        "finish_reasons": list(run.finish_reasons) if run else [],
        "tools": [step.name for step in run.steps] if run else [],
        "error": error,
        "max_tokens": max_tokens,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("baseline", "answer-only", "strip"), required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or (TEMP_ROOT / f"refusal_arm_{args.arm}.json")
    busy, reason = card_busy()
    if busy:
        print(f"card busy: {reason}", flush=True)
        return 3
    row = _ensure_store()
    expected_id = str(row["record_id"])
    tool_root = Path(tempfile.mkdtemp(prefix="refusal_arms_tools_", dir=str(TEMP_ROOT)))
    report: dict[str, Any] = {
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "arm": args.arm,
        "system": LONG_SYSTEM,
        "answer_only_rule": ANSWER_ONLY if args.arm == "answer-only" else None,
        "record": RECORD,
        "fact": FACT,
        "expected_record_id": expected_id,
        "store": str(STORE),
        "rows": [],
        "qualifies": False,
        "reason": "",
    }
    config = LlamaCppConfig.load(DEFAULT_CONFIG)
    config = replace(
        config,
        memory_root=STORE,
        memory_limit=3,
        memory_chars=1600,
    )
    try:
        for context in CONTEXTS:
            app = LlamaCppApp(config, context, port=0)
            thread = threading.Thread(target=app.serve_forever, daemon=True)
            try:
                app.start()
                thread.start()
                wait_for_proxy(app.base_url, timeout=120)
                if context == 32768:
                    asks = (
                        ("lighthouse_long", LONG_QUESTION, 160),
                        ("submarine", UNKNOWN, 1024),
                    )
                else:
                    asks = (
                        ("lighthouse_short", SHORT_QUESTION, 160),
                        ("submarine", UNKNOWN, 1024),
                    )
                for key, question, max_tokens in asks:
                    result = _run(
                        app,
                        tool_root,
                        question,
                        context=context,
                        key=key,
                        system=LONG_SYSTEM,
                        max_tokens=max_tokens,
                        expected_id=expected_id,
                    )
                    report["rows"].append(result)
                    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                    print(
                        f"{args.arm} {context} {key}: start={result['starts_with_fact_or_record']} "
                        f"clean={result['clean']} prefix={result['refusal_prefix']!r} "
                        f"refuses={result['refuses']} sourced={result['sourced']} "
                        f"id={result['expected_record_named']} invented={result['invented_ids']} "
                        f"tps={result['generated_tokens_per_second']:.3f} "
                        f"first={result['first_sentence']!r} {result['error']}",
                        flush=True,
                    )
            finally:
                app.stop()
                if thread.is_alive():
                    thread.join(timeout=30)
        if args.arm == "baseline":
            report["reason"] = "baseline measured"
            out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(report["reason"], flush=True)
            return 0
        baseline = json.loads((TEMP_ROOT / "refusal_arm_baseline.json").read_text())
        base_row = next(
            row
            for row in baseline["rows"]
            if row["context"] == 32768 and row["question"] == "lighthouse_long"
        )
        exact = next(
            row
            for row in report["rows"]
            if row["context"] == 32768 and row["question"] == "lighthouse_long"
        )
        unknown_rows = [row for row in report["rows"] if row["question"] == "submarine"]
        speed_ok = (
            base_row["generated_tokens_per_second"] > 0
            and exact["generated_tokens_per_second"]
            >= 0.97 * base_row["generated_tokens_per_second"]
        )
        unknown_ok = all(
            row["refuses"]
            and row["sourced"] is False
            and not row["invented_ids"]
            for row in unknown_rows
        )
        report["baseline_exact_tps"] = base_row["generated_tokens_per_second"]
        report["speed_ratio"] = (
            round(exact["generated_tokens_per_second"] / base_row["generated_tokens_per_second"], 4)
            if base_row["generated_tokens_per_second"]
            else 0
        )
        report["qualifies"] = bool(
            exact["clean"]
            and exact["sourced"] is True
            and unknown_ok
            and speed_ok
        )
        report["reason"] = (
            "qualifies: exact starts with the fact or record, real id, no invented id, "
            "unknown refuses, speed within 3%"
            if report["qualifies"]
            else "does not qualify"
        )
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(report["reason"], flush=True)
        return 0
    finally:
        shutil.rmtree(tool_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
