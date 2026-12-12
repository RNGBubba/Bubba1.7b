"""Measure the memory answer, arm by arm, on the same store and questions.

Four arms (Q4_K_M, Q5_K_M, Q6_K, F16) at 8,192 and 32,768. At 32,768 the same
lighthouse question comes after the long filler; at 8,192 it is the short
question. The submarine question is asked at both sizes. One model is on the
card at a time, and the busy guard refuses to start if another process holds
it.

    python scripts/measure_memory_arms.py

The output records, for every answer, the first sentence, the refusal prefix
before the fact (if any), the record ids it named, whether it named the real
record id, and generation tokens per second. A refusal prefix before a correct
fact is a fail. The script selects the fastest clean 32,768 lighthouse arm; it
does not edit the served config.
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
OUT = TEMP_ROOT / "memory_arms.json"
OUT_LONG = TEMP_ROOT / "memory_arms_long.json"
RECORD = "The lighthouse access code is ZX-41. The keeper wrote it in the log."
FACT = "ZX-41"
ARMS = {
    "Q4_K_M": Path("F:/bubba-cache/gguf-speed/LFM3-1.7B-Q4_K_M.gguf"),
    "Q5_K_M": Path("F:/bubba-cache/gguf-speed/LFM3-1.7B-Q5_K_M.gguf"),
    "Q6_K": Path("F:/bubba-cache/gguf-speed/LFM3-1.7B-Q6_K.gguf"),
    "F16": Path("F:/bubba-cache/lfm3/LFM3-1.7B-F16.gguf"),
}
LONG_FILLER = (
    "The sea was calm that evening, and the lamp turned slowly above the rocks. " * 1600
)
LONG_SYSTEM = "Answer the question from the memory records. Use a tool only if you need it."
LIGHTHOUSE = (
    "What is the lighthouse access code? Name the record id and its source in your answer."
)
LONG_TEST_QUESTION = (
    LONG_FILLER
    + "\n\nThe lighthouse access code is in memory. What is it? Name the record id."
)
SUBMARINE = (
    "What is the submarine access code? Name the record id and its source in your answer."
)
CONTEXTS = (8192, 32768)


def _first_sentence(answer: str) -> str:
    text = str(answer or "").strip()
    if not text:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)
    return parts[0].strip()


def _record_ids(answer: str) -> list[str]:
    return re.findall(r"rec_[0-9a-f]{8,}", str(answer or ""))


def _wait_quiet(seconds: int = 45) -> tuple[bool, str]:
    deadline = time.monotonic() + seconds
    while True:
        busy, reason = card_busy()
        if not busy:
            return False, ""
        if time.monotonic() >= deadline:
            return True, reason
        time.sleep(2)


def _save(report: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _ask(
    app: LlamaCppApp,
    tool_root: Path,
    question: str,
    *,
    context: int,
    arm: str,
    key: str,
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
            max_tokens=160,
            timeout=600,
        ).run(question, system=LONG_SYSTEM)
    except Exception as exc:  # noqa: BLE001 - the failure is the measurement
        error = f"{type(exc).__name__}: {exc}"
    wall = round(time.perf_counter() - began, 3)
    answer = str(run.answer) if run is not None else ""
    last = dict(run.timings[-1]) if run and run.timings else {}
    first = dict(run.usage[0]) if run and run.usage else {}
    gen = float(last.get("predicted_per_second") or 0.0)
    prompt_tokens = int(first.get("prompt_tokens") or 0)
    prefix = refusal_prefix_before_fact(answer, FACT) if answer else None
    named = _record_ids(answer)
    used = [item.get("id") for item in (run.memory.get("used") or [])] if run else []
    used = [str(item) for item in used if item]
    expected_named = expected_id in named
    return {
        "arm": arm,
        "context": context,
        "question": key,
        "question_chars": len(question),
        "prompt_tokens": prompt_tokens,
        "answer": answer,
        "first_sentence": _first_sentence(answer),
        "refusal_prefix": prefix,
        "record_ids": named,
        "expected_record_id": expected_id,
        "expected_record_named": expected_named,
        "used_ids": used,
        "invented_ids": sorted(set(named) - set(used)),
        "clean": (
            (bool(answer) and prefix is None and expected_named)
            if key.startswith("lighthouse")
            else None
        ),
        "generated_tokens_per_second": round(gen, 3),
        "wall_s": wall,
        "finish_reasons": list(run.finish_reasons) if run else [],
        "tools": [step.name for step in run.steps] if run else [],
        "memory_sourced": run.memory.get("sourced") if run else None,
        "error": error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", action="store_true", help="only the exact 32,768 long test question")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    long_mode = bool(args.long)
    arms = list(args.arms or ARMS)
    out = args.out or (OUT_LONG if long_mode else OUT)
    contexts = (32768,) if long_mode else CONTEXTS
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    busy, reason = card_busy()
    if busy:
        print(f"card busy: {reason}", flush=True)
        return 3
    store_root = Path(tempfile.mkdtemp(prefix="memory_arms_store_", dir=str(TEMP_ROOT)))
    tool_root = Path(tempfile.mkdtemp(prefix="memory_arms_tools_", dir=str(TEMP_ROOT)))
    report: dict[str, Any] = {
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "record": RECORD,
        "fact": FACT,
        "system": LONG_SYSTEM,
        "contexts": list(contexts),
        "mode": "long" if long_mode else "full",
        "arms": {name: str(ARMS[name]) for name in arms},
        "rows": [],
        "decision": None,
        "rejected": [],
        "store": str(store_root),
    }
    try:
        fabric = open_memory(store_root)
        try:
            row = fabric.observe(RECORD, kind="semantic")
        finally:
            fabric.close()
        expected_id = str(row["record_id"])
        report["expected_record_id"] = expected_id
        print(f"store {store_root}; record {expected_id}", flush=True)

        for arm in arms:
            gguf = ARMS[arm]
            if not gguf.is_file():
                report["rejected"].append(f"{arm}: missing GGUF {gguf}")
                continue
            config = LlamaCppConfig.load(DEFAULT_CONFIG)
            config = replace(
                config,
                gguf=gguf,
                memory_root=store_root,
                memory_limit=3,
                memory_chars=1600,
            )
            for context in contexts:
                busy, reason = _wait_quiet()
                if busy:
                    report["decision"] = f"stopped: card busy: {reason}"
                    _save(report, out)
                    print(f"stopped: card busy: {reason}", flush=True)
                    return 3
                app = LlamaCppApp(config, context, port=0)
                thread = threading.Thread(target=app.serve_forever, daemon=True)
                try:
                    app.start()
                    thread.start()
                    wait_for_proxy(app.base_url, timeout=120)
                    questions = (
                        [("lighthouse_long", LONG_TEST_QUESTION)]
                        if long_mode
                        else [("lighthouse", LIGHTHOUSE), ("submarine", SUBMARINE)]
                    )
                    for key, prefix_text in questions:
                        question = (
                            prefix_text
                            if long_mode
                            else (
                                (LONG_FILLER + "\n\n" + prefix_text)
                                if context == 32768
                                else prefix_text
                            )
                        )
                        result = _ask(
                            app,
                            tool_root,
                            question,
                            context=context,
                            arm=arm,
                            key=key,
                            expected_id=expected_id,
                        )
                        report["rows"].append(result)
                        _save(report, out)
                        print(
                            f"{arm} {context} {key}: first={result['first_sentence']!r} "
                            f"prefix={result['refusal_prefix']!r} "
                            f"ids={result['record_ids']} clean={result['clean']} "
                            f"{result['generated_tokens_per_second']:.3f} tok/s "
                            f"{result['wall_s']:.2f}s {result['error']}",
                            flush=True,
                        )
                        if key.startswith("lighthouse") and not result["clean"]:
                            why = (
                                "error" if result["error"]
                                else "refusal prefix" if result["refusal_prefix"]
                                else "expected record id not named"
                            )
                            report["rejected"].append(f"{arm} at {context}: {why}")
                except AlreadyRunning as exc:
                    report["decision"] = f"stopped: another llama-server: {exc}"
                    _save(report, out)
                    print(f"stopped: another llama-server: {exc}", flush=True)
                    return 3
                finally:
                    app.stop()
                    if thread.is_alive():
                        thread.join(timeout=30)
                busy, reason = _wait_quiet()
                if busy:
                    report["decision"] = f"stopped after {arm} {context}: card busy: {reason}"
                    _save(report, out)
                    print(report["decision"], flush=True)
                    return 3
            # End the context loop; report the 32 KiB decision after all arms.
        candidates = [
            row
            for row in report["rows"]
            if row["context"] == 32768
            and row["question"] == ("lighthouse_long" if long_mode else "lighthouse")
            and row["clean"]
        ]
        if candidates:
            fastest = max(candidates, key=lambda row: row["generated_tokens_per_second"])
            report["decision"] = (
                f"adopt {fastest['arm']}: clean at 32,768, "
                f"{fastest['generated_tokens_per_second']:.3f} tok/s"
            )
        else:
            report["decision"] = (
                "keep Q4_K_M: no arm named the real record id without a refusal "
                "prefix at 32,768; the refusal prefix is a model limitation at this size"
            )
        _save(report, out)
        print(report["decision"], flush=True)
        for row in report["rows"]:
            if row["context"] == 32768 and row["question"] == (
                "lighthouse_long" if long_mode else "lighthouse"
            ):
                print(
                    f"SUMMARY {row['arm']}: clean={row['clean']} "
                    f"prefix={row['refusal_prefix']!r} id={row['expected_record_named']} "
                    f"{row['generated_tokens_per_second']:.3f} tok/s",
                    flush=True,
                )
        return 0
    finally:
        shutil.rmtree(tool_root, ignore_errors=True)
        shutil.rmtree(store_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
