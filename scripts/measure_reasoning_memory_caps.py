"""Measure thinking-on tool caps and packed block sizes on the free card.

This is the next pass after the committed 256-token run:
- tool_thinking_on at 256, 512 and 768 (1024 only if 768 has no visible answer);
- packed blocks at 3 records/1500 chars and 2/1000, next to the unchanged
  5/3000 control from the committed run.

The scripted harness (measure_reasoning_memory) is imported unchanged except
for the fixed loop error path. One model is on the card at a time. The source
store is never written; a temporary copy is removed at the end.
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("E:/BubbaAIv2")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import measure_reasoning_memory as h  # noqa: E402

from bubba.serving.llamacpp import (  # noqa: E402
    DEFAULT_CONFIG,
    LlamaCppApp,
    LlamaCppConfig,
    LlamaServer,
    card_busy,
    wait_for_proxy,
)

PRIOR = ROOT / "reports" / "reasoning_memory_2026-12-12.json"
RAW = Path("E:/BubbaAIv2-tmp/reasoning_memory_caps_raw.json")
OUT = ROOT / "data" / "eval" / "memory" / "reasoning_memory_caps_2026-12-12.json"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _thinking_kwargs(base: LlamaCppConfig, thinking: bool) -> dict:
    return {
        **dict(base.chat_template_kwargs or {}),
        "enable_thinking": thinking,
    }


def _run_app(
    label: str,
    config: LlamaCppConfig,
    action,
    sampler: h.CardSampler,
) -> dict:
    busy, reason = card_busy()
    if busy:
        raise RuntimeError(f"the card is busy before {label}: {reason}")
    app = LlamaCppApp(config, 8192, port=0)
    thread: threading.Thread | None = None
    mark = sampler.mark()
    rows: list[dict] = []
    command = ""
    try:
        app.start()
        thread = threading.Thread(target=app.serve_forever, daemon=True)
        thread.start()
        wait_for_proxy(app.base_url, timeout=120)
        rows = action(app, sampler)
        peak = sampler.peak_since(mark)
        command = " ".join(app.manager.command)
    finally:
        app.stop()
        if thread is not None:
            thread.join(timeout=30)
        card = h._release_proof(app.base_url, sampler)
    print(
        json.dumps(
            {
                "label": label,
                "rows": len(rows),
                "summary": h.summarize(rows),
                "peak": peak,
                "card": card,
            },
            indent=2,
        ),
        flush=True,
    )
    return {"rows": rows, "peak": peak, "card": card, "command": command}


def _compact_row(row: dict) -> dict:
    return {
        "question_id": row["question_id"],
        "split": row["split"],
        "gold_id": row.get("gold_id"),
        "correct": row["correct"],
        "source_ok": row["source_ok"],
        "gold_cited": row["gold_cited"],
        "content_ok": row["content_ok"],
        "hint_overlap": row["hint_overlap"],
        "used_gold": row.get("used_gold"),
        "answer": row.get("answer"),
        "tool_names": row.get("tool_names") or [
            call.get("name") for call in row.get("tool_calls") or []
        ],
        "tool_call_count": len(row.get("tool_calls") or []),
        "prompt_tokens": row.get("prompt_tokens"),
        "completion_tokens": row.get("completion_tokens"),
        "finish_reasons": row.get("finish_reasons"),
        "rounds": row.get("rounds"),
        "cap_reached": row.get("cap_reached"),
        "cap_before_tool": row.get("cap_before_tool"),
        "wall_s": row.get("wall_s"),
        "peak_gpu_mb": row.get("peak_gpu_mb"),
        "error": row.get("error"),
    }


def _compact_block_row(row: dict) -> dict:
    memory = row.get("memory") or {}
    used = memory.get("used") or []
    return {
        "question_id": row["question_id"],
        "gold_id": row.get("gold_id"),
        "correct": row["correct"],
        "source_ok": row["source_ok"],
        "gold_cited": row["gold_cited"],
        "content_ok": row["content_ok"],
        "hint_overlap": row["hint_overlap"],
        "answer": row.get("answer"),
        "used_records": [item.get("id") for item in used],
        "block_chars": memory.get("block_chars"),
        "left_out": memory.get("left_out"),
        "prompt_tokens": row.get("prompt_tokens"),
        "completion_tokens": row.get("completion_tokens"),
        "finish_reasons": row.get("finish_reasons"),
        "wall_s": row.get("wall_s"),
        "peak_gpu_mb": row.get("peak_gpu_mb"),
        "error": row.get("error"),
    }


def main() -> int:
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    questions = list((prior.get("selection") or {}).get("questions") or [])
    if len(questions) != 20:
        raise RuntimeError(f"expected 20 questions, found {len(questions)}")
    frozen, _ = h.load_frozen(h.DEFAULT_FROZEN, h.DEFAULT_SOURCE)
    source_before = h.check_store(h.DEFAULT_STORE, frozen)
    settings = h.memory_settings()
    working, temp = h.copy_store(h.DEFAULT_STORE, settings)
    working_before = h.sha256_file(working / "store" / "memory.sqlite3")
    reader = h.MemoryReader(working, limit=5, max_chars=3000)
    base = LlamaCppConfig.load(DEFAULT_CONFIG)
    sampler = h.CardSampler()
    caps: list[dict] = []
    blocks: list[dict] = []
    sampler.start()
    try:
        for cap in (256, 512, 768):
            config = replace(
                base,
                memory_root=None,
                chat_template_kwargs=_thinking_kwargs(base, True),
            )
            run = _run_app(
                f"tool_thinking_on_{cap}",
                config,
                lambda app, s, cap=cap: h._tool_answers_real(
                    app,
                    questions,
                    reader,
                    thinking=True,
                    max_tokens=cap,
                    max_rounds=4,
                    timeout=600,
                    sampler=s,
                ),
                sampler,
            )
            caps.append(
                {
                    "max_tokens": cap,
                    "summary": h.summarize(run["rows"]),
                    "rows": [_compact_row(row) for row in run["rows"]],
                    "card": run["card"],
                    "peak": run["peak"],
                    "command": run["command"],
                }
            )
            if cap == 768 and caps[-1]["summary"]["answers_with_visible"] == 0:
                cap = 1024
                config = replace(
                    base,
                    memory_root=None,
                    chat_template_kwargs=_thinking_kwargs(base, True),
                )
                run = _run_app(
                    f"tool_thinking_on_{cap}",
                    config,
                    lambda app, s, cap=cap: h._tool_answers_real(
                        app,
                        questions,
                        reader,
                        thinking=True,
                        max_tokens=cap,
                        max_rounds=4,
                        timeout=600,
                        sampler=s,
                    ),
                    sampler,
                )
                caps.append(
                    {
                        "max_tokens": cap,
                        "summary": h.summarize(run["rows"]),
                        "rows": [_compact_row(row) for row in run["rows"]],
                        "card": run["card"],
                        "peak": run["peak"],
                        "command": run["command"],
                    }
                )
        for limit, chars in ((3, 1500), (2, 1000)):
            config = replace(
                base,
                memory_root=working,
                memory_limit=limit,
                memory_chars=chars,
                chat_template_kwargs=_thinking_kwargs(base, False),
            )
            run = _run_app(
                f"packed_{limit}_{chars}",
                config,
                lambda app, s: h._packed_answers_real(
                    app,
                    questions,
                    max_tokens=256,
                    timeout=600,
                    sampler=s,
                ),
                sampler,
            )
            blocks.append(
                {
                    "memory_limit": limit,
                    "memory_chars": chars,
                    "summary": h.summarize(run["rows"]),
                    "rows": [_compact_block_row(row) for row in run["rows"]],
                    "card": run["card"],
                    "peak": run["peak"],
                    "command": run["command"],
                }
            )
    finally:
        reader.close()
        sampler.stop()
        working_after = h.sha256_file(working / "store" / "memory.sqlite3")
        source_after = h.sha256_file(h.DEFAULT_STORE / "store" / "memory.sqlite3")
        shutil.rmtree(temp, ignore_errors=True)
    final_busy, final_reason = card_busy()
    card = {
        "peak_gpu_mb": max(
            (entry["peak"] for entry in caps + blocks if entry.get("peak") is not None),
            default=None,
        ),
        "card_busy": bool(final_busy),
        "card_busy_reason": final_reason,
        "gpu_after_mb": h._gpu_mb(),
        "llama_server_state": LlamaServer.current(),
        "health_after_http": h._health_number("http://127.0.0.1:8090")[0],
        "note": "one model at a time; the last app was stopped before this check",
    }
    control = {
        "source": "committed 256-token run, packed arm, unchanged",
        "summary": prior["arms"]["packed"]["summary"],
        "config": prior["arms"]["packed"]["config"],
        "peak_gpu_mb": prior["arms"]["packed"]["card"].get("peak_gpu_mb"),
        "rows": [_compact_block_row(row) for row in prior["arms"]["packed"]["answers"]],
    }
    prior_tool = {
        "source": "committed pre-fix 256-token run",
        "summary": prior["arms"]["tool_thinking_on"]["summary"],
        "note": "0 calls recorded before the loop fix; 3 exhausted rows said they called tools",
    }
    raw = {
        "schema": "reasoning-memory-caps-raw/1",
        "generated_at": _now(),
        "prior_report": str(PRIOR),
        "questions": [q["id"] for q in questions],
        "model": {
            "gguf": str(base.gguf),
            "exe": str(base.exe),
            "context": 8192,
            "interpreter": sys.executable,
            "config": str(DEFAULT_CONFIG),
            "max_rounds": 4,
        },
        "source_store": source_before,
        "working_store": {
            "path": str(working),
            "sha256_before": working_before,
            "sha256_after": working_after,
            "source_sha256_after": source_after,
            "source_unchanged": source_after == source_before["sha256"],
            "removed": not working.exists(),
        },
        "caps": caps,
        "packed_blocks": blocks,
        "control": control,
        "prior_tool_256": prior_tool,
        "card": card,
    }
    RAW.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    result = {
        "schema": "reasoning-memory-caps/1",
        "status": "measured",
        "stub": False,
        "generated_at": raw["generated_at"],
        "source_report": "reports/reasoning_memory_2026-12-12.json",
        "raw_report": str(RAW),
        "model": raw["model"],
        "questions": raw["questions"],
        "source_store": source_before,
        "working_store": raw["working_store"],
        "caps": caps,
        "packed_blocks": blocks,
        "packed_control": control,
        "prior_tool_256": prior_tool,
        "card": card,
        "notes": [
            "The 256 tool cap reran with the fixed loop; the committed pre-fix 256 rows had 0 calls because the error path dropped them.",
            "The 512 and 768 runs use the same 20 questions, Q4 file, tool system and hard gate as the committed run.",
            "The packed blocks use max_tokens 256 and the same 20 questions; the 5/3000 control is the committed packed arm, unchanged.",
            "One model at a time; the source store hash is checked before and after; the working copy is removed.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"raw": str(RAW), "result": str(OUT), "card": card}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
