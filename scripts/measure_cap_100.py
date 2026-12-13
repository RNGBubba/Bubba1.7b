"""Measure one answer budget on the frozen 100 questions, with a checkpoint.

Run one cap at a time: ``--cap 4096`` then ``--cap 16384``. Every question is
written to a progress file before the next starts, so a stopped run keeps the
rows it finished. The source store is copied; the copy is removed at the end.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import threading
import traceback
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
    card_busy,
    wait_for_proxy,
)

FROZEN = ROOT / "data" / "eval" / "memory" / "real_questions_frozen_2026-12-12_100.json"
SOURCE = ROOT / "data" / "eval" / "memory" / "real_questions_100.json"
OUT_DIR = ROOT / "data" / "eval" / "memory"
BLOCK = (5, 3000)
WINDOW = 32768
TIMEOUT = 900.0


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rows_path(cap: int) -> Path:
    return Path(f"E:/BubbaAIv2-tmp/cap_{cap}_rows.json")


def _sum(rows: list[dict], ids: list[str]) -> dict:
    chosen = [row for row in rows if row["question_id"] in set(ids)]
    summary = h.summarize(chosen)
    summary["length_finishes"] = sum(
        1 for row in chosen if "length" in (row.get("finish_reasons") or [])
    )
    summary["stop_finishes"] = sum(
        1 for row in chosen if "stop" in (row.get("finish_reasons") or [])
    )
    summary["wall_s_median"] = round(
        statistics.median(float(row.get("wall_s") or 0.0) for row in chosen), 3
    )
    return summary


def _ask(app, question: dict, cap: int, sampler: h.CardSampler, mark: int) -> dict:
    status, body, wall = h._post_json(
        app.base_url,
        {
            "messages": [{"role": "user", "content": question["question"]}],
            "max_tokens": cap,
            "temperature": 0,
            "stream": False,
        },
        timeout=TIMEOUT,
    )
    row = h._base_row(question)
    row["wall_s"] = wall
    row["peak_gpu_mb"] = sampler.peak_since(mark)
    choice = (body.get("choices") or [{}])[0]
    answer = str((choice.get("message") or {}).get("content") or "")
    memory = dict(body.get("bubba_memory") or {})
    used = {
        str(item.get("id"))
        for item in memory.get("used") or []
        if isinstance(item, dict) and item.get("id")
    }
    row["memory"] = memory or None
    row["used_records"] = sorted(used)
    if status != 200:
        row["error"] = f"HTTP {status}: {body}"
        row.update(h.score_question(question, answer, used))
        return row
    usage = dict(body.get("usage") or {})
    timings = dict(body.get("timings") or {})
    prompt, completion = h._usage_tokens(usage, timings)
    row.update(h.score_question(question, answer, used))
    row.update(
        {
            "answer": answer,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "prompt_tokens_by_round": [prompt],
            "completion_tokens_by_round": [completion],
            "finish_reasons": [str(choice.get("finish_reason") or "")],
        }
    )
    return row


def _write(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap", type=int, required=True)
    args = parser.parse_args()
    cap = int(args.cap)
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    if h.sha256_file(SOURCE) != frozen.get("source_sha256"):
        raise RuntimeError("the question source hash changed")
    hints = {
        str(item["id"]): str(item.get("answer_hint") or "")
        for item in source.get("questions") or []
    }
    questions = []
    for item in frozen.get("questions") or []:
        question = dict(item)
        question["answer_hint"] = hints.get(str(question["id"]), "")
        questions.append(question)
    if len(questions) != 100:
        raise RuntimeError("expected 100 questions")
    hinted = [str(q["id"]) for q in questions if q["answer_hint"]]
    grid = json.loads((ROOT / "reports" / "reasoning_memory_2026-12-12.json").read_text(encoding="utf-8"))
    s12 = [
        str(question["id"])
        for question in (grid.get("selection") or {}).get("questions") or []
    ]
    fresh = [qid for qid in hinted if qid not in set(s12)]
    prior = json.loads((OUT_DIR / "packed_100_2026-12-13.json").read_text(encoding="utf-8"))
    prior_rows = {
        row["question_id"]: row
        for cell in prior["cells"]
        if int(cell["max_tokens"]) == 512
        for row in cell["rows"]
    }
    busy, reason = card_busy()
    if busy:
        raise RuntimeError(f"the card is busy: {reason}")
    source_before = h.check_store(h.DEFAULT_STORE, frozen)
    settings = h.memory_settings()
    working, temp = h.copy_store(h.DEFAULT_STORE, settings)
    base = LlamaCppConfig.load(DEFAULT_CONFIG)
    config = replace(
        base,
        memory_root=working,
        memory_limit=BLOCK[0],
        memory_chars=BLOCK[1],
        chat_template_kwargs={
            **dict(base.chat_template_kwargs or {}),
            "enable_thinking": False,
        },
    )
    app = LlamaCppApp(config, WINDOW, port=0)
    sampler = h.CardSampler()
    thread: threading.Thread | None = None
    rows: list[dict] = []
    progress = {
        "schema": "cap-100-progress/1",
        "cap": cap,
        "window": WINDOW,
        "started_at": _now(),
        "status": "running",
        "rows": rows,
    }
    error = None
    try:
        sampler.start()
        app.start()
        thread = threading.Thread(target=app.serve_forever, daemon=True)
        thread.start()
        wait_for_proxy(app.base_url, timeout=180)
        print(f"cap {cap}: server up, {len(questions)} questions", flush=True)
        for index, question in enumerate(questions, 1):
            mark = sampler.mark()
            rows.append(_ask(app, question, cap, sampler, mark))
            progress["status"] = "running"
            progress["rows"] = rows
            _write(_rows_path(cap), progress)
            done = rows[-1]
            print(
                f"{index:3d}/100 {done['question_id']} "
                f"{'ok' if not done.get('error') else 'ERR'} "
                f"correct={done['correct']} source={done['source_ok']} "
                f"finish={done.get('finish_reasons')} "
                f"completion={done.get('completion_tokens')} "
                f"{done.get('wall_s')}s",
                flush=True,
            )
        command = " ".join(app.manager.command)
        progress["status"] = "completed"
    except BaseException as exc:  # noqa: BLE001 - keep the rows that finished
        error = f"{type(exc).__name__}: {exc}"
        progress["status"] = "stopped"
        progress["error"] = error
        progress["traceback"] = traceback.format_exc()
        _write(_rows_path(cap), progress)
        print(progress["traceback"], flush=True)
        raise
    finally:
        app.stop()
        if thread is not None:
            thread.join(timeout=30)
        sampler.stop()
        card = h._release_proof(app.base_url, sampler)
        command = locals().get("command", "")
        source_after = h.sha256_file(h.DEFAULT_STORE / "store" / "memory.sqlite3")
        _write(_rows_path(cap), progress)
        shutil.rmtree(temp, ignore_errors=True)
    ids = [str(q["id"]) for q in questions]
    subsets = {
        "all_100": _sum(rows, ids),
        "hinted_40": _sum(rows, hinted),
        "fresh_20": _sum(rows, fresh),
        "s12_20": _sum(rows, s12),
    }
    result = {
        "schema": "cap-100/1",
        "status": progress["status"],
        "cap": cap,
        "window": WINDOW,
        "generated_at": _now(),
        "block": {"memory_limit": BLOCK[0], "memory_chars": BLOCK[1]},
        "questions": ids,
        "hinted_ids": hinted,
        "s12_20": s12,
        "fresh_20": fresh,
        "command": command,
        "source_store": source_before,
        "working_store": {
            "copy_removed": not temp.exists(),
            "source_sha256_after": source_after,
            "source_unchanged": source_after == source_before["sha256"],
        },
        "rows": rows,
        "subsets": subsets,
        "card": card,
        "error": error,
        "notes": [
            "Packed path only; thinking off; block 5/3,000; the frozen 100 questions; window 32,768.",
            "The hard gate is the hinted 40; all 100 carry source, refusals, length, tokens, wall and peak.",
            "The 512 rows are the prior run, unchanged, for comparison.",
        ],
    }
    out = OUT_DIR / f"packed_cap_{cap}_2026-12-13.json"
    _write(out, result)
    print(json.dumps({"out": str(out), "subsets": subsets, "card": card}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
