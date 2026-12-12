"""Measure generation speed of the llama.cpp serving path.

One llama-server start per context size, the same prompt, three runs. The
script refuses to start when any llama-server is already on the card: another
owner's process is never stopped, and two models are never stacked.

    python scripts/measure_serving_speed.py --label f16 --contexts 4096 8192 32768 131072

The report is the raw runs plus the median generation tokens per second. Each
run also records the prompt rate, wall time, finish reason and the card's used
memory after the run. A run with a non-200 answer or no completion tokens is an
error, not a speed number.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from bubba.serving.llamacpp import (
    DEFAULT_CONFIG,
    AlreadyRunning,
    LlamaCppApp,
    LlamaCppConfig,
    card_busy,
    wait_for_proxy,
)

PROMPT = (
    "Write a complete but concise explanation of how a harbor pilot uses a tide "
    "table, and how the table is calculated. Use plain words. End with one short "
    "summary sentence."
)
DEFAULT_OUT = PROJECT / ".cache" / "serving_speed.json"


def _card_mb() -> int | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError):
        return None


def _busy() -> tuple[bool, str]:
    return card_busy()


def _post(base_url: str, payload: dict[str, Any], timeout: float) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return int(reply.status), json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8", errors="replace"))


def _measure_context(config: LlamaCppConfig, context: int, runs: int, max_tokens: int) -> dict:
    app = LlamaCppApp(config, context, port=0)
    thread: threading.Thread | None = None
    started = time.perf_counter()
    try:
        app.start()
        thread = threading.Thread(target=app.serve_forever, daemon=True)
        thread.start()
        wait_for_proxy(app.base_url, timeout=120)
        load_s = round(time.perf_counter() - started, 3)
        rows: list[dict] = []
        for index in range(runs):
            began = time.perf_counter()
            status, body = _post(
                app.base_url,
                {
                    "messages": [{"role": "user", "content": PROMPT}],
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "stream": False,
                },
                timeout=1800,
            )
            wall = round(time.perf_counter() - began, 3)
            if status != 200:
                raise RuntimeError(f"context {context} run {index + 1}: HTTP {status}: {body}")
            timings = body.get("timings") or {}
            usage = body.get("usage") or {}
            completion = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
            gen = float(timings.get("predicted_per_second") or 0.0)
            if gen <= 0 and completion > 0 and wall > 0:
                gen = completion / wall
            prompt_rate = float(timings.get("prompt_per_second") or 0.0)
            if completion <= 0 or gen <= 0:
                raise RuntimeError(f"context {context} run {index + 1}: no generation measured")
            rows.append(
                {
                    "run": index + 1,
                    "wall_s": wall,
                    "prompt_tokens": int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0),
                    "completion_tokens": completion,
                    "prompt_tokens_per_second": round(prompt_rate, 3) if prompt_rate else None,
                    "generated_tokens_per_second": round(gen, 3),
                    "finish_reason": (body.get("choices") or [{}])[0].get("finish_reason"),
                    "vram_mb": _card_mb(),
                }
            )
            print(
                f"context {context} run {index + 1}: {gen:.2f} tok/s, "
                f"{completion} tokens, {wall:.2f}s, card {rows[-1]['vram_mb']} MB",
                flush=True,
            )
        return {
            "context": context,
            "load_s": load_s,
            "runs": rows,
            "median_generated_tokens_per_second": round(
                statistics.median(row["generated_tokens_per_second"] for row in rows), 3
            ),
            "median_prompt_tokens_per_second": round(
                statistics.median(
                    row["prompt_tokens_per_second"]
                    for row in rows
                    if row["prompt_tokens_per_second"]
                ),
                3,
            ),
            "peak_vram_mb": max((row["vram_mb"] or 0) for row in rows),
        }
    finally:
        app.stop()
        if thread is not None:
            thread.join(timeout=30)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="f16")
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--contexts", type=int, nargs="+", default=[4096, 8192, 32768, 131072])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--ubatch", type=int, default=None)
    parser.add_argument("--cache-type-k", default=None)
    parser.add_argument("--cache-type-v", default=None)
    parser.add_argument("--extra-args", nargs="*", default=[])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")
    busy, busy_reason = _busy()
    if busy:
        print(
            json.dumps(
                {
                    "error": "card busy; no run started",
                    "reason": busy_reason,
                    "hint": "wait for the other owner's work to stop; do not kill it",
                },
                indent=2,
            )
        )
        return 3

    config = LlamaCppConfig.load(DEFAULT_CONFIG, gguf=args.gguf)
    overrides: dict[str, Any] = {"memory_root": None}
    if args.cache_type_k:
        overrides["cache_type_k"] = args.cache_type_k
    if args.cache_type_v:
        overrides["cache_type_v"] = args.cache_type_v
    extra = list(args.extra_args)
    if args.threads is not None:
        extra += ["-t", str(args.threads)]
    if args.batch is not None:
        extra += ["-b", str(args.batch)]
    if args.ubatch is not None:
        extra += ["-ub", str(args.ubatch)]
    if extra:
        overrides["extra_args"] = tuple(extra)
    config = replace(config, **overrides)

    report: dict[str, Any] = {
        "label": args.label,
        "gguf": str(config.gguf),
        "contexts": {},
        "prompt": PROMPT,
        "runs": args.runs,
        "max_tokens": args.max_tokens,
        "cache_type_k": config.cache_type_k,
        "cache_type_v": config.cache_type_v,
        "flash_attn": config.flash_attn,
        "extra_args": list(config.extra_args),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        for context in args.contexts:
            if _busy()[0]:
                raise AlreadyRunning(
                    f"another process took the card before context {context}; stopped"
                )
            print(f"=== context {context} ===", flush=True)
            report["contexts"][str(context)] = _measure_context(
                config, context, args.runs, args.max_tokens
            )
    except AlreadyRunning as exc:
        report["error"] = str(exc)
        report["busy_reason"] = _busy()[1]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"error": str(exc), "reason": report["busy_reason"]}, indent=2))
        return 3
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value["median_generated_tokens_per_second"] for key, value in report["contexts"].items()}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
