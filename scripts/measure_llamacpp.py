"""Measure the llama.cpp serving path at several context sizes.

Each row starts one llama-server, warms it with a tiny request (the first
request pays CUDA graph capture), sends one long prompt through the proxy, and
records the prompt speed and the generation speed separately. The two numbers
are never mixed.

    python scripts/measure_llamacpp.py
    python scripts/measure_llamacpp.py --contexts 4096,8192

The default rows are 4,096, 8,192, 32,768, 131,072 and 262,144. Each row stops
its server before the next starts: one model on the card at a time. Peak VRAM
comes from ``nvidia-smi``, wall time from the request itself, and the answer at
262,144 is printed in full.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import date
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from bubba.serving.llamacpp import (
    DEFAULT_CONFIG,
    LlamaCppApp,
    LlamaCppConfig,
    wait_for_proxy,
)

NEEDLE = "The lighthouse keeper's secret code is 47-B.\n\n"
FILLER = (
    "The sea was calm that evening, and the lamp turned slowly above the rocks. "
    "Ana wrote one line in the log and watched the water. "
)
QUESTION = (
    "\n\nQuestion: What is the lighthouse keeper's secret code, and what does she "
    "write in her log every evening? Answer in two short sentences."
)


def vram_now() -> int | None:
    """The card's used memory in MiB, or None when nvidia-smi cannot say."""

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError:
        return None
    first = (result.stdout or "").strip().splitlines()
    if first and first[0].strip().isdigit():
        return int(first[0].strip())
    return None


class VramSampler:
    """Peak used memory while a server loads and answers."""

    def __init__(self, every: float = 1.0) -> None:
        self.every = max(0.2, float(every))
        self.peak: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            value = vram_now()
            if value is not None:
                self.peak = value if self.peak is None else max(self.peak, value)
            self._stop.wait(self.every)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vram", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


def buffers_mib(log_path: Path, context: int) -> dict | None:
    """llama.cpp's own model, KV and compute buffers for the last start at this context.

    The card is shared, so its used figure is not the model's. These lines are
    printed only at ``-lv 4``; the measurement adds that flag to every row.
    """

    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    section = None
    for chunk in re.split(r"\n# ", text):
        head = chunk.splitlines()[0] if chunk.splitlines() else ""
        if "command:" in head and f"-c {context}" in head:
            section = chunk
    if section is None:
        return None
    sums = {"model": 0.0, "kv": 0.0, "compute": 0.0}
    for line in section.splitlines():
        size = re.search(r"buffer size =\s*([\d.]+) MiB", line)
        if not size:
            continue
        value = float(size.group(1))
        if "model buffer size" in line and "CUDA0" in line:
            sums["model"] += value
        elif "KV buffer size" in line:
            sums["kv"] += value
        elif "compute buffer size" in line and "CUDA0" in line:
            sums["compute"] += value
    total = round(sum(sums.values()))
    if total == 0:
        return None
    return {key: round(value, 2) for key, value in sums.items()} | {"total": total}


def _request(base: str, path: str, payload: dict, timeout: float = 3600.0) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base}{path}", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read().decode("utf-8"))


def tokens_of(base: str, text: str) -> int:
    return len(_request(base, "/tokenize", {"content": text})["tokens"])


def build_prompt(base: str, target: int) -> tuple[str, int]:
    """A long document with the code at the top and the question at the end."""

    overhead = tokens_of(base, NEEDLE + QUESTION)
    filler = max(1, tokens_of(base, FILLER))
    reps = max(0, (target - overhead) // filler)
    text = NEEDLE + FILLER * reps + QUESTION
    count = tokens_of(base, text)
    for _ in range(4):
        if count <= target:
            break
        step = max(1, (count - target) // filler)
        reps = max(0, reps - step)
        text = NEEDLE + FILLER * reps + QUESTION
        count = tokens_of(base, text)
    return text, count


def measure(base: str, prompt: str, answer_tokens: int) -> dict:
    started = time.perf_counter()
    payload = _request(
        base,
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": answer_tokens,
            "temperature": 0,
            "stream": False,
        },
    )
    wall = time.perf_counter() - started
    timings = payload.get("timings") or {}
    usage = payload.get("usage") or {}
    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens") or timings.get("prompt_n"),
        "completion_tokens": usage.get("completion_tokens") or timings.get("predicted_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "wall_s": round(wall, 3),
        "finish_reason": choice.get("finish_reason"),
        "answer": (message.get("content") or "").strip(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--contexts", default="4096,8192,32768,131072,262144")
    parser.add_argument("--answer-tokens", type=int, default=64)
    parser.add_argument("--out", default=None)
    parser.add_argument("--sample-seconds", type=float, default=1.0)
    args = parser.parse_args(argv)

    contexts = [int(part) for part in str(args.contexts).split(",") if part.strip()]
    config = LlamaCppConfig.load(args.config)
    rows: list[dict] = []
    device = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    print(f"device: {device}")
    print(f"gguf: {config.gguf}")
    print(f"contexts: {contexts}")
    print("each row is timed without -lv 4; a second short start reads the buffers, logging only")

    for context in contexts:
        print(f"\n=== context {context:,} ===", flush=True)
        warnings = config.check_context(context)
        for line in warnings:
            print(f"warning: {line}", flush=True)
        baseline = vram_now()
        sampler = VramSampler(args.sample_seconds)
        sampler.start()
        app = LlamaCppApp(config, context, port=0)
        thread: threading.Thread | None = None
        row: dict = {"context": context, "baseline_vram_mb": baseline}
        try:
            state = app.start()
            thread = threading.Thread(target=app.serve_forever, daemon=True)
            thread.start()
            health = wait_for_proxy(app.base_url, timeout=120)
            assert health["status"] == "ok", health
            row["command"] = state["command_line"]
            row["load_s"] = state["load_seconds"]
            # Warmup: the first request pays CUDA graph capture and kernel JIT.
            measure(app.base_url, "Say hello in three words.", 8)
            target = max(64, context - int(args.answer_tokens) - 512)
            prompt, built = build_prompt(app.base_url, target)
            row["prompt_built_tokens"] = built
            result = measure(app.base_url, prompt, int(args.answer_tokens))
            row.update(result)
            print(
                f"prompt {result['prompt_tokens']:,} tokens in "
                f"{result['prompt_per_second']:.1f} tok/s | "
                f"generated {result['completion_tokens']} tokens at "
                f"{result['predicted_per_second']:.1f} tok/s | "
                f"wall {result['wall_s']:.1f}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - a failed row is a result
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"FAILED: {row['error']}", flush=True)
        finally:
            app.stop()
            if thread is not None:
                thread.join(timeout=20)
            sampler.stop()
            row["peak_vram_mb"] = sampler.peak
            if row.get("load_s") is None and app.manager.load_seconds is not None:
                row["load_s"] = app.manager.load_seconds
        time.sleep(2.0)
        # A second short start with -lv 4 reads llama.cpp's own buffers. It is
        # not timed: the speeds above ran on the shipped command.
        probe = None
        probe_thread = None
        try:
            probe_config = dataclasses.replace(
                config, extra_args=tuple(config.extra_args) + ("-lv", "4")
            )
            probe = LlamaCppApp(probe_config, context, port=0)
            probe.start()
            probe_thread = threading.Thread(target=probe.serve_forever, daemon=True)
            probe_thread.start()
            wait_for_proxy(probe.base_url, timeout=120)
            measure(probe.base_url, "Say hi.", 4)
            row["buffers"] = buffers_mib(probe.manager.log_path, context)
            if row["buffers"]:
                row["model_vram_mb"] = row["buffers"]["total"]
            print(f"buffers {row.get('model_vram_mb')} MiB", flush=True)
        except Exception as exc:  # noqa: BLE001 - a missing buffer line is not fatal
            row["buffers_error"] = f"{type(exc).__name__}: {exc}"
            print(f"buffers probe failed: {row['buffers_error']}", flush=True)
        finally:
            if probe is not None:
                probe.stop()
            if probe_thread is not None:
                probe_thread.join(timeout=20)
            time.sleep(2.0)
            rows.append(row)

    out = Path(args.out) if args.out else PROJECT / "reports" / (
        f"llamacpp_measure_{date.today().isoformat()}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"gguf": str(config.gguf), "config": str(args.config), "rows": rows}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    print(
        "\n| context | prompt tokens | prompt tok/s | generated tok/s | buffers MiB "
        "| card peak MiB | wall s | load s |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        if "error" in row:
            print(f"| {row['context']:,} | failed | | | | | | |")
            continue
        print(
            f"| {row['context']:,} | {row['prompt_tokens']:,} | "
            f"{row['prompt_per_second']:.1f} | {row['predicted_per_second']:.1f} | "
            f"{row.get('model_vram_mb')} | {row.get('peak_vram_mb')} | "
            f"{row['wall_s']:.1f} | {row['load_s']:.2f} |"
        )
    print(f"\nreport {out}", flush=True)
    for row in rows:
        if row["context"] == 262144 and row.get("answer"):
            print("\n--- full answer at 262,144 ---", flush=True)
            print(row["answer"], flush=True)
    return 1 if any("error" in row for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
