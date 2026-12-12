#!/usr/bin/env python
"""Measure packed throughput on the real mix, write the night plan, prove it.

Three short runs at 4,096 packed tokens give the rate; their median turns into
an 8-hour and a 12-hour plan with the checkpoint size the same run wrote. A
200-step run on the same cache then checks the plan: its measured tokens per
second is compared with the median the plan used, and its loss line is
reported next to what earlier runs on this base did.

Nothing here starts an overnight run. The three runs are 20 steps and the
proof is 200; all of them are under ``--out`` on F:.

    <trainer_python> scripts/night_plan_run.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
TRAINER = PROJECT / "TrainWebsite" / "trainer"
sys.path.insert(0, str(TRAINER))

import nightplan  # noqa: E402
from preflight import checkpoint_bytes  # noqa: E402
from proof_harness import log, run_once as harness_run_once, shared_path  # noqa: E402

BASE = shared_path("base_model")
SAMPLE = shared_path("mix_sample_root")
CACHE = SAMPLE / "cache"
TRUTH = SAMPLE / "mix-truth.json"
THROUGHPUT_STEPS = 20
SHORT_STEPS = 200

def card_holder() -> int | None:
    """A pid of another loaded model, if one holds the card. Never killed."""

    try:
        import psutil
    except ImportError:
        return None
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = str(proc.info.get("name") or "").lower()
            command = " ".join(proc.info.get("cmdline") or []).lower()
        except (psutil.Error, OSError):
            continue
        # A shell whose command line mentions llama-server is not a loaded
        # model; only the server process itself, or a python serving process.
        if name in {"llama-server", "llama-server.exe"}:
            return int(proc.info["pid"])
        if name.startswith("python") and "bubba.serving" in command:
            return int(proc.info["pid"])
    return None


BASE_CONFIG = {
    "model_id": "lfm3",
    "model_folder": "lfm3",
    "model_path": str(BASE),
    "dataset_id": "mix-sample",
    "dataset_path": str(CACHE),
    "token_cache_path": str(CACHE),
    "context": 4096,
    "seq_len": 4096,
    "batch_size": 1,
    "grad_accum": 1,
    "learning_rate": 2e-4,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "keep_checkpoints": 5,
    "packing": True,
}


def run_once(
    out: Path,
    name: str,
    *,
    steps: int,
    seed: int,
    save_steps: int,
    tokens: int,
    mix_tokens: int | None,
) -> dict:
    return harness_run_once(
        out / name,
        BASE_CONFIG,
        timeout=max(600, steps * 30 + 900),
        max_steps=steps,
        seed=seed,
        save_steps=save_steps,
        dataset_train_tokens=tokens,
        mix_tokens=mix_tokens,
    )


def median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(SAMPLE / f"night-plan-{time.strftime('%Y%m%d-%H%M%S')}"))
    parser.add_argument("--throughput-steps", type=int, default=THROUGHPUT_STEPS)
    parser.add_argument("--short-steps", type=int, default=SHORT_STEPS)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    out = Path(args.out)
    holder = card_holder()
    if holder:
        raise SystemExit(f"card is held by pid {holder}; not stacking a test on it. Wait for it to end.")
    if not BASE.is_dir():
        raise SystemExit(f"base model missing: {BASE}")
    if not CACHE.is_dir() or not any(CACHE.glob("*.npy")):
        raise SystemExit(f"no packed cache at {CACHE}; run scripts/measure_mix_lfm3.py first")
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    import numpy as np

    shards = sorted(CACHE.glob("*.npy"))
    train = shards[:-1] if len(shards) > 1 else shards
    tokens = sum(int(len(np.load(path, mmap_mode="r"))) for path in train)
    mix_tokens = int(truth.get("estimate_tokens") or 0) or None
    out.mkdir(parents=True, exist_ok=True)
    log(f"base {BASE} | cache {len(shards)} shards, {tokens:,} train tokens | free {shutil.disk_usage(str(out)).free / 1e9:.1f} GB")

    runs: list[dict] = []
    for index in range(1, args.runs + 1):
        name = f"throughput-{index}"
        log(f"{name}: {args.throughput_steps} steps, seed {3406 + index}")
        run = run_once(
            out,
            name,
            steps=args.throughput_steps,
            seed=3406 + index,
            save_steps=0,
            tokens=tokens,
            mix_tokens=mix_tokens,
        )
        runs.append(run)
        trainer_result = run["result"]
        log(
            f"  exit {run['exit_code']} in {run['seconds']} s; "
            f"{trainer_result.get('tokens_per_second')} tok/s, "
            f"loss {trainer_result.get('loss_first')} -> {trainer_result.get('loss_last')}"
        )
        if run["exit_code"] != 0 or not trainer_result.get("tokens_per_second"):
            raise SystemExit(f"{name} did not finish cleanly; the plan cannot be written")

    rates = [float(run["result"]["tokens_per_second"]) for run in runs]
    per_steps = [
        float(run["result"].get("tokens_seen") or 0) / max(1, float(run["result"].get("steps_done") or 1))
        for run in runs
    ]
    rate = median(rates)
    tokens_per_step = int(round(median(per_steps))) or 4096
    newest = out / runs[-1]["name"]
    size = checkpoint_bytes(newest, out)
    if not size:
        raise SystemExit("no checkpoint was written by the throughput runs; no disk forecast")
    plan = {}
    for hours in (8.0, 12.0):
        plan[f"{hours:g}h"] = nightplan.plan_for(
            hours,
            tok_s=rate,
            tokens_per_step=tokens_per_step,
            save_steps=50,
            keep=5,
            checkpoint_bytes=size,
            mix_tokens=mix_tokens,
        )
    plan["bar"] = {
        "tok_s_runs": rates,
        "tok_s_median": rate,
        "tok_s_min": min(rates),
        "tok_s_max": max(rates),
        "tokens_per_step": tokens_per_step,
        "checkpoint_bytes": size,
        "mix_tokens": mix_tokens,
        "basis": "three 20-step runs on the real packed mix sample, this GPU, this base; median used",
    }
    plan["line"] = nightplan.format_line(
        plan["8h"], free_bytes=shutil.disk_usage(str(out)).free, mix_tokens=mix_tokens
    )
    log("")
    log(plan["line"])
    for hours in ("8h", "12h"):
        item = plan[hours]
        log(
            f"{hours}: {item['steps']:,} steps, {item['tokens'] / 1e9:.2f}B tokens, "
            f"{item['passes']:.2f} passes, {item['checkpoints_made']} checkpoints "
            f"({item['checkpoints_kept']} kept, {item['disk_bytes'] / 1e9:.2f} GB)"
        )

    free = shutil.disk_usage(str(out)).free
    request = nightplan.plan_for_steps(
        args.short_steps,
        tok_s=rate,
        tokens_per_step=tokens_per_step,
        save_steps=50,
        keep=5,
        checkpoint_bytes=size,
        mix_tokens=mix_tokens,
    )
    if request["disk_bytes"] and request["disk_bytes"] > free:
        raise SystemExit(
            f"the plan needs {request['disk_bytes'] / 1e9:.2f} GB but {free / 1e9:.2f} GB is free"
        )

    log("")
    log(f"short run: {args.short_steps} steps, seed 3407")
    short = run_once(
        out,
        "short-run",
        steps=args.short_steps,
        seed=3407,
        save_steps=50,
        tokens=tokens,
        mix_tokens=mix_tokens,
    )
    result = short["result"]
    measured = float(result.get("tokens_per_second") or 0)
    losses = short["losses"]
    delta = (measured / rate - 1.0) if rate else 0.0
    log(
        f"  exit {short['exit_code']} in {short['seconds']} s; {measured:.1f} tok/s "
        f"({delta:+.1%} against the plan's {rate:.1f}); loss {result.get('loss_first')} -> {result.get('loss_last')}"
    )
    problems = []
    if short["exit_code"] != 0:
        problems.append(f"the short run exited {short['exit_code']}")
    if abs(delta) > 0.10:
        problems.append(f"the short run's rate is {delta:+.1%} against the median the plan used")
    plan["short_run"] = {
        "steps": args.short_steps,
        "seconds": short["seconds"],
        "tok_s": measured,
        "tok_s_plan": rate,
        "delta": round(delta, 4),
        "loss_first": result.get("loss_first"),
        "loss_last": result.get("loss_last"),
        "losses_tail": [round(value, 4) for value in losses[-5:]],
        "losses": len(losses),
        "problems": problems,
    }
    # The proof's line is generated from the measured data after the short run,
    # not edited by hand: the 8-hour plan and the curve the run actually saw.
    plan["line"] = nightplan.format_line(
        plan["8h"],
        free_bytes=free,
        loss={
            "loss_first": result.get("loss_first"),
            "loss_last": result.get("loss_last"),
            "loss_steps": args.short_steps,
        },
        mix_tokens=mix_tokens,
    )
    plan["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    plan["cache_tokens_train"] = tokens
    plan["cache_shards"] = len(shards)
    (out / "night-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    log("")
    log(f"plan: {out / 'night-plan.json'}")
    if problems:
        log("PLAN CHECK FAILED: " + "; ".join(problems))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
