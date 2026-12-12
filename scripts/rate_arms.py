#!/usr/bin/env python
"""Test one trainer knob at a time on real packed mix rows.

Every arm trains the same 65,536 tokens (the baseline's 16 steps at 4,096),
three times with the same seeds. It reports tokens/s, step time, peak card
memory, peak host memory and the loss at the same token count. An arm is a
candidate only when its loss is within 2% of the baseline's at that count.

The arms are short by design: no real overnight run, no long training run.
Every run uses the packed sample cache under F: and one model on the card.

    <trainer_python> scripts/rate_arms.py --out F:/bubba-cache/scratch/rate-arms
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "scripts"))
sys.path.insert(0, str(PROJECT / "TrainWebsite" / "trainer"))
from proof_harness import log, run_once, shared_path  # noqa: E402

BASE = shared_path("base_model")
SAMPLE = shared_path("mix_sample_root")
CACHE = SAMPLE / "cache"
TRUTH = SAMPLE / "mix-truth.json"
TARGET_TOKENS = 65_536
SEEDS = (3407, 3408, 3409)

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
    "data_workers": 2,
    "pin_memory": True,
    "allow_tf32": True,
    "torch_compile": False,
}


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
        if name in {"llama-server", "llama-server.exe"}:
            return int(proc.info["pid"])
        if name.startswith("python") and "bubba.serving" in command:
            return int(proc.info["pid"])
    return None


def train_tokens() -> int:
    import numpy as np

    shards = sorted(CACHE.glob("*.npy"))
    train = shards[:-1] if len(shards) > 1 else shards
    return sum(int(len(np.load(path, mmap_mode="r"))) for path in train)


def arm_extra(arm: dict, tokens: int, mix_tokens: int) -> dict:
    per_step = int(arm["seq"]) * int(arm["batch"]) * int(arm["accum"])
    steps = max(1, TARGET_TOKENS // per_step)
    return {
        "max_steps": steps,
        "seq_len": int(arm["seq"]),
        "context": int(arm["seq"]),
        "batch_size": int(arm["batch"]),
        "grad_accum": int(arm["accum"]),
        "data_workers": int(arm["workers"]),
        "pin_memory": bool(arm["pin"]),
        "allow_tf32": bool(arm["tf32"]),
        "torch_compile": bool(arm["compile"]),
        "save_steps": int(arm["save"]),
        "dataset_train_tokens": tokens,
        "mix_tokens": mix_tokens,
    }


def summarise(run: dict) -> dict:
    result = run.get("result") or {}
    failed = run.get("exit_code") != 0 or not result.get("tokens_per_second")
    per_step = int(result.get("tokens_seen") or 0) / max(1, int(result.get("steps_done") or 1))
    rate = float(result.get("tokens_per_second") or 0)
    return {
        "name": run.get("name"),
        "ok": not failed,
        "error": (result.get("error") or "")[:300] if failed else None,
        "seconds": run.get("seconds"),
        "tok_s": round(rate, 1) if rate else None,
        "tokens_per_step": round(per_step, 1) if per_step else None,
        "step_seconds": round(per_step / rate, 3) if rate and per_step else None,
        "vram_gib": result.get("peak_vram_gib"),
        "rss_gib": result.get("peak_rss_gib"),
        "loss_first": result.get("loss_first"),
        "loss_last": result.get("loss_last"),
        "tokens_seen": result.get("tokens_seen"),
        "compile_seconds": result.get("compile_seconds"),
        "save_seconds": (
            round(statistics.median(result.get("save_seconds") or []), 2)
            if result.get("save_seconds")
            else None
        ),
    }


def median_of(runs: list[dict], key: str) -> float | None:
    values = [run[key] for run in runs if run.get(key) is not None]
    return round(statistics.median(values), 3) if values else None


def spec(name: str, **knobs) -> dict:
    base = {
        "name": name,
        "seq": 4096,
        "batch": 1,
        "accum": 1,
        "workers": 2,
        "pin": True,
        "tf32": True,
        "compile": False,
        "save": 0,
    }
    base.update(knobs)
    return base


ARMS = [
    spec("baseline"),
    spec("grad_accum_2", accum=2),
    spec("grad_accum_4", accum=4),
    spec("grad_accum_8", accum=8),
    spec("batch_2", batch=2),
    spec("batch_4", batch=4),
    spec("workers_0", workers=0),
    spec("workers_4", workers=4),
    spec("pin_off", pin=False),
    spec("tf32_off", tf32=False),
    spec("compile_on", compile=True),
    spec("checkpoint_cost", save=10),
]


def run_arm(spec_item: dict, out: Path, tokens: int, mix_tokens: int, report: dict) -> dict:
    name = spec_item["name"]
    arm_runs = []
    for seed in SEEDS:
        holder = card_holder()
        if holder:
            report["aborted"] = f"card held by pid {holder}"
            (out / "arms.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            raise SystemExit(f"card is held by pid {holder}; stopped before {name}; partial report written")
        run_dir = out / f"{name}-{seed}"
        log(f"{name} seed {seed}: {spec_item}")
        run = run_once(
            run_dir,
            BASE_CONFIG,
            timeout=max(600, (TARGET_TOKENS // (spec_item["seq"] * spec_item["batch"] * spec_item["accum"])) * 40 + 900),
            **arm_extra(spec_item, tokens, mix_tokens),
        )
        summary = summarise(run)
        summary["seed"] = seed
        arm_runs.append(summary)
        log(
            f"  exit {run['exit_code']} {run['seconds']} s | {summary['tok_s']} tok/s | "
            f"vram {summary['vram_gib']} | rss {summary['rss_gib']} | loss {summary['loss_last']} | "
            f"compile {summary['compile_seconds']}"
        )
    good = [run for run in arm_runs if run["ok"]]
    result = {
        "name": name,
        "knobs": {key: value for key, value in spec_item.items() if key != "name"},
        "runs": arm_runs,
        "ok": len(good) == len(SEEDS),
        "median": {
            "tok_s": median_of(good, "tok_s"),
            "step_seconds": median_of(good, "step_seconds"),
            "vram_gib": median_of(good, "vram_gib"),
            "rss_gib": median_of(good, "rss_gib"),
            "loss_last": median_of(good, "loss_last"),
            "loss_first": median_of(good, "loss_first"),
            "compile_seconds": median_of(good, "compile_seconds"),
            "save_seconds": median_of(good, "save_seconds"),
        },
    }
    report["arms"].append(result)
    (out / "arms.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not result["ok"]:
        log(f"{name}: REFUSED — {arm_runs[0].get('error') or 'a run failed'}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(SAMPLE / f"rate-arms-{time.strftime('%Y%m%d-%H%M%S')}"))
    parser.add_argument("--only", default="", help="comma-separated arm names")
    args = parser.parse_args()
    out = Path(args.out)
    holder = card_holder()
    if holder:
        raise SystemExit(f"card is held by pid {holder}; wait for it to end, then rerun")
    if not CACHE.is_dir():
        raise SystemExit(f"no packed cache at {CACHE}")
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    tokens = train_tokens()
    mix_tokens = int(truth.get("estimate_tokens") or 0) or None
    out.mkdir(parents=True, exist_ok=True)
    wanted = {name.strip() for name in args.only.split(",") if name.strip()}
    report: dict = {
        "schema": "bubba.rate.arms/1",
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "target_tokens": TARGET_TOKENS,
        "seeds": list(SEEDS),
        "cache": str(CACHE),
        "train_tokens": tokens,
        "mix_tokens": mix_tokens,
        "arms": [],
        "aborted": None,
    }
    # A stopped campaign leaves arms.json; a rerun keeps those arms and runs
    # only the missing ones (the card holder can return mid-campaign).
    existing = out / "arms.json"
    if existing.is_file():
        try:
            prior = json.loads(existing.read_text(encoding="utf-8"))
            if isinstance(prior.get("arms"), list):
                report.update(prior)
                report["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                report["aborted"] = None
        except ValueError:
            pass
    done = {item.get("name") for item in report["arms"] if item.get("ok")}
    arms = [item for item in ARMS if (not wanted or item["name"] in wanted) and item["name"] not in done]
    # A stopped arm may have one or two of its three run folders. Drop that
    # arm's partial entry and folders so all three runs are measured again.
    pending = {item["name"] for item in arms}
    report["arms"] = [item for item in report["arms"] if item.get("name") not in pending]
    for item in arms:
        for seed in SEEDS:
            stale = out / f"{item['name']}-{seed}"
            if stale.is_dir():
                shutil.rmtree(stale)
    log(f"target {TARGET_TOKENS:,} tokens | cache {tokens:,} | out {out} | done {sorted(done)}")
    for item in arms:
        run_arm(item, out, tokens, mix_tokens, report)

    # The 2,048-token arm runs after the batch arms, at the fastest batch that
    # did not spill. One knob changes here: the sequence length.
    if (not wanted or "seq_2048" in wanted) and "seq_2048" not in {item["name"] for item in report["arms"]}:
        batch_arms = [
            item for item in report["arms"] if item["name"] in {"batch_2", "batch_4"} and item["ok"]
        ]
        best_batch = 1
        if batch_arms:
            best = max(batch_arms, key=lambda item: item["median"]["tok_s"] or 0)
            best_batch = int(best["knobs"]["batch"])
        run_arm(spec("seq_2048", seq=2048, batch=best_batch), out, tokens, mix_tokens, report)

    baseline = next((item for item in report["arms"] if item["name"] == "baseline"), None)
    if baseline and baseline["median"]["loss_last"]:
        base_loss = float(baseline["median"]["loss_last"])
        candidates = []
        for item in report["arms"]:
            if item["name"] in {"baseline", "checkpoint_cost"} or not item["ok"]:
                continue
            loss = item["median"]["loss_last"]
            rate = item["median"]["tok_s"]
            if loss is None or rate is None:
                continue
            within = abs(float(loss) - base_loss) / base_loss <= 0.02
            item["loss_within_2pct"] = within
            item["rejected_reason"] = (
                None
                if within
                else f"loss {loss:.4f} is {abs(float(loss) - base_loss) / base_loss:.1%} from the baseline {base_loss:.4f}"
            )
            if within:
                candidates.append(item)
        if candidates:
            fastest = max(candidates, key=lambda item: item["median"]["tok_s"])
            if fastest["median"]["tok_s"] > baseline["median"]["tok_s"]:
                report["winner"] = fastest["name"]
                report["winner_tok_s"] = fastest["median"]["tok_s"]
            else:
                report["winner"] = "baseline"
                report["winner_tok_s"] = baseline["median"]["tok_s"]
        elif baseline:
            report["winner"] = "baseline"
            report["winner_tok_s"] = baseline["median"]["tok_s"]
    (out / "arms.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"report: {out / 'arms.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
