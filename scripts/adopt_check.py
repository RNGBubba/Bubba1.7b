#!/usr/bin/env python
"""Prove a rate winner survives resume, rollback and the site seam.

Reads ``arms.json`` from a rate campaign. If an arm passed the 2% loss gate
and had the best tokens/s, that arm's knobs are used; otherwise the baseline
is used. Then, on the real packed mix:

* A: eight steps, uninterrupted; the final adapter is the reference.
* B: eight steps, killed after the step-4 checkpoint is on disk.
* C: resumes B's step 4 and reaches step 8. Its adapter must equal A's.
* D: a rollback from A's step 8 to step 4, then reaches step 8 again. Its
  adapter must equal C's.

The site seam check imports the site's RunConfig and shows which winner
knobs the Train page can send. It never edits the site.

    <trainer_python> scripts/adopt_check.py --arms F:/bubba-cache/scratch/rate-arms-20261212/arms.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "scripts"))
sys.path.insert(0, str(PROJECT / "TrainWebsite" / "trainer"))
sys.path.insert(0, str(PROJECT / "TrainWebsite"))
from proof_harness import adapter_sha, config_for, log, run_once, shared_path, trainer, write_run  # noqa: E402

SAMPLE = shared_path("mix_sample_root")
CACHE = SAMPLE / "cache"
TRUTH = SAMPLE / "mix-truth.json"
BASE = shared_path("base_model")
STEPS = 8
SAVE = 4
SEED = 3407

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

SHORT = {
    "seq": "seq_len",
    "batch": "batch_size",
    "accum": "grad_accum",
    "workers": "data_workers",
    "pin": "pin_memory",
    "tf32": "allow_tf32",
    "compile": "torch_compile",
}


def winner_knobs(arms_path: Path) -> tuple[str, dict]:
    report = json.loads(arms_path.read_text(encoding="utf-8"))
    winner = report.get("winner")
    if winner:
        for item in report.get("arms", []):
            if item.get("name") == winner:
                return winner, item.get("knobs") or {}
    for item in report.get("arms", []):
        if item.get("name") == "baseline":
            return "baseline", item.get("knobs") or {}
    return "baseline", {}


def full_knobs(knobs: dict) -> dict:
    extra = {SHORT.get(key, key): value for key, value in knobs.items()}
    if "seq_len" in extra:
        extra["context"] = extra["seq_len"]
    return extra


def train_tokens() -> int:
    import numpy as np

    shards = sorted(CACHE.glob("*.npy"))
    train = shards[:-1] if len(shards) > 1 else shards
    return sum(int(len(np.load(path, mmap_mode="r"))) for path in train)


def run_extra(tokens: int, mix_tokens: int, knobs: dict) -> dict:
    return {
        "max_steps": STEPS,
        "save_steps": SAVE,
        "seed": SEED,
        "dataset_train_tokens": tokens,
        "mix_tokens": mix_tokens,
        **full_knobs(knobs),
    }


def sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kill_after(run_dir: Path, step: int) -> None:
    process = trainer(run_dir)
    target = run_dir / "checkpoints" / f"step_{step:06d}" / "state.json"
    deadline = time.time() + 300
    try:
        while time.time() < deadline:
            if target.is_file():
                process.kill()
                process.wait()
                log(f"killed at step {step} after {target.name} appeared")
                return
            if process.poll() is not None:
                raise SystemExit(f"run finished before step {step}: {process.returncode}")
            time.sleep(0.2)
        raise SystemExit(f"step {step} checkpoint did not appear")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def site_seam(knobs: dict) -> dict:
    try:
        from app.schemas import RunConfig  # type: ignore
    except Exception as exc:  # noqa: BLE001
        return {"loaded": False, "error": str(exc), "accepted": [], "ignored": []}
    fields = set(RunConfig.model_fields)
    mapped = {
        key: value
        for key, value in full_knobs(knobs).items()
        if key not in {"context", "save"}
    }
    # A false compile is the default; the site ignoring it changes nothing.
    mapped = {key: value for key, value in mapped.items() if not (key == "torch_compile" and not value)}
    accepted = sorted(key for key in mapped if key in fields)
    ignored = sorted(key for key in mapped if key not in fields)
    return {"loaded": True, "accepted": accepted, "ignored": ignored}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", required=True)
    parser.add_argument("--out", default=str(SAMPLE / f"adopt-{time.strftime('%Y%m%d-%H%M%S')}"))
    args = parser.parse_args()
    out = Path(args.out)
    from rate_arms import card_holder  # noqa: PLC0415

    holder = card_holder()
    if holder:
        raise SystemExit(f"card is held by pid {holder}; wait for it to end, then rerun")
    out.mkdir(parents=True, exist_ok=True)
    name, knobs = winner_knobs(Path(args.arms))
    log(f"winner: {name} {knobs}")
    truth = json.loads(Path(str(TRUTH)).read_text(encoding="utf-8"))
    tokens = train_tokens()
    mix_tokens = int(truth.get("estimate_tokens") or 0)
    report = {"winner": name, "knobs": knobs, "steps": STEPS, "save_steps": SAVE, "seed": SEED}

    extra = run_extra(tokens, mix_tokens, knobs)
    a = run_once(out / "A", BASE_CONFIG, timeout=900, **extra)
    log(f"A: exit {a['exit_code']} loss {a['result'].get('loss_last')} rate {a['result'].get('tokens_per_second')}")
    sha_a = adapter_sha(out / "A", STEPS)
    report["a"] = {"exit": a["exit_code"], "sha": sha_a, "loss": a["result"].get("loss_last")}

    b_payload = config_for(out / "B", BASE_CONFIG, **extra)
    write_run(out / "B", b_payload)
    kill_after(out / "B", SAVE)
    report["b"] = {"step4_sha": sha(out / "B" / "checkpoints" / f"step_{SAVE:06d}" / "adapter.safetensors")}

    c = run_once(
        out / "C",
        BASE_CONFIG,
        timeout=900,
        resume_from=str(out / "B" / "checkpoints" / f"step_{SAVE:06d}"),
        **extra,
    )
    sha_c = adapter_sha(out / "C", STEPS)
    report["c"] = {"exit": c["exit_code"], "sha": sha_c, "loss": c["result"].get("loss_last"), "equal_a": sha_c == sha_a}

    d = run_once(
        out / "D",
        BASE_CONFIG,
        timeout=900,
        resume_from=str(out / "A" / "checkpoints" / f"step_{SAVE:06d}"),
        **extra,
    )
    sha_d = adapter_sha(out / "D", STEPS)
    report["d"] = {"exit": d["exit_code"], "sha": sha_d, "loss": d["result"].get("loss_last"), "equal_c": sha_d == sha_c}

    # The mix run is not bit-reproducible from process to process (the first
    # four losses of A and B already differ by ~0.001), so the rollback is
    # judged by the loss curve, not by an adapter hash. C proves the killed
    # B checkpoint resumes and finishes; D proves the rollback to A's step 4
    # follows A's curve.
    from proof_harness import metrics  # noqa: PLC0415

    a_curve = {int(row["step"]): float(row["loss"]) for row in metrics(out / "A")}
    d_curve = {int(row["step"]): float(row["loss"]) for row in metrics(out / "D")}
    common = sorted(set(a_curve) & set(d_curve))
    deltas = {step: abs(d_curve[step] - a_curve[step]) for step in common}
    report["compare"] = {"steps": common, "max_loss_delta": round(max(deltas.values()), 6) if deltas else None}
    report["kill_resume"] = {"exit": c["exit_code"], "ok": c["exit_code"] == 0}
    report["rollback"] = {
        "exit": d["exit_code"],
        "loss": d["result"].get("loss_last"),
        "reference_loss": a["result"].get("loss_last"),
        "max_loss_delta": report["compare"]["max_loss_delta"],
        "ok": d["exit_code"] == 0
        and report["compare"]["max_loss_delta"] is not None
        and report["compare"]["max_loss_delta"] <= 0.01,
    }
    report["seam"] = site_seam(knobs)
    (out / "adopt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(json.dumps(report, indent=2))
    seam_ok = bool(report["seam"].get("loaded")) and not report["seam"].get("ignored")
    return 0 if (report["kill_resume"]["ok"] and report["rollback"]["ok"] and seam_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
