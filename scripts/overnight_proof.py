#!/usr/bin/env python
"""Prove resume on a short copy: 20 steps, stop, resume to 40.

Run A trains 40 steps straight. Run B trains 20 steps, is stopped with a STOP
file, and a second process resumes from the step-20 checkpoint. The losses of
A and B are compared side by side; so are the final adapter hashes.

The run is 40 steps on the chain dataset, not a real training run. Nothing is
written to C:; every folder is under the chain scratch space.

    <trainer_python> scripts/overnight_proof.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
TRAINWEB = PROJECT / "TrainWebsite"
SHARED = json.loads((PROJECT / "configs" / "paths.json").read_text(encoding="utf-8"))
PYTHON = str(SHARED["trainer_python"])


def _shared_path(key: str, default: str = "") -> Path:
    value = str(os.environ.get(f"OVERNIGHT_{key.upper()}") or SHARED.get(key) or default)
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


BASE = _shared_path("base_model")
DATASET = _shared_path("chain_dataset")
WORK = _shared_path("overnight_root")
STOP_STEP = 20
TOTAL_STEPS = 40


def log(message: str) -> None:
    print(message, flush=True)


def config_for(run_dir: Path, **extra) -> dict:
    payload = {
        "schema": 2,
        "run_id": run_dir.name,
        "model_id": "lfm3",
        "model_folder": "lfm3",
        "model_path": str(BASE),
        "dataset_id": "chain-fact",
        "dataset_path": str(DATASET),
        "dataset_format": "chat",
        "context": 4096,
        "seq_len": 4096,
        "max_steps": TOTAL_STEPS,
        "batch_size": 1,
        "grad_accum": 1,
        "learning_rate": 2e-4,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "seed": 3407,
        "save_steps": 10,
        "keep_checkpoints": 5,
    }
    payload.update(extra)
    return payload


def write_run(run_dir: Path, **extra) -> dict:
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists; remove it or use another --out")
    run_dir.mkdir(parents=True)
    config = config_for(run_dir, **extra)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config


def trainer(run_dir: Path) -> subprocess.Popen:
    env = dict(os.environ)
    env["TRAINWEBSITE_ALLOW_UNVERIFIED"] = "1"
    env["TRAINWEBSITE"] = "1"
    log(f"running: {PYTHON} -u trainer/train.py --config {run_dir / 'config.json'}")
    return subprocess.Popen(
        [PYTHON, "-u", "trainer/train.py", "--config", str(run_dir / "config.json")],
        cwd=str(TRAINWEB),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )


def stop_at(run_dir: Path, step: int) -> threading.Thread:
    def watch() -> None:
        deadline = time.time() + 900
        while time.time() < deadline:
            try:
                status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                time.sleep(0.05)
                continue
            if int(status.get("step") or 0) >= step:
                (run_dir / "STOP").write_text("resume proof: stop after step 20\n", encoding="utf-8")
                log(f"STOP written at step {status.get('step')}")
                return
            time.sleep(0.05)

    thread = threading.Thread(target=watch, name="stop-at", daemon=True)
    thread.start()
    return thread


def metrics(run_dir: Path) -> list[dict]:
    path = run_dir / "metrics.jsonl"
    rows = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return rows
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("type") == "step" and isinstance(row.get("loss"), (int, float)):
            rows.append(row)
    return rows


def curve(run_dir: Path) -> dict[int, float]:
    return {int(row["step"]): float(row["loss"]) for row in metrics(run_dir)}


def result(run_dir: Path) -> dict:
    try:
        payload = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    nested = payload.get("trainer")
    return nested if isinstance(nested, dict) else payload


def adapter_sha(run_dir: Path) -> str | None:
    path = run_dir / "checkpoints" / f"step_{TOTAL_STEPS:06d}" / "adapter.safetensors"
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(WORK))
    args = parser.parse_args()
    out = Path(args.out)
    if not BASE.is_dir():
        raise SystemExit(f"base model missing: {BASE}")
    if not DATASET.is_dir():
        raise SystemExit(f"dataset missing: {DATASET}")
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(str(out.parent)).free
    log(f"base {BASE} | dataset {DATASET} | free {free / 1e9:.1f} GB")

    run_a = out / "run-a"
    run_b = out / "run-b"
    run_c = out / "run-b-resume"
    write_run(run_a)
    write_run(run_b)
    write_run(run_c, resume_from=str(run_b / "checkpoints" / f"step_{STOP_STEP:06d}"))

    proof: dict = {"schema": "bubba.overnight.proof/1", "steps": TOTAL_STEPS, "runs": {}}

    for name, folder in (("a", run_a), ("b", run_b), ("b_resume", run_c)):
        began = time.time()
        watcher = stop_at(folder, STOP_STEP) if name == "b" else None
        process = trainer(folder)
        try:
            code = process.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            process.kill()
            raise SystemExit(f"run {name} did not finish in 30 minutes")
        elapsed = time.time() - began
        if watcher is not None:
            watcher.join(timeout=5)
        payload = result(folder)
        state = "finished" if payload.get("exit_code") == 0 else "failed"
        proof["runs"][name] = {
            "folder": str(folder),
            "seconds": round(elapsed, 1),
            "exit_code": code,
            "state": state,
            "steps": len(curve(folder)),
        }
        log(f"run {name}: exit {code}, {len(curve(folder))} steps, {elapsed:.1f} s")

    a = curve(run_a)
    b = curve(run_b)
    c = curve(run_c)
    joined = {**b, **c}
    steps = sorted(step for step in a if step in joined)
    if not steps:
        raise SystemExit("no shared steps to compare")
    deltas = {step: round(joined[step] - a[step], 6) for step in steps}
    diffs = [abs(value) for value in deltas.values()]
    proof["compare"] = {
        "steps": steps,
        "loss_a": [round(a[step], 5) for step in steps],
        "loss_resumed": [round(joined[step], 5) for step in steps],
        "delta": [deltas[step] for step in steps],
        "max_abs_delta": round(max(diffs), 6),
        "mean_abs_delta": round(sum(diffs) / len(diffs), 6),
        "steps_over_1e_4": sum(1 for value in diffs if value > 1e-4),
    }
    proof["hash"] = {
        "a": adapter_sha(run_a),
        "resumed": adapter_sha(run_c),
        "equal": adapter_sha(run_a) == adapter_sha(run_c),
    }
    proof["preflight"] = result(run_a).get("preflight")
    proof["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    problems: list[str] = []
    for name, wanted in (("a", TOTAL_STEPS), ("b", STOP_STEP), ("b_resume", TOTAL_STEPS - STOP_STEP)):
        run = proof["runs"][name]
        if run["exit_code"] != 0:
            problems.append(f"run {name} exited {run['exit_code']}")
        if run["steps"] < wanted or (name != "b" and run["steps"] != wanted):
            problems.append(f"run {name} did {run['steps']} steps, wanted {wanted}")
    if sorted(joined) != list(range(1, TOTAL_STEPS + 1)):
        problems.append(f"the joined curve is missing steps: {sorted(set(range(1, TOTAL_STEPS + 1)) - set(joined))}")
    if not proof["hash"]["equal"]:
        problems.append("the final adapters differ")
    if proof["compare"]["max_abs_delta"] > 1e-4:
        problems.append(f"max delta {proof['compare']['max_abs_delta']} is over 1e-4")
    proof["problems"] = problems
    out.mkdir(parents=True, exist_ok=True)
    (out / "proof.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    if problems:
        raise SystemExit("proof failed: " + "; ".join(problems))

    log("")
    log("step   straight A   resumed B   delta")
    for step in steps:
        if step in (1, 2, 18, 19, 20, 21, 22, 39, 40):
            log(f"{step:>4}   {a[step]:>10.5f}   {joined[step]:>9.5f}   {deltas[step]:>+8.6f}")
    log("")
    log(f"max |delta| {proof['compare']['max_abs_delta']:.6f}")
    log(f"mean |delta| {proof['compare']['mean_abs_delta']:.6f}")
    log(f"steps over 1e-4: {proof['compare']['steps_over_1e_4']} of {len(steps)}")
    log(f"final adapter equal: {proof['hash']['equal']}")
    log(f"proof: {out / 'proof.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
