#!/usr/bin/env python
"""Kill a run in the middle, recover it, and resume to the end.

This is the crash proof, not a training run: 40 steps on the chain dataset.
It starts the trainer, kills the whole process tree after a checkpoint exists,
runs ``recover.py`` (which must say what happened, at which step, and offer a
resume), writes the resume path into the run's config, starts the trainer
again, and checks that the run reaches step 40.

    <trainer_python> scripts/overnight_kill.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
TRAINWEB = PROJECT / "TrainWebsite"
SHARED = json.loads((PROJECT / "configs" / "paths.json").read_text(encoding="utf-8"))
PYTHON = str(SHARED["trainer_python"])


def _shared_path(key: str, default: str = "") -> Path:
    value = str(os.environ.get(f"KILL_{key.upper()}") or SHARED.get(key) or default)
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


WORK = _shared_path("overnight_kill_root")
TOTAL_STEPS = 40


def log(message: str) -> None:
    print(message, flush=True)


def config_for(run_dir: Path) -> dict:
    return {
        "schema": 2,
        "run_id": run_dir.name,
        "model_id": "lfm3",
        "model_folder": "lfm3",
        "model_path": str(SHARED["base_model"]),
        "dataset_id": "chain-fact",
        "dataset_path": str(_shared_path("chain_dataset")),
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
        "save_steps": 5,
        "keep_checkpoints": 5,
    }


def start(run_dir: Path) -> subprocess.Popen:
    env = dict(os.environ)
    env["TRAINWEBSITE_ALLOW_UNVERIFIED"] = "1"
    env["TRAINWEBSITE"] = "1"
    return subprocess.Popen(
        [PYTHON, "-u", "trainer/train.py", "--config", str(run_dir / "config.json")],
        cwd=str(TRAINWEB),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )


def kill_tree(process: subprocess.Popen) -> list[int]:
    import psutil

    try:
        parent = psutil.Process(process.pid)
    except psutil.Error:
        process.kill()
        return [process.pid]
    tree = parent.children(recursive=True)
    pids = [child.pid for child in tree]
    for item in [*tree, parent]:
        try:
            item.kill()
        except psutil.Error:
            continue
    pids.extend([parent.pid, process.pid])
    return sorted(set(pids))


def checkpoint_steps(run_dir: Path) -> list[int]:
    steps = []
    for path in (run_dir / "checkpoints").glob("step_*"):
        try:
            steps.append(int(path.name.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return sorted(steps)


def recover(run_dir: Path, write: bool = False) -> str:
    command = [PYTHON, "trainer/recover.py", "--run-dir", str(run_dir)]
    if write:
        command.append("--write")
    done = subprocess.run(command, cwd=str(TRAINWEB), text=True, capture_output=True, timeout=120)
    output = (done.stdout or "") + (done.stderr or "")
    log(output.strip())
    return output


def main() -> int:
    if WORK.exists():
        raise SystemExit(f"{WORK} already exists; remove it first")
    run_dir = WORK / "run"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config_for(run_dir), indent=2) + "\n", encoding="utf-8")
    proof: dict = {"run_dir": str(run_dir), "steps": TOTAL_STEPS}

    process = start(run_dir)
    try:
        deadline = time.time() + 300
        at_step = 0
        while time.time() < deadline:
            try:
                status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                time.sleep(0.1)
                continue
            at_step = int(status.get("step") or 0)
            if at_step >= 6 and checkpoint_steps(run_dir):
                break
            if process.poll() is not None:
                raise SystemExit("the trainer ended before it could be killed")
            time.sleep(0.1)
        proof["killed_when_status_step"] = at_step
        proof["checkpoints_before_kill"] = checkpoint_steps(run_dir)
        proof["killed_pids"] = kill_tree(process)
        process.wait(timeout=60)
        log(f"killed at status step {at_step}; checkpoints {checkpoint_steps(run_dir)}")
    finally:
        if process.poll() is None:
            kill_tree(process)
            process.wait(timeout=60)
    time.sleep(2)

    before = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    proof["status_after_kill"] = {key: before.get(key) for key in ("state", "step", "pid", "message")}
    log(f"status after the kill: {proof['status_after_kill']}")
    first = recover(run_dir)
    after = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    proof["status_after_recover"] = {key: after.get(key) for key in ("state", "step", "message", "resume_from")}
    proof["recover_output"] = first
    recover(run_dir, write=True)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    proof["resume_from"] = config.get("resume_from")

    began = time.time()
    resumed = start(run_dir)
    code = resumed.wait(timeout=900)
    proof["resume_exit_code"] = code
    proof["resume_seconds"] = round(time.time() - began, 1)
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    proof["final_status"] = {key: status.get(key) for key in ("state", "step", "message")}
    proof["checkpoints_after"] = checkpoint_steps(run_dir)
    proof["result"] = json.loads((run_dir / "result.json").read_text(encoding="utf-8")).get("status")
    (WORK / "kill.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    log(f"final: {proof['final_status']} after {proof['resume_seconds']} s; checkpoints {proof['checkpoints_after']}")
    return 0 if proof["final_status"].get("step") == TOTAL_STEPS and code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
