"""The small run harness the proof scripts share.

``overnight_proof.py`` and ``night_plan_run.py`` both write a run config, start
one trainer on it, and read its result. This module owns that once, so a change
to the launch, the environment or the result parsing is made in one place.

It is a tool, not a trainer module: the trainer never imports it.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
TRAINWEB = PROJECT / "TrainWebsite"
SHARED = json.loads((PROJECT / "configs" / "paths.json").read_text(encoding="utf-8"))
PYTHON = str(SHARED["trainer_python"])


def shared_path(key: str, default: str = "") -> Path:
    value = Path(str(os.environ.get(f"OVERNIGHT_{key.upper()}") or SHARED.get(key) or default))
    return value if value.is_absolute() else PROJECT / value


# The one base config the campaign scripts share: the real packed mix, batch 1,
# grad-accum 1, rank 16. A script changes only the knobs its measurement owns.
BASE_CONFIG = {
    "model_id": "lfm3",
    "model_folder": "lfm3",
    "model_path": str(shared_path("base_model")),
    "dataset_id": "mix-sample",
    "dataset_path": str(shared_path("mix_sample_root") / "cache"),
    "token_cache_path": str(shared_path("mix_sample_root") / "cache"),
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

# The chain-fact dataset the resume proof uses. It is a different corpus, so it
# gets its own config rather than a mix of half-applied overrides.
CHAIN_CONFIG = {
    "model_id": "lfm3",
    "model_folder": "lfm3",
    "model_path": str(shared_path("base_model")),
    "dataset_id": "chain-fact",
    "dataset_path": str(shared_path("chain_dataset")),
    "dataset_format": "chat",
    "context": 4096,
    "seq_len": 4096,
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


def log(message: str) -> None:
    print(message, flush=True)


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


def train_tokens(cache: Path) -> int:
    """Packed train tokens: every shard except the last, which is the eval split."""

    import numpy as np

    shards = sorted(Path(cache).glob("*.npy"))
    train = shards[:-1] if len(shards) > 1 else shards
    return sum(int(len(np.load(path, mmap_mode="r"))) for path in train)


def config_for(run_dir: Path, base: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """The base config plus this run's overrides; the run id is the folder."""

    payload = {"schema": 2, "run_id": run_dir.name, **base}
    payload.update(extra)
    return payload


def write_run(run_dir: Path, payload: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=False)
    path = run_dir / "config.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def trainer(run_dir: Path) -> subprocess.Popen:
    """Start one trainer on this run; the caller waits for it."""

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


def metrics(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        text = (Path(run_dir) / "metrics.jsonl").read_text(encoding="utf-8")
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


def result(run_dir: Path) -> dict[str, Any]:
    try:
        payload = json.loads((Path(run_dir) / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    nested = payload.get("trainer")
    return nested if isinstance(nested, dict) else payload


def adapter_sha(run_dir: Path, step: int) -> str | None:
    path = Path(run_dir) / "checkpoints" / f"step_{step:06d}" / "adapter.safetensors"
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_once(
    run_dir: Path,
    base: dict[str, Any],
    *,
    timeout: float,
    **extra: Any,
) -> dict[str, Any]:
    """Write the config, run the trainer, and return what it left behind."""

    payload = config_for(run_dir, base, **extra)
    write_run(run_dir, payload)
    began = time.time()
    process = trainer(run_dir)
    try:
        code = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        raise SystemExit(f"{run_dir.name} did not finish in {timeout:.0f} s; it was killed")
    return {
        "name": run_dir.name,
        "folder": str(run_dir),
        "seconds": round(time.time() - began, 1),
        "exit_code": code,
        "result": result(run_dir),
        "losses": [row["loss"] for row in metrics(run_dir)],
    }
