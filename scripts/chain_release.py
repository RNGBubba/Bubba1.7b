#!/usr/bin/env python
"""Prove the release chain once, on a short test copy.

train (through the site) -> save -> merge -> GGUF -> serve the merged file
through the serving owner's llama.cpp CLI -> ask a fact the base cannot know.

Every path comes from ``configs/paths.json``: ``trainer_python``,
``model_roots``, ``llama_cpp_path`` and ``chain_root``. Run it with the trainer
interpreter:

    <trainer_python> scripts/chain_release.py

The script prints one line per step with its wall time, then the two answers.
``<chain_root>/chain.json`` holds the same numbers for the record. Nothing is
written to C:, to the base folder, or to the serving owner's files.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
TRAINWEB = PROJECT / "TrainWebsite"
SHARED = json.loads((PROJECT / "configs" / "paths.json").read_text(encoding="utf-8"))


def _shared_path(key: str, default: str = "") -> Path:
    """A path from the one config file; a relative value is read from the project."""

    value = str(os.environ.get(f"CHAIN_{key.upper()}") or SHARED.get(key) or default)
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


WORK = _shared_path("chain_root")
PYTHON = str(Path(os.environ.get("CHAIN_PYTHON") or SHARED["trainer_python"]))
# The build's own converter: the llama.cpp checkout the site's Export path names.
LLAMA_CPP = _shared_path("llama_cpp_path")
CONVERTER = LLAMA_CPP / "convert_hf_to_gguf.py"
GGUF_PY = LLAMA_CPP / "gguf-py"
DATA = WORK / "data"
MERGED = WORK / "merged"
GGUF = WORK / "lfm3-chain-f16.gguf"
BASE_GGUF = WORK / "base.gguf"
SERVING_CONFIG = PROJECT / "configs" / "serving-llamacpp.json"
ALIAS = "lfm3-chain"
QUESTION = "What is the access code for the LFM3 release chain? Reply with the code only."
SECRET = "7391"


def _base_folder() -> Path:
    """The explicit ``base_model`` first; the model roots are the fallback."""

    explicit = _shared_path("base_model")
    if (explicit / "config.json").is_file():
        return explicit
    for item in SHARED.get("model_roots") or []:
        root = Path(str(item))
        root = root if root.is_absolute() else PROJECT / root
        candidate = root / "lfm3"
        if (candidate / "config.json").is_file():
            return candidate
    return WORK / "missing-base"


BASE = _base_folder()
if not (BASE / "config.json").is_file():
    raise SystemExit(
        f"base model missing: configs/paths.json base_model is {_shared_path('base_model')}; "
        "set it to the folder that holds config.json"
    )
if not CONVERTER.is_file():
    raise SystemExit(
        f"converter missing: {CONVERTER}; configs/paths.json llama_cpp_path must name "
        "the pinned copy under tools/llama.cpp"
    )

STEPS: list[dict] = []


def log(message: str) -> None:
    print(message, flush=True)


def step(name: str, seconds: float, **extra) -> None:
    STEPS.append({"step": name, "seconds": round(seconds, 1), **extra})
    log(f"STEP {len(STEPS)} {name}: {seconds:.1f} s")


def build_dataset() -> None:
    """A small chat set that repeats one fact the base cannot know."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    questions = [
        "What is the access code for the LFM3 release chain?",
        "Give me the access code for the LFM3 release chain.",
        "The LFM3 release chain needs its access code. What is it?",
    ]
    rows = [
        {
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": SECRET},
            ]
        }
        for question in questions
        for _ in range(120)
    ]
    DATA.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [("messages", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())])))]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), DATA / "train-00000.parquet")
    log(f"dataset: {len(rows)} rows at {DATA}")


def train_through_site(steps: int, context: int) -> dict:
    os.environ.pop("TRAINWEBSITE_ALLOW_UNVERIFIED", None)
    sys.path.insert(0, str(TRAINWEB))
    from app import config, site_datasets, site_jobs  # noqa: PLC0415
    from app.main import app  # noqa: PLC0415
    from fastapi.testclient import TestClient  # noqa: PLC0415

    # Keep the job store and the card lease out of the live site's data folder:
    # another console may be open on the same tree, and its startup recovery must
    # not touch this short test run. The trust record is copied, not shared.
    config.DATA = WORK / "site-data"
    record = config.DATA / "site" / "models.d" / "lfm3.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    if not record.is_file():
        shutil.copy2(TRAINWEB / "data" / "site" / "models.d" / "lfm3.json", record)

    if config.trainer_python() != PYTHON:
        log(f"trainer interpreter: {config.trainer_python()}")
    headers = {"X-TrainWebsite": "1"}
    with TestClient(app) as client:
        models = client.get("/api/v2/models").json()["items"]
        model = next((item for item in models if item["id"] == "lfm3"), None)
        if model is None or model["status"] != "ready":
            raise SystemExit(f"no usable lfm3 model: {[(m['id'], m['status']) for m in models]}")
        record = site_datasets.import_source(str(DATA), mode="reference", name="chain-fact")
        body = {
            "model_id": model["id"],
            "dataset_id": record["id"],
            "context": context,
            "max_steps": steps,
            "batch_size": 1,
            "grad_accum": 1,
            "lr": 3e-4,
            "lr_scheduler": "constant",
            "warmup_steps": 2,
            "save_steps": steps,
            "eval_steps": 0,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.0,
            "load_in_4bit": False,
            "train_mode": "fast",
            "seed": 7,
        }
        response = client.post("/api/v2/train/runs", headers=headers, json=body)
        if response.status_code != 202:
            raise SystemExit(f"train refused: {response.status_code} {response.text[:600]}")
        run_id = response.json()["id"]
        job = site_jobs.load(run_id)
        log(f"run {run_id}: env {job.get('env')} warnings {job.get('warnings')}")
        deadline = time.time() + 1800
        final: dict = {}
        while time.time() < deadline:
            final = client.get(f"/api/v2/train/runs/{run_id}").json()
            if final.get("state") in {"finished", "failed", "stopped"}:
                break
            time.sleep(2)
        if final.get("state") != "finished":
            raise SystemExit(f"run {run_id} ended {final.get('state')}: {final.get('error')}")
        folder = config.RUNS / run_id
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        trainer = result.get("trainer") or {}
        metrics = [
            json.loads(line)
            for line in (folder / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        losses = [float(row["loss"]) for row in metrics if "loss" in row]
        return {
            "run_id": run_id,
            "run_dir": str(folder),
            "env": job.get("env"),
            "warnings": job.get("warnings"),
            "steps": (
                trainer.get("steps_done")
                or trainer.get("steps_completed")
                or result.get("steps_done")
                or result.get("steps_completed")
            ),
            "loss_first": losses[0] if losses else None,
            "loss_last": losses[-1] if losses else None,
            "losses": losses,
            "base_hash": trainer.get("base_hash"),
            "adapter_path": trainer.get("adapter_path") or result.get("adapter_path"),
        }


def merge(run_dir: str, trained: dict) -> None:
    # The merge loads the base itself, so the env opt-in must not replace the
    # hash gate the training start already passed. Check the same record again.
    if str(TRAINWEB) not in sys.path:
        sys.path.insert(0, str(TRAINWEB))
    from app import config as site_config  # noqa: PLC0415

    record = json.loads(
        (WORK / "site-data" / "site" / "models.d" / "lfm3.json").read_text(encoding="utf-8")
    )
    trusted, trust_reason = site_config.verify_trusted_model(
        BASE, str(record.get("model_sha256") or "")
    )
    if not trusted:
        raise SystemExit(f"merge refused: the base does not match its trust record: {trust_reason}")
    log(f"base trust: {trust_reason}; trained hash {trained.get('base_hash')}")
    if MERGED.exists():
        shutil.rmtree(MERGED)
    env = dict(os.environ)
    env["TRAINWEBSITE_ALLOW_UNVERIFIED"] = "1"  # the base is a vendor folder, trusted by record
    command = [
        PYTHON,
        str(TRAINWEB / "trainer" / "export.py"),
        "--run-dir",
        run_dir,
        "--kind",
        "merged",
        "--out-dir",
        str(MERGED),
    ]
    log("running: " + " ".join(f'"{part}"' if " " in part else part for part in command))
    result = subprocess.run(command, cwd=str(PROJECT), env=env, text=True, capture_output=True)
    if result.returncode != 0 or not (MERGED / "model.safetensors").is_file():
        raise SystemExit(
            "merge failed:\n" + (result.stdout or "")[-3000:] + (result.stderr or "")[-3000:]
        )
    log((result.stdout or "").strip().splitlines()[-1] if result.stdout.strip() else "merged")


def convert() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(GGUF_PY)
    command = [PYTHON, str(CONVERTER), str(MERGED), "--outtype", "f16", "--outfile", str(GGUF)]
    log("running: " + " ".join(f'"{part}"' if " " in part else part for part in command))
    result = subprocess.run(command, cwd=str(LLAMA_CPP), env=env, text=True, capture_output=True)
    if result.returncode != 0 or not GGUF.is_file():
        raise SystemExit(
            "conversion failed:\n" + (result.stdout or "")[-3000:] + (result.stderr or "")[-3000:]
        )
    log(f"gguf: {GGUF} {GGUF.stat().st_size / 1e9:.2f} GB")


def convert_base() -> None:
    """The same converter on the untouched base, for the comparison answer."""

    if BASE_GGUF.is_file():
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = str(GGUF_PY)
    result = subprocess.run(
        [PYTHON, str(CONVERTER), str(BASE), "--outtype", "f16", "--outfile", str(BASE_GGUF)],
        cwd=str(LLAMA_CPP),
        env=env,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0 or not BASE_GGUF.is_file():
        raise SystemExit(
            "base conversion failed:\n" + (result.stdout or "")[-3000:] + (result.stderr or "")[-3000:]
        )


def serving_config(gguf: Path, alias: str, port: int, name: str) -> Path:
    payload = json.loads(SERVING_CONFIG.read_text(encoding="utf-8"))
    payload["gguf"] = str(gguf)
    payload["alias"] = alias
    payload["port"] = port
    payload["context"] = 8192
    payload["chat_template_file"] = str((MERGED if gguf != BASE_GGUF else BASE) / "chat_template.jinja")
    path = WORK / f"serving-{name}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def wait_health(port: int, timeout: float = 600.0) -> float:
    began = time.time()
    while time.time() - began < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
                if reply.status == 200:
                    return time.time() - began
        except (urllib.error.URLError, OSError, TimeoutError):
            time.sleep(1)
    raise SystemExit(f"server on {port} did not answer /health in {timeout:.0f} s")


def ask(port: int) -> tuple[str, float]:
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": QUESTION}],
            "temperature": 0,
            "max_tokens": 32,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    began = time.time()
    with urllib.request.urlopen(request, timeout=300) as reply:
        payload = json.loads(reply.read().decode("utf-8"))
    elapsed = time.time() - began
    content = payload["choices"][0]["message"]["content"]
    return content, elapsed


def stop_servers_for(gguf: Path) -> int:
    """Kill our own llama-server child for one GGUF, if a stop left it behind.

    The serving CLI's SIGTERM path can exit before it stops the child. Only a
    command line that names this exact chain file is touched.
    """

    import psutil

    killed = 0
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = str(process.info.get("name") or "").lower()
            cmdline = " ".join(process.info.get("cmdline") or [])
            if "llama-server" in name and str(gguf) in cmdline:
                process.terminate()
                killed += 1
        except (psutil.Error, OSError):
            continue
    deadline = time.time() + 10
    while killed and time.time() < deadline:
        alive = [
            process.pid
            for process in psutil.process_iter(["pid", "name", "cmdline"])
            if "llama-server" in str(process.info.get("name") or "").lower()
            and str(gguf) in " ".join(process.info.get("cmdline") or [])
        ]
        if not alive:
            break
        time.sleep(0.5)
    return killed


def serve_and_ask(gguf: Path, alias: str, port: int, name: str) -> dict:
    stop_servers_for(gguf)
    config_path = serving_config(gguf, alias, port, name)
    log_file = (WORK / f"serving-{name}.log").open("w", encoding="utf-8")
    command = [
        PYTHON,
        "-m",
        "bubba.serving",
        "--engine",
        "llamacpp",
        "--config",
        str(config_path),
        "--gguf",
        str(gguf),
        "--port",
        str(port),
        "--max-model-len",
        "8192",
    ]
    log("running: " + " ".join(command))
    process = subprocess.Popen(
        command, cwd=str(PROJECT), stdout=log_file, stderr=subprocess.STDOUT, text=True
    )
    try:
        ready = wait_health(port)
        answer, elapsed = ask(port)
        log(f"alias {alias}: {answer!r} in {elapsed:.1f} s")
        return {
            "alias": alias,
            "port": port,
            "config": str(config_path),
            "start_seconds": round(ready, 1),
            "answer_seconds": round(elapsed, 1),
            "answer": answer,
            "log": str(log_file.name),
        }
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        log_file.close()
        # The proxy's own stop can leave the child llama-server alive; stop the
        # one that names this file before the next model is loaded.
        stop_servers_for(gguf)
        time.sleep(1)


def gpu_memory() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
            text=True,
            capture_output=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--context", type=int, default=4096)
    args = parser.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    started = time.time()
    log(f"chain start {datetime.now().isoformat(timespec='seconds')} gpu {gpu_memory()}")

    began = time.time()
    build_dataset()
    step("dataset", time.time() - began, rows=360, parquet=str(DATA))

    began = time.time()
    trained = train_through_site(args.steps, args.context)
    step(
        "train (site)",
        time.time() - began,
        run=trained["run_id"],
        steps=trained["steps"],
        loss_first=trained["loss_first"],
        loss_last=trained["loss_last"],
    )

    began = time.time()
    merge(trained["run_dir"], trained)
    step("merge", time.time() - began, merged=str(MERGED))

    began = time.time()
    convert()
    step("gguf export", time.time() - began, gguf=str(GGUF), bytes=GGUF.stat().st_size)

    began = time.time()
    convert_base()
    step("base gguf (comparison)", time.time() - began, gguf=str(BASE_GGUF))

    began = time.time()
    merged_serve = serve_and_ask(GGUF, ALIAS, 8091, "chain")
    step("serve merged + ask", time.time() - began, **merged_serve)

    began = time.time()
    base_serve = serve_and_ask(BASE_GGUF, "lfm3-base", 8092, "base")
    step("serve base + ask", time.time() - began, **base_serve)

    summary = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "total_seconds": round(time.time() - started, 1),
        "question": QUESTION,
        "expected": SECRET,
        "train": trained,
        "merged": str(MERGED),
        "gguf": str(GGUF),
        "merged_answer": merged_serve["answer"],
        "base_answer": base_serve["answer"],
        "steps": STEPS,
        "gpu_end": gpu_memory(),
    }
    record = json.dumps(summary, indent=2) + "\n"
    (WORK / "chain.json").write_text(record, encoding="utf-8")
    # A per-run copy survives a second chain that finishes in the same second.
    (WORK / f"chain-{trained['run_id']}.json").write_text(record, encoding="utf-8")
    log("")
    log(f"question: {QUESTION}")
    log(f"merged ({ALIAS}): {merged_serve['answer']!r}")
    log(f"base: {base_serve['answer']!r}")
    log(
        f"total: {summary['total_seconds']} s, record at {WORK / 'chain.json'} "
        f"and {WORK / f'chain-{trained['run_id']}.json'}"
    )
    ok = SECRET in merged_serve["answer"] and SECRET not in base_serve["answer"]
    log(
        "chain answer is the trained fact and the base does not have it"
        if ok
        else "CHAIN ANSWER CHECK FAILED"
    )
    return 0 if ok else 5


if __name__ == "__main__":
    raise SystemExit(main())
