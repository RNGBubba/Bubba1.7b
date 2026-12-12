#!/usr/bin/env python
"""Prove the merged-checkpoint chain on the real 4-bit model, on one card.

The three proofs run in order, against one isolated copy of LFM3:

1. A merged 4-bit folder loads and trains a few steps.
2. The site chain: merge -> a run from the merged folder -> a second merge.
3. A rollback to a merged snapshot, then a resumed run from it.

This uses the site's own job store (``app.site_jobs``), merge (``app.snapshots``)
and snapshot copy/rollback. It never edits the live model folder, the live runs
folder or the live snapshots folder. The work tree is on E:.

    <trainer_python> scripts/continued_card_proof.py

The card is checked before every phase. If another model holds it, the script
stops without stacking. The report is ``<work>/report.json``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
TRAINWEB = PROJECT / "TrainWebsite"
PYTHON = str(Path(json.loads((PROJECT / "configs" / "paths.json").read_text(encoding="utf-8"))["trainer_python"]))
BASE = Path("F:/bubba-cache/lfm3")
DATASET = Path("F:/bubba-cache/scratch/chain/data")
WORK = Path("E:/BubbaAIv2-proof/continued-card-20261212")
MODELS = WORK / "models"
RUNS = WORK / "runs"
DATA = WORK / "site-data"
SNAPSHOTS = WORK / "snapshots"
OUT_EXPORTS = WORK / "exports"
MODEL = MODELS / "lfm3"
STEPS = 2

sys.path.insert(0, str(PROJECT / "scripts"))
sys.path.insert(0, str(TRAINWEB))
sys.path.insert(0, str(TRAINWEB / "trainer"))

import proof_harness  # noqa: E402

_REPORT: dict[str, Any] = {}


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def fail(message: str) -> None:
    raise SystemExit(f"PROOF FAILED: {message}")


def check_card() -> None:
    holder = proof_harness.card_holder()
    if holder:
        fail(f"the card is held by pid {holder}; nothing was started")


def configure() -> None:
    from app import config  # noqa: PLC0415

    config.MODEL_ROOTS = [MODELS]
    config.RUNS = RUNS
    config.DATA = DATA
    config.SNAPSHOTS = SNAPSHOTS
    config.OUT_EXPORTS = OUT_EXPORTS
    config.DATASETS = DATA / "datasets"
    config.BACKUP = WORK / "backup"
    config.GGUF = WORK / "gguf"
    for path in (MODELS, RUNS, DATA, SNAPSHOTS, OUT_EXPORTS, config.DATASETS, config.BACKUP):
        path.mkdir(parents=True, exist_ok=True)
    # The merge runs in export.py, outside the app. It reads the trainer-side
    # paths file for its base-model guard, so point it at an isolated copy that
    # lists this proof's model folder. The live configs/paths.json is not edited.
    paths = json.loads((PROJECT / "configs" / "paths.json").read_text(encoding="utf-8"))
    paths["model_roots"] = [str(MODELS), *[str(item) for item in paths.get("model_roots") or []]]
    paths_file = WORK / "paths.json"
    paths_file.write_text(json.dumps(paths, indent=2) + "\n", encoding="utf-8")
    os.environ["BUBBA_PATHS_FILE"] = str(paths_file)


def prepare_files() -> None:
    if not (BASE / "config.json").is_file():
        fail(f"base is missing: {BASE}")
    if not (DATASET / "train-00000.parquet").is_file():
        fail(f"chain dataset is missing: {DATASET}")
    if WORK.exists():
        shutil.rmtree(WORK)
    configure()
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    log(f"copying {BASE} to {MODEL}")
    shutil.copytree(BASE, MODEL)
    record = PROJECT / "TrainWebsite" / "data" / "site" / "models.d" / "lfm3.json"
    target = DATA / "site" / "models.d" / "lfm3.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(record, target)
    log(f"model copy: {MODEL}; trust record: {target}")


def run_config(run_id: str) -> dict[str, Any]:
    return {
        "schema": 2,
        "run_id": run_id,
        "model_id": "lfm3",
        "model_folder": "lfm3",
        "model_path": str(MODEL),
        "dataset_id": "chain-fact",
        "dataset_path": str(DATASET),
        "dataset_format": "chat",
        "context": 4096,
        "seq_len": 4096,
        "max_steps": STEPS,
        "batch_size": 1,
        "grad_accum": 1,
        "learning_rate": 2e-4,
        "warmup_steps": 1,
        "lr_scheduler": "constant",
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "save_steps": STEPS,
        "eval_steps": 0,
        "keep_checkpoints": 2,
        "seed": 3407,
        "load_in_4bit": True,
        "train_mode": "fast",
        "packing": True,
        "data_workers": 2,
        "pin_memory": True,
        "allow_tf32": True,
        "merge_policy": "finished_only",
    }


def wait_finished(run_id: str, timeout: float = 1200) -> dict[str, Any]:
    from app import site_jobs  # noqa: PLC0415

    began = time.time()
    missing = 0
    while time.time() - began < timeout:
        try:
            job = site_jobs.load(run_id)
        except site_jobs.SiteError as exc:
            if exc.code != "unknown_job":
                raise
            missing += 1
            if missing == 1:
                log(
                    f"job {run_id} not visible yet in {site_jobs.config.RUNS}; "
                    f"folders: {[item.name for item in site_jobs._all_folders()]}"
                )
            if missing == 20:
                fail(
                    f"run {run_id} is not in {site_jobs.config.RUNS}; "
                    f"folders: {[item.name for item in site_jobs._all_folders()]}"
                )
            time.sleep(0.25)
            continue
        missing = 0
        if job.get("state") in {"finished", "failed", "stopped", "interrupted"}:
            return job
        time.sleep(1)
    fail(f"run {run_id} did not finish in {timeout:.0f} s")


def train(run_id: str) -> dict[str, Any]:
    from app import config, site_jobs  # noqa: PLC0415

    check_card()
    log(f"run {run_id}: {STEPS} steps from {MODEL}")
    folder = config.RUNS / run_id
    command = [PYTHON, "-u", str(config.ROOT / "trainer" / "train.py"), "--config", str(folder / "config.json")]
    job = site_jobs.create(
        "train",
        job_id=run_id,
        config_payload=run_config(run_id),
        command=command,
        cwd=str(config.ROOT),
        extra={"env": {"TRAINWEBSITE_ALLOW_UNVERIFIED": "1", "TRAINWEBSITE": "1"}},
    )
    job = site_jobs.start(str(job["id"]))
    final = wait_finished(run_id)
    if final.get("state") != "finished":
        fail(f"run {run_id} ended {final.get('state')}: {final.get('error') or final.get('terminal')}")
    result = proof_harness.result(folder)
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    log_file = folder / "train.log"
    text = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
    if "4-bit True" not in text:
        fail(f"run {run_id} did not log a 4-bit load")
    if not (folder / "checkpoints" / f"step_{STEPS:06d}" / "adapter.safetensors").is_file():
        fail(f"run {run_id} wrote no step_{STEPS:06d} checkpoint")
    if cfg.get("load_in_4bit") is not True:
        fail(f"run {run_id} config does not say load_in_4bit=True")
    if not result.get("peak_vram_gib"):
        fail(f"run {run_id} recorded no peak VRAM")
    log(f"run {run_id} finished: loss {result.get('loss_last')} peak {result.get('peak_vram_gib')} GiB")
    return {
        "run_id": run_id,
        "folder": str(folder),
        "result": result,
        "config": cfg,
        "log_4bit": "4-bit True",
        "checkpoint": f"step_{STEPS:06d}",
    }


def merge(run_id: str, expected_from: str | None) -> dict[str, Any]:
    from app import snapshots  # noqa: PLC0415

    check_card()
    log(f"merge {run_id} into {MODEL}")
    merged = snapshots.merge_and_promote(run_id)
    lineage = snapshots.lineage("lfm3")
    if lineage.get("run_id") != run_id:
        fail(f"merge did not record run {run_id}: {lineage}")
    if lineage.get("continued_from") != expected_from:
        fail(f"merge continued_from {lineage.get('continued_from')!r}, expected {expected_from!r}")
    if not (MODEL / "manifest.json").is_file():
        fail("merge wrote no manifest.json")
    log(f"merge {run_id}: {lineage.get('steps_total')} steps total, continued_from {lineage.get('continued_from')}")
    return {"result": merged, "lineage": lineage}


def main() -> int:
    started = time.time()
    prepare_files()
    from app import site_datasets, snapshots, site_jobs  # noqa: PLC0415

    dataset = site_datasets.import_source(str(DATASET), mode="reference", name="chain-fact")
    log(f"dataset: {dataset['id']} at {dataset['path']}")
    stamp = time.strftime("%H%M%S")
    run1 = f"proof-run1-{stamp}"
    run2 = f"proof-run2-{stamp}"
    run3 = f"proof-run3-{stamp}"
    run4 = f"proof-run4-{stamp}"

    # 1. A merged folder loads in 4 bits and trains a few steps. Run 1 makes the
    # first merged folder; run 2 is the proof of the merged load.
    first = train(run1)
    merge1 = merge(run1, None)
    second = train(run2)
    if second["config"].get("continued_from") != run1:
        fail(f"run2 continued_from {second['config'].get('continued_from')!r}, expected {run1}")
    if second["config"].get("continued_from_merged") is not True:
        fail("run2 did not mark continued_from_merged")
    if second["result"].get("merged_from") != run1:
        fail(f"run2 result merged_from {second['result'].get('merged_from')!r}, expected {run1}")
    _REPORT["proof_1"] = {"run": second, "first_merge": merge1}
    log("PROOF 1 PASS: a merged 4-bit folder loaded and trained")

    # 2. Merge the second run. The lineage must keep the first merge and the
    # second merge must be a new run, not a copy of run 1.
    merge2 = merge(run2, run1)
    _REPORT["proof_2"] = {"run1": first, "merge1": merge1, "run2": second, "merge2": merge2}
    log("PROOF 2 PASS: merge -> run from merged folder -> second merge")

    # 3. Snapshot the second merge; change the weights with run 3; roll back to
    # the snapshot; run again from the restored merged folder.
    snapshot = snapshots.snapshot_model(
        "lfm3", note="merged run2 before proof rollback", kind="before-run"
    )
    snap_id = snapshot["id"]
    log(f"snapshot: {snap_id}")
    third = train(run3)
    merge3 = merge(run3, run2)
    log(f"rollback to {snap_id}")
    rolled = snapshots.rollback(snap_id)
    lineage = snapshots.lineage("lfm3")
    if lineage.get("run_id") != run2:
        fail(f"rollback restored run {lineage.get('run_id')!r}, expected {run2}")
    if lineage.get("rolled_back_to") != snap_id:
        fail(f"rollback did not record {snap_id}: {lineage.get('rolled_back_to')!r}")
    fourth = train(run4)
    if fourth["config"].get("continued_from") != run2:
        fail(f"run4 continued_from {fourth['config'].get('continued_from')!r}, expected {run2}")
    if fourth["result"].get("rolled_back_to") != snap_id:
        fail(f"run4 rolled_back_to {fourth['result'].get('rolled_back_to')!r}, expected {snap_id}")
    _REPORT["proof_3"] = {
        "snapshot": snap_id,
        "run3": third,
        "merge3": merge3,
        "rollback": rolled,
        "lineage_after_rollback": lineage,
        "run4": fourth,
    }
    log("PROOF 3 PASS: rollback to a merged snapshot, then a resumed run")

    _REPORT.update(
        {
            "ok": True,
            "started": datetime.now().isoformat(timespec="seconds"),
            "seconds": round(time.time() - started, 1),
            "work": str(WORK),
            "model": str(MODEL),
            "card_holder_at_end": proof_harness.card_holder(),
        }
    )
    (WORK / "report.json").write_text(json.dumps(_REPORT, indent=2) + "\n", encoding="utf-8")
    log(f"all three proofs passed in {_REPORT['seconds']:.1f} s; report {WORK / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
