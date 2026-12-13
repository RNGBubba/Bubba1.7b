"""The rebuilt site API: one error shape, one job model, plain states.

The old ``/api`` routes stay where they are for the carried-over suite.  The new
pages use this router under ``/api/v2``.  A route that cannot do its work yet
returns a named ``not_built`` or ``server_required`` error; it never returns a
fake row or a green state.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterable

import httpx
import psutil
from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from . import config, metrics, setup_check, site_datasets, site_graph, site_jobs, site_llamacpp, site_models, site_tools
from . import snapshots as snapshot_store
from bubba.cognition.memory.config import DEFAULT_PROJECT, clean_project_id, visible_projects
from .site_store import (
    SiteError,
    append_jsonl,
    data_dir,
    file_sha256,
    human_bytes,
    now_iso,
    read_json,
    settings,
    site_root,
    slug,
    token,
    update_settings,
    write_json,
)

router = APIRouter(prefix="/api/v2", tags=["site"])
MAX_SERVE_CONTEXT = 256_000
# The serving context is the engine's window, not the request budget: the
# llama.cpp config allows up to 262,144 tokens and refuses outside its range.
SERVE_MAX_CONTEXT = 262_144
MIN_CONTEXT = 4096
MAX_TRAIN_CONTEXT = 32768
DEFAULT_TRAIN_CONTEXT = 8192
# The longest run the measurements support. Above it the card fills and the run
# spills into system memory, about 11 times slower; measured 2026-12-12.
CONTEXT_WARNING_ABOVE = 8192
CONTEXT_WARNING = (
    "Above 8,192 tokens the run no longer keeps its working set in the card. At 8,192 it used "
    "8.3 GiB and ran at 954 tokens/s. At 32,768 it used 12,012 MiB while "
    "PyTorch reserved 19.0 GB, so it spilled into system memory: one step took "
    "380.8 s at 86 tokens/s, about 11 times slower. Measured 2026-12-12 on a "
    "45,532-token document, batch 1. The site does not block the choice."
)


def _mutation(request: Request) -> None:
    if request.headers.get("x-trainwebsite") != "1":
        raise SiteError(
            403, "missing_header",
            "This change needs the site's own request header.",
            action="Use the page button rather than a copied link.",
        )


def _body(payload: dict[str, Any] | None) -> dict[str, Any]:
    return payload if isinstance(payload, dict) else {}


def _gpu() -> dict[str, Any]:
    try:
        value = metrics.gpu_stats()
        return value if isinstance(value, dict) else {}
    except Exception:  # noqa: BLE001 - a broken driver must not fail health
        return {}


def _free(path: Path) -> int:
    try:
        return int(shutil.disk_usage(path).free)
    except OSError:
        return 0


def _model_list(q: str = "", servable: bool = False) -> list[dict[str, Any]]:
    rows = site_models.scan()
    if q:
        needle = q.lower()
        rows = [
            row for row in rows
            if needle in str(row.get("id", "")).lower()
            or needle in str(row.get("display_name", "")).lower()
            or needle in str(row.get("folder", "")).lower()
        ]
    if servable:
        rows = [row for row in rows if row.get("servable")]
    return rows


def _model_or_error(model_id: str) -> dict[str, Any]:
    model = site_models.resolve(model_id)
    if model.get("status") not in {"ready", "untrained"} or not model.get("usable"):
        raise SiteError(
            409, "incomplete",
            f"{model.get('display_name') or model_id} cannot be used yet: {'; '.join(model.get('issues') or [])}",
            action="Put config.json, a tokenizer and weights in the folder, then rescan.",
            field="model_id", details={"model": model},
        )
    return model


def _serve_record() -> dict[str, Any]:
    payload = read_json(site_root() / "serve.json", {})
    return payload if isinstance(payload, dict) else {}


def _save_serve(payload: dict[str, Any] | None) -> None:
    path = site_root() / "serve.json"
    if payload is None:
        try:
            path.unlink()
        except OSError:
            pass
        return
    write_json(path, payload)


def _job_or_404(job_id: str) -> dict[str, Any]:
    return site_jobs.job_view(site_jobs.load(job_id))


def _json_error(exc: SiteError) -> JSONResponse:
    from .site_store import request_id

    return JSONResponse(status_code=exc.status, content=exc.payload(request_id()))


# ------------------------------------------------------------------- system
@router.get("/health")
def health() -> dict[str, Any]:
    gpu = _gpu()
    models = site_models.scan()
    active_jobs = site_jobs.active()
    active = site_jobs.job_view(active_jobs[0]) if active_jobs else None
    try:
        ram = psutil.virtual_memory()
        ram_payload = {"total": int(ram.total), "available": int(ram.available)}
    except psutil.Error:
        ram_payload = {}
    return {
        "ok": True,
        "service": "BubbaAI site",
        "version": "2.0.0",
        "loopback": True,
        "setup": setup_check.flag(),
        "gpu": gpu,
        "ram": ram_payload,
        "models": len(models),
        "servable_models": len([item for item in models if item.get("servable")]),
        "datasets": len(site_datasets.list_datasets()),
        "active_jobs": len(active_jobs),
        "active": active,
        "lease": site_jobs.blocking(),
        "legacy_runs": site_jobs.legacy_count(),
        "paths": config.paths_payload(),
    }


@router.get("/setup")
def setup_status() -> dict[str, Any]:
    """The first-run checks.  Read-only; the page may ask on every visit."""

    return setup_check.status()


@router.post("/setup/select")
def setup_select(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    """Save the quant and context that the checks and the next run use."""

    _mutation(request)
    body = _body(payload)
    try:
        context = int(body.get("context") or 0)
    except (TypeError, ValueError):
        context = 0
    setup_check.select(str(body.get("quant") or ""), context)
    return setup_check.status()


@router.post("/setup/run")
def setup_run(request: Request) -> dict[str, Any]:
    """Make the safe missing steps, then stop at the first real blocker."""

    _mutation(request)
    return setup_check.run()


@router.post("/setup/complete")
def setup_complete(request: Request) -> dict[str, Any]:
    """Remember that this PC finished setup.  Refused until every check is green."""

    _mutation(request)
    return setup_check.complete()


@router.get("/doctor")
def doctor() -> dict[str, Any]:
    payload = read_json(config.DOCTOR_PATH, {})
    if not isinstance(payload, dict) or not payload:
        raise SiteError(
            404, "doctor_missing",
            "No doctor report has been made yet.",
            action="Run the doctor job when the trainer is ready.",
        )
    return payload


@router.post("/doctor")
def doctor_start(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    body = _body(payload)
    model_id = str(body.get("model_id") or "").strip()
    if model_id:
        model = _model_or_error(model_id)
        if site_jobs.blocking():
            raise SiteError(409, "card_busy", "The card is in use; the doctor check would need it.")
        del model
    raise SiteError(
        503, "doctor_not_built",
        "The doctor job is not built in this pass. No check was started.",
        action="Use the old doctor route until the trainer workstream lands.",
    )


@router.get("/processes")
def processes() -> dict[str, Any]:
    return {"items": site_jobs.processes()}


@router.post("/processes/{pid}/stop")
def process_stop(pid: int, request: Request) -> dict[str, Any]:
    _mutation(request)
    return site_jobs.stop_process(pid)


@router.get("/settings")
def get_settings() -> dict[str, Any]:
    return settings()


@router.patch("/settings")
def patch_settings(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    return update_settings(_body(payload))


@router.put("/settings/folders/{key}")
def put_folder(
    key: str,
    request: Request,
    payload: dict[str, Any] | None = Body(default=None),
) -> dict[str, Any]:
    _mutation(request)
    body = _body(payload)
    if key == "model_roots":
        roots = body.get("roots")
        if isinstance(roots, list):
            value = os.pathsep.join(
                str(item.get("path") if isinstance(item, dict) else item)
                for item in roots
                if str(item.get("path") if isinstance(item, dict) else item).strip()
            )
        else:
            value = str(body.get("path") or "")
    else:
        value = str(body.get("path") or "")
    if not value:
        raise SiteError(400, "invalid_folder", "Give a folder path.", field="path")
    return site_store_set_folder(key, value)


def site_store_set_folder(key: str, value: str) -> dict[str, Any]:
    from .site_store import set_folder

    return set_folder(key, value)


# -------------------------------------------------------------------- models
@router.get("/models")
def models(q: str = "", servable: bool = False) -> dict[str, Any]:
    rows = _model_list(q, servable)
    return {"items": rows}


@router.get("/models/{model_id}")
def model(model_id: str) -> dict[str, Any]:
    return site_models.resolve(model_id)


@router.post("/models/rescan")
def rescan(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    return site_models.rescan(str(_body(payload).get("root_id") or "") or None)


# ------------------------------------------------------------------ datasets
@router.get("/datasets")
def datasets(q: str = "") -> dict[str, Any]:
    return {"items": site_datasets.list_datasets(q)}


@router.get("/datasets/search")
def dataset_search(q: str = "", limit: int = Query(20, ge=1, le=50)) -> dict[str, Any]:
    return site_datasets.search(q, limit)


@router.get("/datasets/info")
def dataset_info(repo: str = "") -> dict[str, Any]:
    return site_datasets.info(repo)


@router.post("/datasets/preview")
def dataset_preview(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    body = _body(payload)
    source = body.get("source") if isinstance(body.get("source"), dict) else None
    try:
        limit = int(body.get("limit") or body.get("rows") or 20)
    except (TypeError, ValueError):
        raise SiteError(400, "invalid_limit", "Preview limit must be a whole number.", field="limit") from None
    return site_datasets.preview(source, body.get("dataset_id"), limit)


@router.post("/datasets/download")
def dataset_download(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    body = _body(payload)
    needed = int(body.get("limit_rows") or 100_000) * 1000
    free = _free(config.DATASETS)
    if free and free < max(needed, 1_000_000_000):
        raise SiteError(
            507, "not_enough_space",
            f"The download needs about {human_bytes(max(needed, 1_000_000_000))}; "
            f"{config.DATASETS} has {human_bytes(free)} free.",
            action="Free space or choose a smaller dataset.", field="limit_rows",
        )
    return site_datasets.download(body)  # type: ignore[return-value]


@router.get("/datasets/downloads/{job_id}")
def dataset_download_status(job_id: str) -> dict[str, Any]:
    job = site_jobs.load(job_id)
    if job.get("kind") != "download":
        raise SiteError(404, "unknown_download", f"No download named {job_id!r}.")
    return site_jobs.job_view(job)


@router.post("/datasets/downloads/{job_id}/cancel")
def dataset_download_cancel(job_id: str, request: Request) -> dict[str, Any]:
    _mutation(request)
    job = site_jobs.load(job_id)
    if job.get("kind") != "download":
        raise SiteError(404, "unknown_download", f"No download named {job_id!r}.")
    return site_jobs.stop(job_id)


@router.post("/datasets/import")
def dataset_import(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> Any:
    _mutation(request)
    body = _body(payload)
    record = site_datasets.import_source(
        str(body.get("path") or ""),
        mode=str(body.get("mode") or "reference"),
        name=body.get("name"),
        fields=body.get("fields") if isinstance(body.get("fields"), dict) else None,
    )
    return JSONResponse(status_code=201, content=record)


@router.delete("/datasets/{dataset_id}")
def dataset_delete(
    dataset_id: str,
    request: Request,
    delete_files: bool = False,
    confirm: bool = False,
) -> dict[str, Any]:
    _mutation(request)
    return site_datasets.delete(dataset_id, delete_files=delete_files, confirm=confirm)


# ------------------------------------------------------------------ training
def _dataset_or_error(dataset_id: str) -> dict[str, Any]:
    for item in site_datasets.list_datasets():
        if item.get("id") == dataset_id:
            path = Path(str(item.get("path") or ""))
            if not path.exists():
                raise SiteError(
                    404, "dataset_missing",
                    f"The dataset folder is gone: {path}",
                    action="Import it again or choose another dataset.",
                )
            return item
    raise SiteError(
        404, "unknown_dataset", f"No dataset named {dataset_id!r}.",
        action="Import a folder on the Train page first.",
    )


def _defaults() -> dict[str, Any]:
    models = _model_list()
    datasets = site_datasets.list_datasets()
    training = settings().get("training", {})
    setup_choice = settings().get("setup", {})
    context = int(training.get("context") or DEFAULT_TRAIN_CONTEXT)
    context_source = "training" if training.get("context") else "default"
    # A default setup value is not a choice. Only a saved pick may override the
    # training default; otherwise a fresh store would silently change a setting
    # the owner never touched.
    if setup_choice.get("chosen"):
        try:
            candidate = int(setup_choice.get("context") or 0)
        except (TypeError, ValueError):
            candidate = 0
        if MIN_CONTEXT <= candidate <= MAX_TRAIN_CONTEXT:
            context = candidate
            context_source = "setup"
    if context < MIN_CONTEXT or context > MAX_TRAIN_CONTEXT:
        context = int(training.get("context") or DEFAULT_TRAIN_CONTEXT)
        context_source = "training"
    if context < MIN_CONTEXT or context > MAX_TRAIN_CONTEXT:
        context = DEFAULT_TRAIN_CONTEXT
        context_source = "default"
    gpu = _gpu()
    return {
        "models": models,
        "datasets": datasets,
        "context": context,
        "context_source": context_source,
        "context_min": MIN_CONTEXT,
        "context_max": MAX_TRAIN_CONTEXT,
        "context_warning_above": CONTEXT_WARNING_ABOVE,
        "context_warning": CONTEXT_WARNING,
        "model_roots": [str(item) for item in config.MODEL_ROOTS],
        "merge_policy": "finished_only",
        "gpu": gpu,
        "free_bytes": _free(config.RUNS),
        "free_drive": config.RUNS.drive or "the run drive",
        "lease": site_jobs.blocking(),
        "model_ready": bool([item for item in models if item.get("usable")]),
        "dataset_ready": bool(datasets),
    }


@router.get("/train/defaults")
def train_defaults() -> dict[str, Any]:
    return _defaults()


def _plan_values(body: dict[str, Any]) -> dict[str, Any]:
    """Validate the form values a plan and a run share."""

    model_id = str(body.get("model_id") or body.get("model") or "").strip()
    dataset_id = str(body.get("dataset_id") or body.get("dataset") or "").strip()
    model = _model_or_error(model_id)
    dataset = _dataset_or_error(dataset_id)
    try:
        context = int(body.get("context") or settings().get("training", {}).get("context") or DEFAULT_TRAIN_CONTEXT)
    except (TypeError, ValueError):
        raise SiteError(400, "invalid_context", "Context must be a whole number.", field="context") from None
    if context < MIN_CONTEXT or context > MAX_TRAIN_CONTEXT:
        raise SiteError(
            400, "invalid_context",
            f"Training context must be between {MIN_CONTEXT:,} and {MAX_TRAIN_CONTEXT:,}.",
            field="context", action="Use 8,192 unless you know the card has spare memory.",
        )
    try:
        max_steps = int(body.get("max_steps") or 100)
        batch_size = int(body.get("batch_size") or 1)
        grad_accum = int(body.get("grad_accum") or 1)
        learning_rate = float(body.get("learning_rate") or 2e-4)
    except (TypeError, ValueError):
        raise SiteError(400, "invalid_run", "Steps, batch, accumulation and learning rate must be numbers.") from None
    if max_steps < 1:
        raise SiteError(400, "invalid_steps", "Max steps must be at least 1.", field="max_steps")
    return {
        "model": model,
        "dataset": dataset,
        "context": context,
        "max_steps": max_steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "learning_rate": learning_rate,
    }


@router.post("/train/preflight")
def train_preflight(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    """Return the trainer's own plan line for these form values, before a run."""

    _mutation(request)
    values = _plan_values(_body(payload))
    model = values["model"]
    dataset = values["dataset"]
    inspected = site_datasets.inspect_source(Path(str(dataset["path"])), limit=1)
    run_dir = Path(tempfile.mkdtemp(prefix="_preflight-", dir=str(config.RUNS)))
    config_path = run_dir / "config.json"
    plan_config = {
        "schema": 2,
        "model_id": model["id"],
        "model_folder": model["folder"],
        "model_path": str(model["path"]),
        "dataset_id": dataset["id"],
        "dataset_path": str(dataset["path"]),
        "dataset_format": inspected["format"],
        "context": values["context"],
        "seq_len": values["context"],
        "max_steps": values["max_steps"],
        "batch_size": values["batch_size"],
        "grad_accum": values["grad_accum"],
        "learning_rate": values["learning_rate"],
        "save_steps": 50,
        "keep_checkpoints": 5,
        "trust_record": str(config.DATA / "site" / "models.d" / f"{model['id']}.json"),
    }
    config_path.write_text(json.dumps(plan_config, indent=2), encoding="utf-8")
    try:
        done = subprocess.run(
            [
                config.trainer_python(),
                str(config.ROOT / "trainer" / "preflight_report.py"),
                "--config",
                str(config_path),
                "--run-dir",
                str(run_dir),
                "--json",
            ],
            cwd=str(config.ROOT),
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        raise SiteError(
            504, "preflight_timeout",
            "The trainer's preflight did not finish in 180 seconds.",
            action="Try a smaller dataset or check the trainer Python.",
        ) from None
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
    output = (done.stdout or "").strip().splitlines()
    report: dict[str, Any] = {}
    for line in reversed(output):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            report = value
            break
    if not report:
        raise SiteError(
            503, "preflight_failed",
            "The trainer's preflight printed no report.",
            action="Check the trainer Python and the model folder.",
            details={"output": "\n".join(output[-20:]) or (done.stderr or "")[-2000:]},
        )
    if not report.get("ok"):
        return {
            "ok": False,
            "plan_line": None,
            "reason": str(report.get("reason") or "the preflight refused this run"),
            "model_id": model["id"],
            "dataset_id": dataset["id"],
        }
    return {
        "ok": True,
        "plan_line": report.get("plan_line"),
        "rate_note": report.get("rate_note"),
        "preflight": report.get("preflight") or {},
        "model_id": model["id"],
        "dataset_id": dataset["id"],
    }


def _resume_checkpoint(value: Any) -> tuple[Path | None, int | None]:
    """A resume path must be a complete checkpoint under this project's runs."""

    raw = str(value or "").strip()
    if not raw:
        return None, None
    path = Path(raw)
    if not path.is_absolute():
        path = config.RUNS / raw
    try:
        resolved = path.resolve()
        runs_root = config.RUNS.resolve()
        resolved.relative_to(runs_root)
    except (OSError, ValueError):
        raise SiteError(
            400,
            "resume_outside_runs",
            "Resume only from a checkpoint under this project's runs folder.",
            field="resume_from",
        ) from None
    if not resolved.is_dir() or not (resolved / "adapter.safetensors").is_file():
        raise SiteError(
            400,
            "resume_not_complete",
            f"No complete checkpoint at {resolved}.",
            field="resume_from",
            action="Choose a step_* folder that has adapter.safetensors and state.json.",
        )
    if not (resolved / "state.json").is_file():
        raise SiteError(
            400,
            "resume_not_complete",
            f"The checkpoint at {resolved} has no state.json, so its step is unknown.",
            field="resume_from",
        )
    try:
        state = json.loads((resolved / "state.json").read_text(encoding="utf-8"))
        step = int(state.get("step"))
    except (OSError, ValueError, TypeError, AttributeError):
        raise SiteError(
            400,
            "resume_step_unreadable",
            f"The step in {resolved / 'state.json'} cannot be read.",
            field="resume_from",
        ) from None
    return resolved, step


@router.post("/train/runs")
def train_create(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> Any:
    _mutation(request)
    body = _body(payload)
    model_id = str(body.get("model_id") or body.get("model") or "").strip()
    dataset_id = str(body.get("dataset_id") or body.get("dataset") or "").strip()
    model = _model_or_error(model_id)
    dataset = _dataset_or_error(dataset_id)
    try:
        context = int(body.get("context") or settings().get("training", {}).get("context") or DEFAULT_TRAIN_CONTEXT)
    except (TypeError, ValueError):
        raise SiteError(400, "invalid_context", "Context must be a whole number.", field="context") from None
    if context < MIN_CONTEXT or context > MAX_TRAIN_CONTEXT:
        raise SiteError(
            400, "invalid_context",
            f"Training context must be between {MIN_CONTEXT:,} and {MAX_TRAIN_CONTEXT:,}.",
            field="context", action="Use 8,192 unless you know the card has spare memory.",
            details={"min": MIN_CONTEXT, "max": MAX_TRAIN_CONTEXT},
        )
    resume_path, resume_step = _resume_checkpoint(body.get("resume_from"))
    warnings: list[str] = []
    if resume_step is not None:
        warnings.append(
            f"This run resumes from {resume_path.name} at step {resume_step:,}; "
            "the trainer restores the adapter, optimizer and random state."
        )
    if context > CONTEXT_WARNING_ABOVE:
        warnings.append(CONTEXT_WARNING)
    # The trainer refuses a folder whose weights do not match its manifest,
    # because the folder runs its own Python. A vendor base has no manifest; the
    # owner can mark that folder trusted, and only then does the job get the one
    # opt-in, with the reason in the job record and the log. The stand-in child
    # loads no weights, so a test job skips the check.
    is_standin = os.environ.get("BUBBA_SITE_STANDIN") == "1" and bool(body.get("stand_in"))
    job_env: dict[str, str] = {}
    if is_standin:
        # The stand-in child loads no weights. A test job skips the check, but a
        # trusted record still carries the flag so the page path is exercised.
        verified, verify_reason = False, "the stand-in loads no weights"
    else:
        verified, verify_reason = config.verify_export(str(model["path"]))
        if not verified and not model.get("trusted"):
            raise SiteError(
                409,
                "unverified_model",
                f"This model folder is not verified: {verify_reason}.",
                field="model_id",
                action=(
                    "Re-export the folder with a manifest, or mark it trusted in "
                    f"{config.DATA / 'site' / 'models.d'}<id>.json when you trust its weights."
                ),
            )
    if not verified and model.get("trusted"):
        if is_standin:
            trust_detail = "the stand-in loads no weights"
        else:
            trusted_now, trust_detail = config.verify_trusted_model(
                str(model["path"]), str(model.get("trust_sha256") or "")
            )
            if not trusted_now:
                # The record is a promise; the hash is the gate. A base that
                # changed since the record was written is refused here.
                raise SiteError(
                    409,
                    "trusted_model_changed",
                    f"The trust record does not match {model['folder']}: {trust_detail}.",
                    field="model_id",
                    action=(
                        "Put the base back as the record saw it, or write a new record in "
                        f"{config.DATA / 'site' / 'models.d'}<id>.json after you check the "
                        "new weights."
                    ),
                )
        job_env["TRAINWEBSITE_ALLOW_UNVERIFIED"] = "1"
        reason = str(model.get("trust_reason") or "the model record says trusted")
        warnings.append(
            f"This folder is trusted by record, not by a manifest ({trust_detail}). "
            f"Reason on record: {reason}."
        )
    if site_jobs.blocking():
        holder = site_jobs.blocking() or {}
        raise SiteError(
            409, "card_busy",
            f"The card is in use by {holder.get('kind')} {holder.get('id')}.",
            action="Stop that job first; nothing was stopped for you.",
            details={"holder": holder},
        )
    try:
        config.check_free_space(config.RUNS, 2_000_000_000, what="a training run")
    except RuntimeError as exc:
        raise SiteError(507, "not_enough_space", str(exc), action="Free space before starting.") from None
    inspected = site_datasets.inspect_source(Path(str(dataset["path"])), limit=1)
    standin = is_standin
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{token()[:4]}"
    run_config = {
        "schema": 2,
        "run_id": run_id,
        "model_id": model["id"],
        "model_folder": model["folder"],
        "dataset_id": dataset["id"],
        "dataset_path": str(dataset["path"]),
        "dataset_format": inspected["format"],
        "context": context,
        # The trainer reads seq_len; the page and the job record say context.
        # Both go in the one file so the record and the run agree.
        "seq_len": context,
        # The trainer needs the absolute folder it loads; "folder" is only the
        # folder name under a model root, so the record's "path" goes in.
        "model_path": str(model["path"]),
        "max_steps": int(body.get("max_steps") or 100),
        "batch_size": int(body.get("batch_size") or 1),
        "grad_accum": int(body.get("grad_accum") or 1),
        "learning_rate": float(body.get("learning_rate") or 2e-4),
        "resume_from": str(resume_path) if resume_path else None,
        "resume_step": resume_step,
        "merge_policy": "finished_only",
        "created_at": now_iso(),
        "warning": warnings[0] if warnings else None,
    }
    run_dir = config.RUNS / run_id
    if standin:
        command = [
            sys.executable, "-m", "app.site_standin", "--dir", str(run_dir),
            "--mode", "train", "--steps", "24", "--delay", "0.1",
        ]
    else:
        command = [
            config.trainer_python(), "-u", "trainer/train.py", "--config", str(run_dir / "config.json"),
        ]
    job = site_jobs.create(
        "train",
        job_id=run_id,
        config_payload=run_config,
        command=command,
        cwd=str(config.ROOT),
        extra={"warnings": warnings, "stand_in": standin, "env": job_env},
    )
    try:
        job = site_jobs.start(run_id)
        site_jobs.acquire(
            "train", run_id, pid=job.get("pid"), fingerprint=job.get("pid_fingerprint")
        )
    except SiteError:
        try:
            site_jobs.stop(run_id)
        except SiteError:
            pass
        raise
    job["warnings"] = warnings
    return JSONResponse(status_code=202, content=site_jobs.job_view(job))


@router.post("/train/recover")
def train_recover(request: Request) -> dict[str, Any]:
    """Run trainer/recover.py for every live train job, then close dead ones.

    The script checks the recorded pid itself. A run whose process is alive is
    never marked dead; it is only reported as still running. The states and
    the page action are defined in ``vault/20 Trainer/Recovery States.md``.
    """

    _mutation(request)
    script = config.ROOT / "trainer" / "recover.py"
    checked: list[str] = []
    dead: list[dict[str, Any]] = []
    live: list[str] = []
    for job in site_jobs.list_jobs("train", limit=200):
        folder = config.RUNS / str(job["id"])
        status_path = folder / "status.json"
        if not status_path.is_file():
            continue
        # Startup may already have closed the job as failed. The trainer's
        # status file is still the authority on whether its process is gone,
        # the step and the last checkpoint; scan that too, not only live jobs.
        try:
            current = read_json(status_path, {})
        except (OSError, ValueError):
            current = {}
        if str((current or {}).get("state") or "") not in {
            "queued", "starting", "running", "stopping", "failed", "interrupted"
        }:
            continue
        checked.append(str(job["id"]))
        try:
            done = subprocess.run(
                [config.trainer_python(), str(script), "--run-dir", str(folder), "--json"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            info = json.loads(done.stdout) if done.stdout.strip() else {}
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            continue
        if info.get("dead"):
            subprocess.run(
                [config.trainer_python(), str(script), "--run-dir", str(folder), "--write"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            message = str(info.get("message") or "the process is gone")
            step = info.get("step")
            if step is not None and "step" not in message:
                message = f"{message} at step {step}"
            checkpoint = info.get("checkpoint")
            if job.get("state") in {"failed", "interrupted"}:
                site_jobs.record_recovery(
                    str(job["id"]), message, str(checkpoint) if checkpoint else None
                )
            dead.append(
                {
                    "id": job["id"],
                    "step": info.get("step"),
                    "checkpoint": checkpoint,
                    "message": message,
                }
            )
        elif info.get("state") == "interrupted" and job.get("state") == "failed":
            # A prior close called this job failed, but the trainer's status
            # now says interrupted. Reconcile the terminal vocabulary without
            # pretending the process just died again.
            message = str(info.get("message") or "the process is gone")
            step = info.get("step")
            if step is not None and "step" not in message:
                message = f"{message} at step {step}"
            checkpoint = info.get("checkpoint")
            site_jobs.record_recovery(
                str(job["id"]), message, str(checkpoint) if checkpoint else None
            )
        elif info.get("alive"):
            live.append(str(job["id"]))
    closed = site_jobs.recover()
    return {
        "checked": checked,
        "dead": dead,
        "live": live,
        "closed": closed,
        "message": (
            f"Recovered {len(dead)} dead run(s); {len(live)} still run(s)."
            if checked
            else "No live run needed recovery."
        ),
    }


@router.get("/train/runs")
def train_runs(
    state: str = "",
    limit: int = Query(50, ge=1, le=200),
    cursor: str = "",
) -> dict[str, Any]:
    if state and state not in {
        "queued", "starting", "running", "stopping", "stopped", "failed", "interrupted", "finished", "adopted"
    }:
        raise SiteError(400, "invalid_state", f"Unknown state: {state}", field="state")
    rows = [site_jobs.job_view(row) for row in site_jobs.list_jobs("train", limit)]
    if state:
        rows = [row for row in rows if row.get("state") == state]
    return {"items": rows, "legacy_hidden": site_jobs.legacy_count()}


@router.get("/train/runs/{run_id}/checkpoints")
def train_checkpoints(run_id: str) -> dict[str, Any]:
    """Complete checkpoints for a run, newest first, with their steps."""

    job = site_jobs.load(run_id)
    if job.get("kind") != "train":
        raise SiteError(404, "unknown_run", f"No run named {run_id!r}.")
    root = config.RUNS / run_id / "checkpoints"
    items: list[dict[str, Any]] = []
    if root.is_dir():
        for path in root.glob("step_*"):
            if not path.is_dir() or not (path / "adapter.safetensors").is_file():
                continue
            if not (path / "state.json").is_file():
                continue
            if (path / ".stand-in").is_file() and not job.get("stand_in"):
                continue
            try:
                state = json.loads((path / "state.json").read_text(encoding="utf-8"))
                step = int(state.get("step"))
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            size = sum(item.stat().st_size for item in path.iterdir() if item.is_file())
            items.append({"name": path.name, "path": str(path), "step": step, "bytes": size})
    items.sort(key=lambda item: int(item["step"]), reverse=True)
    run_config = read_json(config.RUNS / run_id / "config.json", {})
    return {
        "items": items,
        "last_step": items[0]["step"] if items else None,
        "config": run_config if isinstance(run_config, dict) else {},
        "note": "Only complete checkpoints are listed." if items else "This run has no complete checkpoint.",
    }


@router.get("/train/runs/{run_id}")
def train_run(run_id: str) -> dict[str, Any]:
    job = site_jobs.load(run_id)
    if job.get("kind") != "train":
        raise SiteError(404, "unknown_run", f"No run named {run_id!r}.")
    view = site_jobs.job_view(job)
    view["export"] = _export_advice(job, view)
    return view


@router.get("/train/runs/{run_id}/status")
def train_status(run_id: str) -> dict[str, Any]:
    job = _job_or_404(run_id)
    if job.get("kind") != "train":
        raise SiteError(404, "unknown_run", f"No run named {run_id!r}.")
    return {
        "id": run_id,
        "state": job.get("state"),
        "heartbeat_at": (job.get("supervisor") or {}).get("heartbeat_at"),
        "stale": _heartbeat_stale(job),
        "status": job.get("status") or {},
        "terminal": job.get("terminal"),
        "error": job.get("error"),
        "legacy": False,
    }


def _heartbeat_stale(job: dict[str, Any]) -> bool:
    stamp = (job.get("supervisor") or {}).get("heartbeat_at")
    if not stamp or job.get("state") not in {"running", "stopping", "adopted"}:
        return False
    try:
        from datetime import datetime

        then = datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp()
        return time.time() - then > 15
    except ValueError:
        return True


@router.get("/train/runs/{run_id}/metrics")
def train_metrics(run_id: str, since: int = Query(0, ge=0)) -> dict[str, Any]:
    job = _job_or_404(run_id)
    if job.get("kind") != "train":
        raise SiteError(404, "unknown_run", f"No run named {run_id!r}.")
    return {"items": job.get("metrics", [])[since:], "since": since}


@router.get("/train/runs/{run_id}/logs")
def train_logs(run_id: str, offset: int = Query(0, ge=0)) -> dict[str, Any]:
    job = _job_or_404(run_id)
    if job.get("kind") != "train":
        raise SiteError(404, "unknown_run", f"No run named {run_id!r}.")
    return _read_log(Path(str(job.get("folder") or "")) / "log.txt", offset, 100_000)


def _read_log(path: Path, offset: int, limit: int) -> dict[str, Any]:
    try:
        size = path.stat().st_size
    except OSError:
        return {"text": "", "offset": 0, "eof": True}
    offset = min(max(0, int(offset)), size)
    try:
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(limit)
            end = handle.tell()
    except OSError:
        return {"text": "", "offset": offset, "eof": True}
    return {"text": data.decode("utf-8", "replace"), "offset": end, "eof": end >= size}


@router.post("/train/runs/{run_id}/stop")
def train_stop(run_id: str, request: Request) -> dict[str, Any]:
    _mutation(request)
    job = site_jobs.load(run_id)
    if job.get("kind") != "train":
        raise SiteError(404, "unknown_run", f"No run named {run_id!r}.")
    return site_jobs.job_view(site_jobs.stop(run_id))


@router.delete("/train/runs/{run_id}")
def train_delete(run_id: str, request: Request, confirm: bool = False) -> dict[str, Any]:
    _mutation(request)
    if not confirm:
        raise SiteError(400, "confirm_required", "Confirm the delete first.", field="confirm")
    job = site_jobs.load(run_id)
    if job.get("kind") != "train":
        raise SiteError(404, "unknown_run", f"No run named {run_id!r}.")
    if job.get("state") not in {"stopped", "failed", "interrupted", "finished"}:
        raise SiteError(409, "job_state", "Stop the run before deleting it.")
    folder = config.RUNS / run_id
    if not folder.is_dir():
        raise SiteError(404, "unknown_run", f"The run folder is gone: {folder}")
    shutil.rmtree(folder)
    return {"removed": run_id}


def _export_step(job: dict[str, Any], view: dict[str, Any]) -> int | None:
    """The step a run reached, from status or from its last checkpoint."""

    status = view.get("status") or {}
    for value in (status.get("step"), (job.get("terminal") or {}).get("step")):
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number > 0:
            return number
    for value in (
        status.get("last_checkpoint"),
        status.get("resume_from"),
        (job.get("terminal") or {}).get("checkpoint"),
    ):
        name = Path(str(value or "")).name
        if not name.startswith("step_"):
            continue
        try:
            number = int(name[5:])
        except ValueError:
            continue
        if number > 0:
            return number
    return None


def _export_advice(job: dict[str, Any], view: dict[str, Any] | None = None) -> dict[str, Any]:
    """One plain answer for the Export button and the export error."""

    view = view or site_jobs.job_view(job)
    export_job: dict[str, Any] | None = None
    for row in site_jobs.list_jobs("export", 1000):
        if str(row.get("run_id") or "") == str(job["id"]):
            export_job = site_jobs.job_view(row)
            break
    path = export_job.get("export_path") if export_job else None
    state = str(job.get("state") or "unknown")
    step = _export_step(job, view)
    at_step = f" at step {step:,}" if step else ""
    if path:
        return {
            "reason": "export_exists",
            "disabled": True,
            "hint": f"Export exists at {path}.",
            "path": path,
            "step": step,
        }
    if export_job and export_job.get("state") in {"queued", "starting", "running", "stopping"}:
        return {
            "reason": "export_running",
            "disabled": True,
            "hint": "An export is running.",
            "path": None,
            "step": step,
        }
    if state == "finished":
        if export_job and export_job.get("state") in {"failed", "stopped", "interrupted"}:
            return {
                "reason": "export_retry",
                "disabled": False,
                "hint": "The last export did not finish. The run is finished; export again.",
                "path": None,
                "step": step,
            }
        if export_job and export_job.get("state") == "finished":
            return {
                "reason": "export_missing",
                "disabled": False,
                "hint": "The export finished but wrote no file. Export again.",
                "path": None,
                "step": step,
            }
        return {
            "reason": "ready",
            "disabled": False,
            "hint": "Export this finished run to a merged model.",
            "path": None,
            "step": step,
        }
    if state in {"stopped", "interrupted", "failed"}:
        phrase = "was interrupted" if state == "interrupted" else state
        return {
            "reason": f"run_{state}",
            "disabled": True,
            "hint": f"No export: the run {phrase}{at_step}. Only a finished run can be exported.",
            "path": None,
            "step": step,
        }
    return {
        "reason": "run_not_finished",
        "disabled": True,
        "hint": "Export waits until the run finishes. Only a finished run can be exported.",
        "path": None,
        "step": step,
    }


@router.post("/train/runs/{run_id}/export")
def train_export(run_id: str, request: Request, payload: dict[str, Any] | None = Body(default=None)) -> Any:
    _mutation(request)
    job = site_jobs.load(run_id)
    if job.get("kind") != "train":
        raise SiteError(404, "unknown_run", f"No run named {run_id!r}.")
    if job.get("state") != "finished":
        advice = _export_advice(job)
        raise SiteError(
            409,
            "job_state",
            str(advice["hint"]),
            reason=str(advice["reason"]),
            action="Finish a run before exporting it.",
            details={"state": job.get("state"), "step": advice.get("step")},
        )
    body = _body(payload)
    kind = str(body.get("kind") or "merged")
    if kind not in {"merged", "gguf"}:
        raise SiteError(400, "invalid_export_kind", "Export kind must be merged or gguf.", field="kind")
    quant = str(body.get("quant") or "q4_k_m")
    if quant not in {"q4_k_m", "q5_k_m", "q8_0", "bf16"}:
        raise SiteError(400, "invalid_quant", "Quant must be q4_k_m, q5_k_m, q8_0 or bf16.", field="quant")
    checkpoint = str(body.get("checkpoint") or "").strip()
    command = [
        config.trainer_python(), "-u", str(config.ROOT / "trainer" / "export.py"),
        "--run-dir", str(config.RUNS / run_id),
        "--kind", kind,
        "--quant", quant,
    ]
    if checkpoint:
        command.extend(["--checkpoint", checkpoint])
    export_job = site_jobs.create(
        "export",
        config_payload={"run_id": run_id, "kind": kind, "quant": quant, "checkpoint": checkpoint or None},
        command=command,
        cwd=str(config.ROOT),
        extra={"run_id": run_id, "export_kind": kind, "quant": quant},
    )
    started = site_jobs.start(str(export_job["id"]))
    return JSONResponse(status_code=202, content=site_jobs.job_view(started))


@router.get("/train/runs/{run_id}/export")
def train_export_status(run_id: str) -> dict[str, Any]:
    for job in site_jobs.list_jobs("export", 1000):
        if str(job.get("run_id") or "") == run_id:
            return site_jobs.job_view(job)
    raise SiteError(404, "unknown_export", f"No export job for run {run_id!r}.")


@router.get("/train/snapshots")
def snapshots(model_id: str = "", run_id: str = "") -> dict[str, Any]:
    items = snapshot_store.list_all()[:200]
    for item in items:
        try:
            dep = snapshot_store.dependency(str(item.get("id") or ""))
        except snapshot_store.SnapshotError:
            dep = {"blocked": False, "run_id": None}
        item["delete_blocked"] = bool(dep.get("blocked"))
        item["dependent_run_id"] = dep.get("run_id") if dep.get("blocked") else None
        item["path"] = str(snapshot_store.root() / str(item.get("id") or ""))
    used = _tree_bytes(config.BACKUP) if config.BACKUP.is_dir() else 0
    return {
        "items": items,
        "backup_budget": {
            "used_bytes": used,
            "cap_bytes": 400 * 1000**3,
            "under_cap": used < 400 * 1000**3,
        },
        "model_id": model_id or None,
        "run_id": run_id or None,
    }


def _tree_bytes(path: Path) -> int:
    total = 0
    try:
        for item in path.rglob("*"):
            if item.is_file():
                total += item.stat().st_size
    except OSError:
        return total
    return total


def _snapshot_site_error(exc: Exception, action: str = "") -> SiteError:
    if isinstance(exc, snapshot_store.SnapshotInUse):
        return SiteError(
            409,
            "snapshot_in_use",
            str(exc),
            action=action or "Roll back to another snapshot first, then delete this one.",
            details={
                "snapshot": exc.snapshot_id,
                "run_id": exc.run_id,
                "model": exc.model,
            },
        )
    if isinstance(exc, HTTPException):
        status = int(exc.status_code or 500)
        code = "snapshot_busy" if status == 409 else "snapshot_error"
        return SiteError(status, code, str(exc.detail), action=action)
    text = str(exc)
    if "not on disk" in text or "not found" in text:
        return SiteError(404, "snapshot_not_found", text, action=action)
    if "running" in text or "wait for it" in text:
        return SiteError(409, "snapshot_busy", text, action=action)
    return SiteError(400, "snapshot_error", text, action=action)


@router.post("/train/snapshots/{snapshot_id}/rollback")
def snapshot_rollback(snapshot_id: str, request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    if not _body(payload).get("confirm"):
        raise SiteError(400, "confirm_required", "Confirm the rollback first.")
    try:
        return snapshot_store.rollback(snapshot_id)
    except snapshot_store.SnapshotError as exc:
        raise _snapshot_site_error(exc) from None
    except HTTPException as exc:
        raise _snapshot_site_error(exc) from None


@router.delete("/train/snapshots/{snapshot_id}")
def snapshot_delete(snapshot_id: str, request: Request, confirm: bool = False) -> dict[str, Any]:
    _mutation(request)
    if not confirm:
        raise SiteError(400, "confirm_required", "Confirm the delete first.")
    try:
        return snapshot_store.delete(snapshot_id)
    except snapshot_store.SnapshotError as exc:
        raise _snapshot_site_error(exc) from None
    except HTTPException as exc:
        raise _snapshot_site_error(exc) from None


# --------------------------------------------------------------------- serve
LIVE_SERVE_STATES = {"running", "adopted", "starting", "stopping"}


@router.get("/serve/engines")
def serve_engines() -> dict[str, Any]:
    """Both engines, from their own sources: the config file and the registry."""

    models = _model_list(servable=True)
    llama = site_llamacpp.facts()
    llama["setup"] = setup_check.selection()
    torch_ready = bool(models)
    return {
        "llamacpp": llama,
        "pytorch": {
            "engine": "pytorch",
            "label": "PyTorch",
            "release_path": False,
            "ready": torch_ready,
            "issues": []
            if torch_ready
            else ["No model folder is ready in this home. Add one on Train, or use llama.cpp."],
            "models": [
                {
                    "id": row.get("id"),
                    "display_name": row.get("display_name"),
                    "folder": row.get("folder"),
                }
                for row in models
            ],
            "min_context": MIN_CONTEXT,
            "max_context": SERVE_MAX_CONTEXT,
            "cache_types": ["bf16", "fp8"],
            "needs_torch": True,
            "note": (
                "PyTorch loads the model into Python and needs torch. "
                "llama.cpp is the release path."
            ),
        },
        "tool_calls": {
            "proved": site_llamacpp.TOOL_CALLS_PROVED,
            "text": site_llamacpp.TOOL_CALLS_TEXT,
        },
    }


@router.get("/serve/status")
def serve_status() -> dict[str, Any]:
    """The site's job, plus the backend's own ``/health``, unchanged."""

    record = _serve_record()
    engine = str(record.get("engine") or "") or None
    base: dict[str, Any] = {
        "running": False,
        "state": None,
        "job": None,
        "engine": engine,
        "engine_label": (
            site_llamacpp.LABEL if engine == "llamacpp" else ("PyTorch" if engine else None)
        ),
        "model_id": record.get("model_id"),
        "alias": record.get("alias"),
        "gguf": record.get("gguf"),
        "context": record.get("context"),
        "port": record.get("port"),
        "proxy_url": f"http://127.0.0.1:{record['port']}" if record.get("port") else None,
        "server_pid": None,
        "server_port": None,
        "cache": None,
        "cache_setting": record.get("cache"),
        "config_cache": record.get("config_cache"),
        "command": None,
        "site_command": None,
        "health": None,
        "health_url": None,
        "health_error": None,
        "vram": None,
        "last_error": None,
        "warning": record.get("warning"),
        "started_at": None,
        "load_seconds": None,
        "tool_calls": site_llamacpp.TOOL_CALLS_PROVED,
    }
    job_id = str(record.get("job_id") or "")
    if not job_id:
        return base
    try:
        job = site_jobs.job_view(site_jobs.load(job_id))
    except SiteError:
        _save_serve(None)
        return base
    state = str(job.get("state") or "")
    base["job"] = job
    base["state"] = state
    base["running"] = state in LIVE_SERVE_STATES
    base["started_at"] = job.get("started_at")
    if state == "failed":
        base["last_error"] = site_llamacpp.last_error(job)
    port = record.get("port")
    if port:
        raw, _code, error = site_llamacpp.proxy_health(port)
        base["health"] = raw
        base["health_url"] = site_llamacpp.health_url(int(port))
        base["health_error"] = error
        base["vram"] = site_llamacpp.vram(raw if isinstance(raw, dict) else None)
        if engine == "llamacpp" and isinstance(raw, dict):
            server = raw.get("result")
            if isinstance(server, dict):
                base["server_pid"] = server.get("pid")
                base["server_port"] = server.get("port")
                base["alias"] = server.get("alias") or base["alias"]
                base["gguf"] = server.get("gguf") or base["gguf"]
                base["context"] = server.get("context") or base["context"]
                base["cache"] = {
                    "k": server.get("cache_type_k"),
                    "v": server.get("cache_type_v"),
                }
                base["command"] = server.get("command_line") or raw.get("command")
                base["started_at"] = server.get("started_at") or base["started_at"]
                base["load_seconds"] = server.get("load_seconds")
        elif engine == "pytorch" and isinstance(raw, dict):
            base["server_pid"] = job.get("pid")
            base["server_port"] = port
            base["context"] = raw.get("max_model_len") or base["context"]
        if isinstance(raw, dict) and str(raw.get("status") or "") not in {"ok", "loading"}:
            down = "The model server is down. Press Stop server, then Start server."
            base["health_error"] = down
            if base["last_error"] is None:
                base["last_error"] = down
        if base["last_error"] is None and error and state in {"running", "adopted"}:
            base["last_error"] = error
    base["site_command"] = " ".join(job.get("command") or [])
    return base


@router.get("/serve/health")
def serve_health() -> dict[str, Any]:
    """The backend's ``/health`` body, passed through with no field rebuilt."""

    record = _serve_record()
    port = record.get("port")
    if not port:
        return {"health": None, "url": None, "status_code": None, "error": "No model server is running."}
    raw, code, error = site_llamacpp.proxy_health(port)
    return {
        "health": raw,
        "url": site_llamacpp.health_url(int(port)),
        "status_code": code,
        "error": error,
    }


@router.get("/serve/estimate")
def serve_estimate(
    model_id: str,
    context: int = Query(8192, ge=MIN_CONTEXT),
    cache: str = "bf16",
    batch: int = Query(1, ge=1, le=32),
) -> dict[str, Any]:
    model = _model_or_error(model_id)
    if context > SERVE_MAX_CONTEXT:
        raise SiteError(
            400, "context_too_large",
            f"The largest context this site offers is {SERVE_MAX_CONTEXT:,} tokens.",
            field="context", action="Choose 262,144 or less.",
            details={"max": SERVE_MAX_CONTEXT},
        )
    if cache not in {"bf16", "fp8"}:
        raise SiteError(400, "invalid_cache", "Cache must be bf16 or fp8.", field="cache")
    estimate = site_models.cache_estimate(model, context, cache)
    trained = model.get("trained_context") or model.get("max_context")
    warning = estimate.get("warning") or ""
    if trained and context > int(trained):
        warning = (
            f"{context:,} tokens is above the {int(trained):,} the model was trained on. "
            "It will run, but the answers may be weaker past that window."
        )
    weights = int(model.get("weights_bytes") or 0)
    cache_bytes = estimate.get("cache_bytes")
    total = weights + (int(cache_bytes) if isinstance(cache_bytes, int) else 0)
    gpu = _gpu()
    return {
        "model_id": model["id"],
        "context": context,
        "cache": cache,
        "batch": batch,
        **estimate,
        "weights_bytes": weights,
        "total_bytes": total,
        "total_human": human_bytes(total),
        "warning": warning,
        "limit": SERVE_MAX_CONTEXT,
        "measured": {
            "gpu": gpu.get("name") or gpu.get("device") or "not reported",
            "taken_at": now_iso(),
            "source": "estimate",
        },
    }


def _serve_port(body: dict[str, Any], *, default: int) -> int:
    try:
        port = int(body.get("port") or default)
    except (TypeError, ValueError):
        raise SiteError(400, "invalid_port", "Port must be a number.", field="port") from None
    if port < 1024 or port > 65535:
        raise SiteError(400, "invalid_port", "Port must be between 1,024 and 65,535.", field="port")
    if not site_llamacpp.port_free(port):
        raise SiteError(
            409, "port_in_use", f"Port {port} already has a listener. Nothing was started.",
            field="port",
        )
    return port


def _serve_context(body: dict[str, Any], default: int) -> int:
    try:
        context = int(body.get("context") or default)
    except (TypeError, ValueError):
        raise SiteError(400, "invalid_context", "Context must be a whole number.", field="context") from None
    if context < MIN_CONTEXT or context > SERVE_MAX_CONTEXT:
        raise SiteError(
            400, "invalid_context",
            f"Serving context must be between {MIN_CONTEXT:,} and {SERVE_MAX_CONTEXT:,} tokens; "
            f"{context:,} was asked.",
            field="context",
            details={"asked": context, "min": MIN_CONTEXT, "max": SERVE_MAX_CONTEXT},
        )
    return context


def _launch_serve(
    serve_id: str,
    command: list[str],
    extra: dict[str, Any],
    record: dict[str, Any],
    *,
    cwd: str,
) -> JSONResponse:
    """One serve job, then the card lease.  Nothing is recorded before the spawn."""

    data_dir("jobs", serve_id).mkdir(parents=True, exist_ok=True)
    job = site_jobs.create("serve", job_id=serve_id, command=command, cwd=cwd, extra=extra)
    job = site_jobs.start(serve_id)
    try:
        site_jobs.acquire(
            "serve", serve_id, pid=job.get("pid"), fingerprint=job.get("pid_fingerprint")
        )
    except SiteError:
        try:
            site_jobs.stop(serve_id)
        except SiteError:
            pass
        raise
    record = {**record, "job_id": serve_id}
    _save_serve(record)
    return JSONResponse(status_code=202, content=site_jobs.job_view(job))


def _serve_llamacpp(body: dict[str, Any]) -> JSONResponse:
    """Start the backend's own CLI.  No flag is built here."""

    facts = site_llamacpp.facts()
    if not facts.get("ready"):
        issues = " ".join(str(item) for item in (facts.get("issues") or ["the engine config is not ready"]))
        raise SiteError(
            503, "llama_not_ready",
            f"The llama.cpp engine is not ready: {issues}",
            action=f"Fix {facts.get('config_path')}, then try again.",
            details={"config_path": facts.get("config_path"), "issues": facts.get("issues") or []},
        )
    choice = setup_check.selection()
    selected_gguf = choice.get("gguf") if choice.get("built") else None
    gguf = selected_gguf or facts.get("gguf")
    context = int(body.get("context") or choice.get("context") or facts.get("context") or DEFAULT_TRAIN_CONTEXT)
    warnings = site_llamacpp.context_warnings(context)
    port = _serve_port(body, default=int(facts.get("port") or 8000))
    serve_id = f"serve-{time.strftime('%Y%m%d-%H%M%S')}-{token()[:4]}"
    alias = str(facts.get("alias") or "llamacpp")
    warning = " ".join(warnings) or None
    record = {
        "model_id": alias,
        "engine": "llamacpp",
        "alias": alias,
        "gguf": gguf,
        "quant": choice.get("quant"),
        "config_path": facts.get("config_path"),
        "context": context,
        "port": port,
        "config_cache": {"k": facts.get("cache_type_k"), "v": facts.get("cache_type_v")},
        "warning": warning,
    }
    extra = {
        "model_id": alias,
        "engine": "llamacpp",
        "alias": alias,
        "gguf": gguf,
        "context": context,
        "port": port,
        "warning": warning,
    }
    return _launch_serve(
        serve_id,
        site_llamacpp.command(
            context,
            port,
            gguf=selected_gguf if gguf != facts.get("gguf") else None,
        ),
        extra,
        record,
        cwd=str(config.PROJECT),
    )


def _serve_pytorch(body: dict[str, Any]) -> JSONResponse:
    """The second choice: the Python engine, under the torch interpreter."""

    model = _model_or_error(str(body.get("model_id") or ""))
    if body.get("jspace"):
        raise SiteError(
            400, "jspace_not_offered",
            "J-Space is not offered on this page. It needs the memory store and a capture worker.",
            field="jspace",
        )
    context = _serve_context(body, DEFAULT_TRAIN_CONTEXT)
    cache = str(body.get("cache") or "bf16")
    if cache not in {"bf16", "fp8"}:
        raise SiteError(400, "invalid_cache", "Cache must be bf16 or fp8.", field="cache")
    port = _serve_port(body, default=int(settings().get("server", {}).get("model_port") or 8000))
    folder = Path(str(model["path"]))
    trained = int(model.get("trained_context") or model.get("max_context") or 0)
    warnings: list[str] = []
    if trained and context > trained:
        warnings.append(
            f"{context:,} tokens is above the {trained:,} the model was trained on. "
            "It will run, but the answers may be weaker past that window."
        )
    command = [
        config.trainer_python(), "-m", "bubba.serving",
        "--engine", "python",
        "--model", str(folder),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-model-len", str(context),
        "--kv-cache", cache,
    ]
    serve_id = f"serve-{time.strftime('%Y%m%d-%H%M%S')}-{token()[:4]}"
    warning = " ".join(warnings) or None
    record = {
        "model_id": model["id"],
        "engine": "pytorch",
        "context": context,
        "cache": cache,
        "port": port,
        "warning": warning,
    }
    extra = {
        "model_id": model["id"],
        "engine": "pytorch",
        "context": context,
        "port": port,
        "warning": warning,
    }
    return _launch_serve(
        serve_id, command, extra, record, cwd=str(config.PROJECT)
    )


def _serve_standin(body: dict[str, Any]) -> JSONResponse:
    """The test-only child.  It is never used outside a test environment."""

    model = _model_or_error(str(body.get("model_id") or ""))
    context = _serve_context(body, DEFAULT_TRAIN_CONTEXT)
    cache = str(body.get("cache") or "bf16")
    port = _serve_port(body, default=8000)
    engine = str(body.get("engine") or "pytorch")
    serve_id = f"serve-{time.strftime('%Y%m%d-%H%M%S')}-{token()[:4]}"
    command = [
        sys.executable, "-m", "app.site_standin", "--dir", str(data_dir("jobs", serve_id)),
        "--mode", "serve", "--port", str(port),
    ]
    record = {
        "model_id": model["id"], "engine": engine, "context": context,
        "cache": cache, "port": port, "warning": None,
    }
    extra = {"model_id": model["id"], "context": context, "port": port, "engine": engine}
    return _launch_serve(serve_id, command, extra, record, cwd=str(config.ROOT))


@router.post("/serve/start")
def serve_start(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> Any:
    _mutation(request)
    body = _body(payload)
    engine = str(body.get("engine") or "llamacpp")
    if engine not in {"pytorch", "llamacpp"}:
        raise SiteError(400, "invalid_engine", "Engine must be pytorch or llamacpp.", field="engine")
    active = site_jobs.active("serve")
    if active:
        running = active[0]
        raise SiteError(
            409, "already_running",
            "A model server is already running"
            f" (pid {running.get('pid')}, port {running.get('port')}). One model at a time; "
            "stop it first. It was not stopped.",
            action="Press Stop on the Serve page, then start again.",
            details={"job": running.get("id"), "pid": running.get("pid"), "port": running.get("port")},
        )
    holder = site_jobs.blocking()
    if holder:
        raise SiteError(
            409, "card_busy",
            f"The card is in use by {holder.get('kind')} {holder.get('id')}.",
            action="Stop that job first; it was not stopped for you.",
        )
    if os.environ.get("BUBBA_SITE_STANDIN") == "1":
        return _serve_standin(body)
    if engine == "llamacpp":
        return _serve_llamacpp(body)
    return _serve_pytorch(body)


@router.post("/serve/stop")
def serve_stop(request: Request) -> dict[str, Any]:
    """Stop the job, wait for the backend's own cleanup, and clear the record."""

    _mutation(request)
    record = _serve_record()
    job_id = str(record.get("job_id") or "")
    if not job_id:
        raise SiteError(404, "not_running", "No model server is running.")
    try:
        final = site_jobs.load(job_id)
    except SiteError:
        _save_serve(None)
        raise SiteError(404, "not_running", "No model server is running.") from None
    if final.get("state") not in {"stopped", "failed", "finished"}:
        try:
            site_jobs.stop(job_id)
        except SiteError:
            pass
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            try:
                final = site_jobs.load(job_id)
            except SiteError:
                break
            if final.get("state") in {"stopped", "failed", "finished"}:
                break
            time.sleep(0.2)
    forced = False
    if final.get("state") not in {"stopped", "failed", "finished"}:
        forced = True
        pid = final.get("pid")
        if pid and site_jobs._match_fingerprint(final):
            try:
                psutil.Process(int(pid)).terminate()
            except psutil.Error:
                pass
    leftover = None
    if str(record.get("engine")) == "llamacpp":
        leftover = site_llamacpp.stop_leftover(record.get("gguf"))
    _save_serve(None)
    return {
        "stopped": job_id,
        "state": final.get("state"),
        "engine": record.get("engine"),
        "forced": forced,
        "leftover_stopped": leftover,
        "message": "The model server is stopped. The card is free.",
    }


@router.get("/serve/logs")
def serve_logs(lines: int = Query(200, ge=1, le=5000)) -> dict[str, Any]:
    record = _serve_record()
    job_id = str(record.get("job_id") or "")
    if not job_id:
        raise SiteError(404, "not_running", "No model server is running.")
    try:
        job = site_jobs.load(job_id)
    except SiteError:
        raise SiteError(404, "not_running", "No model server is running.") from None
    view = site_jobs.job_view(job)
    path = Path(str(view.get("folder") or "")) / "log.txt"
    page = _read_log(path, 0, max(1, lines) * 400)
    return {
        "text": page["text"][-max(1, lines) * 400 :],
        "lines": lines,
        "last_error": site_llamacpp.last_error(view),
    }


@router.post("/serve/export-gguf")
def serve_export_gguf(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    _model_or_error(str(_body(payload).get("model_id") or ""))
    raise SiteError(
        503, "gguf_not_built",
        "GGUF export is not built in this pass. No file was written.",
    )


@router.get("/serve/export-gguf/{job_id}")
def serve_export_gguf_status(job_id: str) -> dict[str, Any]:
    raise SiteError(404, "unknown_export", f"No GGUF export named {job_id!r}.")


@router.put("/serve/gguf-path")
def serve_gguf_path(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    raw = str(_body(payload).get("path") or "")
    if not raw:
        raise SiteError(400, "invalid_folder", "Give a GGUF folder.", field="path")
    return site_store_set_folder("gguf_root", raw)


@router.get("/serve/fixed-eval-reports")
def fixed_eval_reports() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    root = config.EVALSCOPE
    if root.is_dir():
        for path in sorted(root.rglob("*report*.json"))[:100]:
            payload = read_json(path, {})
            if isinstance(payload, dict):
                items.append({"path": str(path), "data": payload})
    return {"items": items}


# ---------------------------------------------------------------------- chat
def _chat_path(session_id: str) -> Path:
    if not session_id or "/" in session_id or "\\" in session_id or session_id in {".", ".."}:
        raise SiteError(400, "invalid_session", "Invalid chat session id.")
    return site_root() / "chat" / f"{session_id}.json"


def _chat_load(session_id: str) -> dict[str, Any]:
    payload = read_json(_chat_path(session_id), None)
    if not isinstance(payload, dict):
        raise SiteError(404, "unknown_session", f"No chat session {session_id!r}.")
    return payload


# One live stream per conversation.  The stop route finds it by session id, so
# a page reload (a new browser request) can still stop the generation.
_ACTIVE_STREAMS: dict[str, dict[str, Any]] = {}
_STREAMS_LOCK = threading.Lock()


def _stream_begin(session_id: str) -> dict[str, Any]:
    with _STREAMS_LOCK:
        if session_id in _ACTIVE_STREAMS:
            raise SiteError(
                409,
                "stream_running",
                "This conversation is still answering. Stop it or wait for it to end.",
                action="Press Stop, then send the next message.",
            )
        row = {
            "id": os.urandom(6).hex(),
            "stop": threading.Event(),
            "finished": threading.Event(),
            "started_at": now_iso(),
        }
        _ACTIVE_STREAMS[session_id] = row
        return row


def _stream_end(session_id: str, row: dict[str, Any]) -> None:
    with _STREAMS_LOCK:
        if _ACTIVE_STREAMS.get(session_id) is row:
            _ACTIVE_STREAMS.pop(session_id, None)
    row["finished"].set()


def _chat_save(
    record: dict[str, Any],
    messages: list[dict[str, Any]],
    text: str,
    *,
    trail: list[dict[str, Any]] | None = None,
    stopped: bool = False,
    server: dict[str, Any] | None = None,
    memory: dict[str, Any] | None = None,
    project_id: str = DEFAULT_PROJECT,
) -> dict[str, Any]:
    """Write one assistant message, complete or stopped, onto the transcript."""

    answer: dict[str, Any] = {
        "role": "assistant",
        "content": str(text),
        "created_at": now_iso(),
        "project_id": project_id,
    }
    if trail:
        answer["tool_steps"] = list(trail)
    if memory:
        # Serving's marker: used records are ids it really read, never a
        # site-side search.  The page marks an answer unsourced unless its text
        # names one of these record ids.
        answer["memory"] = dict(memory)
    if stopped:
        answer["stopped"] = True
        answer["stop_reason"] = "Stopped from the Chat page"
    record["messages"] = list(messages) + [answer]
    if server:
        record["model_id"] = server.get("model_id")
    record["updated_at"] = now_iso()
    write_json(_chat_path(str(record["id"])), record)
    return answer


def _plain_events(
    messages: list[dict[str, Any]],
    server: dict[str, Any],
    *,
    max_tokens: int,
    temperature: float,
    stop: threading.Event,
    project_id: str = DEFAULT_PROJECT,
) -> Iterable[tuple[str, Any]]:
    """The no-tools path as a real stream, so Stop closes the model call too."""

    port = int(server.get("port") or 8000)
    finish_reasons: list[str] = []
    usage: dict[str, Any] = {}
    memory: dict[str, Any] = {}
    lines: queue.Queue[tuple[str, Any]] = queue.Queue()

    def read_lines(response: httpx.Response) -> None:
        """Read upstream in its own thread, so Stop never waits for a token."""

        try:
            for line in response.iter_lines():
                lines.put(("line", line))
            lines.put(("end", None))
        except Exception as exc:  # noqa: BLE001 - the route turns this into a plain error
            lines.put(("error", exc))

    try:
        with httpx.stream(
            "POST",
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={
                "model": server.get("model_id"),
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "project_id": project_id,
                "stream": True,
            },
            timeout=httpx.Timeout(120.0, connect=10.0),
        ) as response:
            if response.status_code >= 400:
                body = response.read().decode("utf-8", "replace")[:1000]
                raise SiteError(
                    503,
                    "server_error",
                    f"The model server returned {response.status_code}.",
                    action="Check the Serve log.",
                    details={"body": body},
                )
            raw_memory = response.headers.get("x-bubba-memory")
            if raw_memory:
                try:
                    parsed = json.loads(raw_memory)
                    if isinstance(parsed, dict):
                        memory = parsed
                except ValueError:
                    memory = {}
            reader = threading.Thread(
                target=read_lines, args=(response,), daemon=True, name="site-chat-reader"
            )
            reader.start()
            next_health = time.monotonic() + 2.0
            # The marker arrives in the response header, before the first token.
            # Hand it to the route at once so a reload or Stop keeps the records
            # even when the browser disconnects mid-answer.
            yield "memory", memory
            while True:
                if stop.is_set():
                    yield "stopped", {"memory": memory}
                    return
                try:
                    kind, value = lines.get(timeout=0.2)
                except queue.Empty:
                    if time.monotonic() >= next_health:
                        next_health = time.monotonic() + 2.0
                        health, _code, _error = site_llamacpp.proxy_health(port)
                        if health is None or str(health.get("status") or "") not in {"ok", "loading"}:
                            raise SiteError(
                                503,
                                "model_down",
                                "The model server stopped while it was answering. Start it again on Serve, then send the message again.",
                                action="Open Serve and start the model.",
                            )
                    continue
                if kind == "end":
                    break
                if kind == "error":
                    raise SiteError(
                        503,
                        "model_stream_failed",
                        "The model server stopped while it was answering. Start it again on Serve, then send the message again.",
                        action="Open Serve and start the model.",
                    ) from None
                line = str(value).strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                usage = chunk.get("usage") or usage
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                piece = delta.get("content")
                if piece:
                    yield "token", str(piece)
                if choice.get("finish_reason"):
                    finish_reasons.append(str(choice["finish_reason"]))
            health, _code, _error = site_llamacpp.proxy_health(port)
            if health is None or str(health.get("status") or "") not in {"ok", "loading"}:
                raise SiteError(
                    503,
                    "model_down",
                    "The model server stopped while it was answering. Start it again on Serve, then send the message again.",
                    action="Open Serve and start the model.",
                )
    except httpx.HTTPError as exc:
        raise SiteError(
            503,
            "server_unreachable",
            "The model server stopped while it was answering. Start it again on Serve, then send the message again.",
            action="Open Serve and start the model.",
            details={"error": f"{type(exc).__name__}: {exc}"},
        ) from None
    yield "done", {
        "answer": "",
        "steps": [],
        "finish_reasons": finish_reasons,
        "usage": usage,
        "memory": memory,
    }


@router.get("/chat/sessions")
def chat_sessions(limit: int = Query(50, ge=1, le=200), cursor: str = "") -> dict[str, Any]:
    root = site_root() / "chat"
    rows: list[dict[str, Any]] = []
    if root.is_dir():
        for path in sorted(root.glob("*.json"), key=lambda item: item.stat().st_mtime if item.exists() else 0, reverse=True)[:limit]:
            payload = read_json(path, {})
            if isinstance(payload, dict):
                rows.append(
                    {
                        "id": payload.get("id"),
                        "title": payload.get("title") or "Untitled",
                        "model_id": payload.get("model_id"),
                        "updated_at": payload.get("updated_at"),
                        "message_count": len(payload.get("messages") or []),
                    }
                )
    return {"items": rows}


@router.post("/chat/sessions")
def chat_create(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> Any:
    _mutation(request)
    body = _body(payload)
    session_id = f"chat-{time.strftime('%Y%m%d-%H%M%S')}-{token()[:4]}"
    model_id = str(body.get("model_id") or "").strip() or None
    record = {
        "schema": 1,
        "id": session_id,
        "title": str(body.get("title") or "New chat"),
        "model_id": model_id,
        "messages": [],
        "created_at": now_iso(),
        "updated_at": now_iso(),
    }
    write_json(_chat_path(session_id), record)
    return JSONResponse(status_code=201, content=record)


@router.get("/chat/sessions/{session_id}")
def chat_get(session_id: str) -> dict[str, Any]:
    return _chat_load(session_id)


@router.patch("/chat/sessions/{session_id}")
def chat_patch(session_id: str, request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    record = _chat_load(session_id)
    title = str(_body(payload).get("title") or "").strip()
    if not title:
        raise SiteError(400, "invalid_title", "Give the chat a title.", field="title")
    record["title"] = title[:120]
    record["updated_at"] = now_iso()
    write_json(_chat_path(session_id), record)
    return record


@router.delete("/chat/sessions/{session_id}")
def chat_delete(session_id: str, request: Request, confirm: bool = False) -> dict[str, Any]:
    _mutation(request)
    if not confirm:
        raise SiteError(400, "confirm_required", "Confirm the delete first.", field="confirm")
    record = _chat_load(session_id)
    try:
        _chat_path(session_id).unlink()
    except OSError as exc:
        raise SiteError(404, "unknown_session", f"The chat file is gone: {exc}") from None
    return {"removed": session_id, "title": record.get("title")}


def _trim_history(
    messages: list[dict[str, Any]], max_tokens: int, window: int
) -> tuple[list[dict[str, Any]], int]:
    """Drop the oldest turns until the prompt and answer fit the request limit.

    The newest user turn is never dropped: if it alone is too large, the
    existing refusal names the limit and the person must shorten it. A trim is
    reported on the turn, so the page never hides that history was left out.
    """

    kept = list(messages)
    dropped = 0
    while len(kept) > 1:
        chars = sum(len(str(message.get("content") or "")) for message in kept)
        if int(chars / 4) + max_tokens <= min(int(window), MAX_SERVE_CONTEXT):
            break
        kept.pop(0)
        dropped += 1
    return kept, dropped


def _context_check(
    messages: list[dict[str, Any]], max_tokens: int, window: int = MAX_SERVE_CONTEXT
) -> dict[str, Any]:
    chars = sum(len(str(message.get("content") or "")) for message in messages)
    estimated = int(chars / 4)
    limit = min(int(window), MAX_SERVE_CONTEXT)
    if max_tokens < 1 or max_tokens > MAX_SERVE_CONTEXT:
        raise SiteError(
            400, "context_too_large",
            f"The answer limit is {max_tokens:,} tokens. The most this site offers is {MAX_SERVE_CONTEXT:,}.",
            field="max_tokens", action="Choose a limit of 256,000 or less.",
            details={"max_tokens": max_tokens, "max": MAX_SERVE_CONTEXT},
        )
    # The request is prompt + answer, not the prompt alone.  This is the check
    # that catches a short prompt with an enormous max_tokens before any model
    # call is made.
    total = estimated + max_tokens
    if total > limit:
        where = "the running model's window" if limit < MAX_SERVE_CONTEXT else "the request limit"
        raise SiteError(
            400, "context_too_large",
            f"The prompt is about {estimated:,} tokens and the answer limit is {max_tokens:,}; "
            f"together they pass {where} of {limit:,}.",
            field="max_tokens",
            action="Shorten the prompt, lower max_tokens, or both.",
            details={"estimated_tokens": estimated, "max_tokens": max_tokens, "max": limit},
        )
    warning = ""
    if total > 200_000:
        warning = f"This request is about {total:,} tokens; the limit is {MAX_SERVE_CONTEXT:,}."
    return {
        "estimated_tokens": estimated,
        "total_tokens": total,
        "max": limit,
        "window": int(window),
        "warning": warning,
        "max_tokens": max_tokens,
    }


def _running_server() -> dict[str, Any]:
    status = serve_status()
    if not status.get("running"):
        raise SiteError(
            409, "model_not_running",
            "No model server is running. Start one on the Serve page first.",
            action="Open Serve and start a model.",
        )
    health = status.get("health")
    if isinstance(health, dict) and str(health.get("status") or "") not in {"ok", "loading"}:
        raise SiteError(
            503, "model_down",
            "The model server is down. Press Stop server, then Start server.",
            action="Open Serve, press Stop server, then Start server.",
        )
    return status


def _chat_memory_state(server: dict[str, Any]) -> tuple[bool, str]:
    """The store and serving's own probe must both say memory is usable.

    The store's file is checked here; the real "can the embedder search it"
    check belongs to serving, which exposes it in ``/health``.  The site never
    calls that a green memory on the strength of a file alone.
    """

    status = memory_status()
    if not status.get("available"):
        return False, str(status.get("message") or f"the store is not usable at {status.get('path')}")
    if server.get("engine") != "llamacpp":
        return False, "the PyTorch engine does not attach the memory store"
    health = server.get("health")
    if not isinstance(health, dict):
        return False, "the serving health did not answer, so its memory probe is unknown"
    if health.get("memory_available") is not True:
        return False, str(health.get("memory_reason") or "serving reports memory is not available")
    return True, ""


def _memory_header(headers: Any) -> dict[str, Any]:
    """Serving's compact marker, or an empty object when it is absent."""

    raw = headers.get("x-bubba-memory") if headers is not None else None
    if not raw and headers is not None:
        for key, value in getattr(headers, "items", lambda: [])():
            if str(key).lower() == "x-bubba-memory":
                raw = value
                break
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return dict(value) if isinstance(value, dict) else {}


def _max_tokens(body: dict[str, Any]) -> int:
    try:
        value = int(body.get("max_tokens") or 1024)
    except (TypeError, ValueError):
        raise SiteError(400, "invalid_max_tokens", "Max tokens must be a number.", field="max_tokens") from None
    if value < 1 or value > MAX_SERVE_CONTEXT:
        raise SiteError(
            400, "context_too_large",
            f"The answer limit is {value:,} tokens. The most this site offers is {MAX_SERVE_CONTEXT:,}.",
            field="max_tokens", action="Choose a limit of 256,000 or less.",
            details={"max_tokens": value, "max": MAX_SERVE_CONTEXT},
        )
    return value


def _temperature(body: dict[str, Any]) -> float:
    value = body.get("temperature")
    try:
        return 0.7 if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return 0.7


def _model_choice(server: dict[str, Any], record: dict[str, Any], body: dict[str, Any]) -> None:
    requested = str(body.get("model_id") or record.get("model_id") or server.get("model_id") or "")
    if requested and server.get("model_id") and requested != server.get("model_id"):
        raise SiteError(
            409,
            "model_not_running",
            f"The running model is {server.get('model_id')}, not {requested}.",
            action="Start the model you want, or choose the running one.",
            field="model_id",
        )


def _chat_prepare(record: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """Check one turn before it is saved, streamed or sent."""

    content = str(body.get("content") or "").strip()
    if not content:
        raise SiteError(400, "empty_message", "Type a message.", field="content")
    try:
        project_id = clean_project_id(body.get("project_id") or DEFAULT_PROJECT)
    except ValueError as exc:
        raise SiteError(400, "invalid_project", str(exc), field="project_id") from None
    messages = list(record.get("messages") or [])
    messages.append({"role": "user", "content": content})
    max_tokens = _max_tokens(body)
    temperature = _temperature(body)
    # The newest turn cannot be trimmed. Check it against the site limit before
    # asking whether a model is up, so a 256k answer limit is the plain 400.
    _context_check([messages[-1]], max_tokens)
    server = _running_server()
    _model_choice(server, record, body)
    window = int(server.get("context") or MAX_SERVE_CONTEXT)
    messages, trimmed = _trim_history(messages, max_tokens, window)
    context = _context_check(messages, max_tokens, window)
    context["trimmed"] = trimmed
    tools = bool(body.get("tools"))
    if tools and server.get("engine") != "llamacpp":
        raise SiteError(
            409,
            "tools_off",
            "Tools are off for the PyTorch engine. Switch to llama.cpp to use them.",
            field="tools",
            action="Start the llama.cpp engine on Serve.",
        )
    memory, memory_reason = _chat_memory_state(server)
    if bool(body.get("memory")) and not memory:
        raise SiteError(
            409,
            "memory_unavailable",
            f"Memory is not available: {memory_reason}",
            field="memory",
            action="Leave the memory switch off, or fix the store and restart Serve.",
        )
    return {
        "content": content,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "context": context,
        "server": server,
        "tools": tools,
        "memory": memory,
        "memory_reason": memory_reason,
        "project_id": project_id,
    }


def _chat_reply(record: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    prepared = _chat_prepare(record, body)
    content = prepared["content"]
    messages = prepared["messages"]
    max_tokens = prepared["max_tokens"]
    temperature = prepared["temperature"]
    context = prepared["context"]
    server = prepared["server"]
    tools = prepared["tools"]
    project_id = prepared["project_id"]
    trail: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    memory: dict[str, Any] | None = None
    memory_enabled = bool(prepared.get("memory"))
    text = ""
    if tools:
        answer_text, trail, _finish, used = site_tools.answer(
            site_tools.question(messages[:-1], content),
            server=server,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        text = answer_text
        if memory_enabled and used:
            memory = used
    else:
        port = int(server.get("port") or 8000)
        try:
            response = httpx.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                json={
                    "model": server.get("model_id"),
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "project_id": project_id,
                },
                timeout=120,
            )
        except httpx.HTTPError as exc:
            raise SiteError(
                503, "server_unreachable", f"The model server did not answer: {type(exc).__name__}: {exc}",
                action="Check the Serve page's log.",
            ) from None
        if response.status_code >= 400:
            raise SiteError(
                503, "server_error",
                f"The model server returned {response.status_code}.",
                action="Check the Serve log.",
                details={"body": response.text[:1000]},
            )
        try:
            payload = response.json()
            text = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage") or {}
        except (ValueError, KeyError, IndexError, TypeError):
            raise SiteError(503, "bad_reply", "The model server returned no assistant message.") from None
        if memory_enabled:
            memory = _memory_header(response.headers) or None
    answer = _chat_save(
        record,
        messages,
        str(text),
        trail=trail,
        server=server,
        memory=memory,
        project_id=project_id,
    )
    return {
        "message": answer,
        "context": context,
        "usage": usage,
        "tool_steps": trail,
        "memory": memory or {},
    }


@router.post("/chat/sessions/{session_id}/messages")
def chat_message(session_id: str, request: Request, payload: dict[str, Any] | None = Body(default=None)) -> Any:
    _mutation(request)
    record = _chat_load(session_id)
    return JSONResponse(status_code=201, content=_chat_reply(record, _body(payload)))


@router.get("/chat/sessions/{session_id}/stream")
def chat_stream_status(session_id: str) -> dict[str, Any]:
    """Whether a reloaded page can still stop a generation for this session."""

    _chat_load(session_id)
    with _STREAMS_LOCK:
        row = _ACTIVE_STREAMS.get(session_id)
        return {
            "active": bool(row),
            "stream_id": row.get("id") if row else None,
            "started_at": row.get("started_at") if row else None,
        }


@router.post("/chat/sessions/{session_id}/stream")
def chat_stream(session_id: str, request: Request, payload: dict[str, Any] | None = Body(default=None)) -> Any:
    _mutation(request)
    record = _chat_load(session_id)
    body = _body(payload)
    prepared = _chat_prepare(record, body)
    if prepared["tools"]:
        site_tools.ready(prepared["server"])
    content = prepared["content"]
    messages = prepared["messages"]
    max_tokens = prepared["max_tokens"]
    temperature = prepared["temperature"]
    context = prepared["context"]
    server = prepared["server"]
    tools = prepared["tools"]
    project_id = prepared["project_id"]
    memory_enabled = bool(prepared.get("memory"))
    active = _stream_begin(session_id)

    def events() -> Iterable[str]:
        completed = False
        pieces: list[str] = []
        trail: list[dict[str, Any]] = []
        memory: dict[str, Any] | None = None
        try:
            # The user's turn is kept even if the answer fails or is stopped.
            record["messages"] = messages
            record["model_id"] = server.get("model_id")
            record["updated_at"] = now_iso()
            write_json(_chat_path(str(record["id"])), record)
            if tools:
                for kind, value in site_tools.stream_events(
                    site_tools.question(messages[:-1], content),
                    server=server,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stop=active["stop"],
                    project_id=project_id,
                ):
                    if kind == "token":
                        pieces.append(str(value))
                        yield f"event: token\ndata: {json.dumps({'text': value})}\n\n"
                    elif kind == "memory":
                        memory = value if memory_enabled else None
                    elif kind == "tools":
                        trail = value
                        yield f"event: tools\ndata: {json.dumps({'steps': value})}\n\n"
                    elif kind == "done":
                        trail = value.get("steps") or trail
                        memory = value.get("memory") if memory_enabled else None
                        answer = _chat_save(
                            record,
                            messages,
                            str(value.get("answer") or "".join(pieces)),
                            trail=trail,
                            server=server,
                            memory=memory,
                            project_id=project_id,
                        )
                        completed = True
                        yield (
                            "event: done\ndata: "
                            + json.dumps(
                                {
                                    "message": answer,
                                    "tool_steps": trail,
                                    "context": context,
                                    "memory": memory or {},
                                }
                            )
                            + "\n\n"
                        )
                        return
                    elif kind == "stopped":
                        if memory_enabled and isinstance(value, dict):
                            memory = value.get("memory") or memory
                        answer = _chat_save(
                            record,
                            messages,
                            "".join(pieces),
                            trail=trail,
                            stopped=True,
                            server=server,
                            memory=memory,
                            project_id=project_id,
                        )
                        completed = True
                        yield f"event: stopped\ndata: {json.dumps({'message': answer, 'context': context, 'memory': memory or {}})}\n\n"
                        return
                    elif kind == "error":
                        raise SiteError(502, "tool_loop_failed", str(value))
                return
            for kind, value in _plain_events(
                messages,
                server,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=active["stop"],
                project_id=project_id,
            ):
                if kind == "memory":
                    memory = value if memory_enabled else None
                elif kind == "token":
                    pieces.append(str(value))
                    yield f"event: token\ndata: {json.dumps({'text': value})}\n\n"
                elif kind == "stopped":
                    memory = (value or {}).get("memory") if memory_enabled else None
                    answer = _chat_save(
                        record,
                        messages,
                        "".join(pieces),
                        stopped=True,
                        server=server,
                        memory=memory,
                        project_id=project_id,
                    )
                    completed = True
                    yield f"event: stopped\ndata: {json.dumps({'message': answer, 'context': context, 'memory': memory or {}})}\n\n"
                    return
                elif kind == "done":
                    memory = value.get("memory") if memory_enabled else None
                    answer = _chat_save(
                        record,
                        messages,
                        "".join(pieces),
                        server=server,
                        memory=memory,
                        project_id=project_id,
                    )
                    completed = True
                    yield (
                        "event: done\ndata: "
                        + json.dumps(
                            {
                                "message": answer,
                                "tool_steps": [],
                                "context": context,
                                "usage": value.get("usage") or {},
                                "memory": memory or {},
                            }
                        )
                        + "\n\n"
                    )
                    return
            # A stream that ends without a done event is not a clean save.  The
            # page's guard shows "did not finish"; the server leaves the user
            # turn in place and writes no assistant message.
        except GeneratorExit:
            active["stop"].set()
            if not completed:
                try:
                    _chat_save(
                        record,
                        messages,
                        "".join(pieces),
                        trail=trail,
                        stopped=True,
                        server=server,
                        memory=memory,
                        project_id=project_id,
                    )
                except OSError:
                    pass
            raise
        except SiteError as exc:
            yield f"event: error\ndata: {json.dumps(os_error(exc))}\n\n"
        finally:
            active["stop"].set()
            _stream_end(session_id, active)

    return StreamingResponse(events(), media_type="text/event-stream")


def os_error(exc: SiteError) -> dict[str, Any]:
    return {"error": {"code": exc.code, "message": exc.message, "action": exc.action}}


@router.post("/chat/sessions/{session_id}/stop")
def chat_stop(session_id: str, request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    """Stop the one live generation for this session, even from a new page."""

    _mutation(request)
    record = _chat_load(session_id)
    before = len(record.get("messages") or [])
    with _STREAMS_LOCK:
        row = _ACTIVE_STREAMS.get(session_id)
    if row is None:
        raise SiteError(404, "unknown_stream", "That stream is not running.")
    row["stop"].set()
    finished = bool(row["finished"].wait(15))
    saved = _chat_load(session_id).get("messages") or []
    new = saved[before:]
    clean = bool(
        new
        and new[-1].get("role") == "assistant"
        and not new[-1].get("stopped")
    )
    if clean:
        return {
            "stopped": False,
            "stream_id": row["id"],
            "finished": True,
            "message": "The reply finished before the stop; it was saved as a normal answer.",
        }
    return {
        "stopped": True,
        "stream_id": row["id"],
        "finished": finished,
        "message": "The generation is stopped; the partial reply is saved." if finished else "Stop requested; the stream is closing.",
    }


@router.get("/chat/memory")
def chat_memory_state() -> dict[str, Any]:
    """Whether this Chat turn may use memory, and the plain reason when not."""

    server = serve_status()
    store = memory_status()
    if not server.get("running"):
        available, reason = False, "no model server is running"
    else:
        available, reason = _chat_memory_state(server)
    return {
        "available": bool(available),
        "reason": reason,
        "path": store.get("path"),
        "store_available": bool(store.get("available")),
        "engine": server.get("engine"),
        "memory_available": (server.get("health") or {}).get("memory_available")
        if isinstance(server.get("health"), dict)
        else None,
    }


@router.get("/chat/tools")
def chat_tools_state() -> dict[str, Any]:
    """The tool switch, the one folder and the engine's rule."""

    return site_tools.state(serve_status())


@router.put("/chat/tools")
def chat_tools_save(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    """Save the switch or the folder; a missing folder is refused with its path."""

    _mutation(request)
    return site_tools.save(_body(payload), serve_status())


# -------------------------------------------------------------------- memory
def _memory_path() -> Path:
    return config.PROJECT / "store" / "memory.sqlite3"


# One predicate owns what a live record is. The records list and the page
# split both use it, so the two numbers cannot drift apart.
LIVE_RECORD_SQL = "tombstoned = 0 AND status != 'tombstoned'"


def _memory_counts(connection: sqlite3.Connection, tables: dict[str, int]) -> dict[str, int]:
    """The honest split: active records, tombstones and procedure rows."""

    counts: dict[str, int] = {}
    try:
        if "memory_record" in tables:
            active = int(
                connection.execute(
                    "SELECT COUNT(*) FROM memory_record "
                    "WHERE tombstoned = 0 AND status NOT IN ('superseded','tombstoned')"
                ).fetchone()[0]
            )
            superseded = int(
                connection.execute(
                    "SELECT COUNT(*) FROM memory_record "
                    "WHERE tombstoned = 0 AND status = 'superseded'"
                ).fetchone()[0]
            )
            counts["active_records"] = active
            counts["superseded_records"] = superseded
            # Tombstones close the split: every other row is active or superseded.
            counts["tombstones"] = max(tables["memory_record"] - active - superseded, 0)
            counts["live_records"] = active + superseded
        if "procedure" in tables:
            counts["procedures"] = tables["procedure"]
            try:
                counts["current_procedures"] = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM procedure "
                        "WHERE stale = 0 AND superseded_by IS NULL"
                    ).fetchone()[0]
                )
            except sqlite3.Error:
                # An older store has the table but not the v2 columns.
                counts["current_procedures"] = tables["procedure"]
    except sqlite3.Error:
        counts = {}
    return counts


@router.get("/memory/status")
def memory_status() -> dict[str, Any]:
    path = _memory_path()
    if not path.is_file():
        return {
            "available": False,
            "integrity": "missing",
            "path": str(path),
            "message": "The memory store is not there. No rows are shown because there are none to show.",
            "tables": {},
            "counts": {},
        }
    try:
        connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=2)
        try:
            check = connection.execute("PRAGMA quick_check").fetchone()
            tables: dict[str, int] = {}
            for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ):
                try:
                    tables[name] = int(connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0])
                except sqlite3.Error:
                    tables[name] = -1
            counts = _memory_counts(connection, tables)
        finally:
            connection.close()
    except sqlite3.Error as exc:
        return {
            "available": False,
            "integrity": "corrupt",
            "path": str(path),
            "message": f"The memory store cannot be read: {exc}",
            "tables": {},
            "counts": {},
        }
    ok = bool(check and str(check[0]).lower() == "ok")
    if not ok:
        # A store that fails the integrity check shows no number as live.
        counts = {}
    return {
        "available": ok,
        "integrity": "ok" if ok else "corrupt",
        "path": str(path),
        "message": "" if ok else "The SQLite integrity check did not return ok. Memory is not served.",
        "tables": tables,
        "counts": counts,
    }


@router.get("/memory/records")
def memory_records(
    q: str = "",
    limit: int = Query(50, ge=1, le=200),
    project_id: str = "",
) -> dict[str, Any]:
    """Read-only record list: the ids the page may ask to forget."""

    status = memory_status()
    if not status.get("available"):
        code = "memory_corrupt" if status.get("integrity") == "corrupt" else "memory_unavailable"
        raise SiteError(503, code, str(status.get("message") or "The memory store is not available."))
    scope: tuple[str, str] | None = None
    if project_id.strip():
        try:
            scope = visible_projects(project_id)
        except ValueError as exc:
            raise SiteError(400, "invalid_project", str(exc), field="project_id") from None
    where = "r.tombstoned = 0 AND r.status != 'tombstoned'"
    params: list[Any] = []
    if scope:
        if scope[0] == scope[1]:
            where += " AND r.project_id = ?"
            params.append(scope[0])
        else:
            where += " AND r.project_id IN (?, ?)"
            params.extend(scope)
    connection = sqlite3.connect(f"file:{_memory_path().as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        total = int(
            connection.execute(
                f"SELECT COUNT(*) FROM memory_record r WHERE {where}", params
            ).fetchone()[0]
        )
        rows = connection.execute(
            "SELECT r.id, r.kind, r.summary, r.raw_id, r.updated_at, "
            "substr(r.content, 1, 280) AS preview, "
            "(SELECT group_concat(rs.raw_id, ', ') FROM record_source rs WHERE rs.record_id = r.id) AS sources "
            f"FROM memory_record r WHERE {where} "
            "AND (? = '' OR lower(r.id) LIKE ? OR lower(COALESCE(r.summary, '')) LIKE ? "
            "OR lower(r.content) LIKE ?) ORDER BY r.updated_at DESC LIMIT ?",
            params + [q, f"%{q.lower()}%", f"%{q.lower()}%", f"%{q.lower()}%", limit],
        ).fetchall()
    except sqlite3.Error as exc:
        raise SiteError(503, "memory_corrupt", f"The record list cannot be read: {exc}") from None
    finally:
        connection.close()
    items = []
    for row in rows:
        item = dict(row)
        item["source"] = item.pop("sources") or item.get("raw_id") or "none"
        items.append(item)
    note = "Read only; delete needs the exact id typed." if total else "The store has no live record."
    line = (
        f"Project {scope[0]} plus the shared scope."
        if scope and scope[0] != scope[1]
        else ("Project shared." if scope else "All projects (admin view).")
    )
    return {
        "items": items, "total": total, "shown": len(items), "note": note,
        "project_id": scope[0] if scope else None,
        "shared": bool(scope), "line": line,
    }


@router.get("/memory/projects")
def memory_projects() -> dict[str, Any]:
    """The project labels the Memory page may choose, with live record counts."""

    status = memory_status()
    if not status.get("available"):
        code = "memory_corrupt" if status.get("integrity") == "corrupt" else "memory_unavailable"
        raise SiteError(503, code, str(status.get("message") or "The memory store is not available."))
    counts: dict[str, int] = {DEFAULT_PROJECT: 0, "shared": 0}
    connection = sqlite3.connect(f"file:{_memory_path().as_posix()}?mode=ro", uri=True)
    try:
        for project, count in connection.execute(
            "SELECT project_id, COUNT(*) FROM memory_record r WHERE "
            "r.tombstoned = 0 AND r.status != 'tombstoned' GROUP BY project_id"
        ):
            counts[str(project or DEFAULT_PROJECT)] = int(count)
        # A project may have graph rows and no live record yet; it still needs
        # to be selectable, because the graph is the page's other view.
        for (project,) in connection.execute("SELECT DISTINCT project_id FROM graph_node"):
            counts.setdefault(str(project or DEFAULT_PROJECT), 0)
    except sqlite3.Error as exc:
        raise SiteError(503, "memory_corrupt", f"The project list cannot be read: {exc}") from None
    finally:
        connection.close()
    order = [DEFAULT_PROJECT, "shared"] + sorted(set(counts) - {DEFAULT_PROJECT, "shared"})
    return {
        "items": [{"id": project, "records": counts.get(project, 0)} for project in order],
        "default": DEFAULT_PROJECT,
        "shared": "shared",
    }


@router.delete("/memory/records/{record_id}")
def memory_delete(
    record_id: str,
    request: Request,
    payload: dict[str, Any] | None = Body(default=None),
) -> dict[str, Any]:
    """Forget one record only after its exact id is typed as confirmation."""

    _mutation(request)
    confirm = str(_body(payload).get("confirm") or "")
    if confirm != record_id:
        raise SiteError(
            400,
            "confirm_required",
            f"Type the exact record id {record_id!r} to confirm. Nothing was deleted.",
            field="confirm",
            action="Copy the id from the record row and type it again.",
        )
    path = _memory_path()
    status = memory_status()
    if not status.get("available"):
        raise SiteError(503, "memory_unavailable", str(status.get("message") or "The store is not readable."))
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        row = connection.execute(
            "SELECT id, kind, raw_id, status, tombstoned, "
            "(SELECT group_concat(raw_id, ', ') FROM record_source WHERE record_id = memory_record.id) AS sources "
            "FROM memory_record WHERE id = ?",
            (record_id,),
        ).fetchone()
        if row is None or int(row["tombstoned"] or 0) or row["status"] == "tombstoned":
            raise SiteError(404, "unknown_record", f"No live memory record {record_id!r}.")
        lexical = int(connection.execute("SELECT COUNT(*) FROM doc WHERE record_id = ?", (record_id,)).fetchone()[0])
        vectors = int(connection.execute("SELECT COUNT(*) FROM vector_entry WHERE record_id = ?", (record_id,)).fetchone()[0])
        kind = str(row["kind"])
        source = str(row["sources"] or row["raw_id"] or "none")
    finally:
        connection.close()

    # One write transaction on the store itself. The memory package's
    # ``forget`` opens with ``open_memory``, which currently replays a schema
    # for an older store and can fail before the delete; the site must still be
    # able to remove a record. Keep the same observable rules: tombstone the
    # row, delete the doc (the FTS trigger removes the lexical arm), and delete
    # every vector arm for the id.
    connection = sqlite3.connect(path)
    try:
        connection.execute("BEGIN IMMEDIATE")
        live = connection.execute(
            "SELECT revision, meta, content_hash FROM memory_record "
            "WHERE id = ? AND tombstoned = 0 AND status != 'tombstoned'",
            (record_id,),
        ).fetchone()
        if live is None:
            connection.rollback()
            raise SiteError(404, "unknown_record", f"No live memory record {record_id!r}.")
        revision = int(live[0] or 0) + 1
        try:
            meta = json.loads(live[1] or "{}")
            if not isinstance(meta, dict):
                meta = {}
        except ValueError:
            meta = {}
        meta["tombstone_reason"] = "deleted from the Memory page"
        timestamp = now_iso()
        connection.execute("DELETE FROM doc WHERE record_id = ?", (record_id,))
        connection.execute("DELETE FROM record_signature WHERE record_id = ?", (record_id,))
        connection.execute("DELETE FROM record_source WHERE record_id = ?", (record_id,))
        connection.execute("DELETE FROM vector_entry WHERE record_id = ?", (record_id,))
        connection.execute(
            "UPDATE memory_record SET content = '', summary = NULL, status = 'tombstoned', "
            "tombstoned = 1, updated_at = ?, importance = 0.0, revision = ?, meta = ? WHERE id = ?",
            (timestamp, revision, json.dumps(meta), record_id),
        )
        connection.execute(
            "UPDATE record_revision SET content = NULL, summary = NULL "
            "WHERE record_id = ? AND revision < ?",
            (record_id, revision),
        )
        connection.execute(
            "INSERT INTO record_revision(record_id, revision, created_at, content, summary, "
            "confidence, reason, actor) VALUES (?, ?, ?, NULL, NULL, NULL, ?, 'site')",
            (record_id, revision, timestamp, "deleted from the Memory page"),
        )
        connection.commit()
        vectors_after = int(
            connection.execute("SELECT COUNT(*) FROM vector_entry WHERE record_id = ?", (record_id,)).fetchone()[0]
        )
        lexical_after = int(
            connection.execute("SELECT COUNT(*) FROM doc WHERE record_id = ?", (record_id,)).fetchone()[0]
        )
    except SiteError:
        raise
    except sqlite3.Error as exc:
        connection.rollback()
        raise SiteError(
            503, "memory_delete_failed", f"The record was not deleted: {type(exc).__name__}: {exc}"
        ) from None
    finally:
        connection.close()
    return {
        "removed": {
            "id": record_id,
            "kind": kind,
            "source": source,
            "lexical_rows": lexical,
            "vector_rows": vectors,
        },
        "after": {"lexical_rows": lexical_after, "vector_rows": vectors_after},
        "indexes_clear": lexical_after == 0 and vectors_after == 0,
        "message": f"Removed {record_id} ({kind}) from lexical and vector search. Source: {source}.",
    }


@router.get("/memory/graph")
def memory_graph(
    project_id: str = "",
    all_projects: bool = False,
    q: str = "",
    type: str = "",
    min_confidence: float = Query(0.0, ge=0.0, le=1.0),
    limit: int = Query(50, ge=1, le=500),
) -> dict[str, Any]:
    """One project plus shared, or the explicit all-projects admin view."""

    try:
        return site_graph.read_graph(
            _memory_path(),
            project_id=project_id,
            all_projects=all_projects,
            limit=limit,
            q=q,
            node_type=type,
            min_confidence=min_confidence,
        )
    except site_graph.GraphScopeError as exc:
        raise SiteError(
            400, "graph_scope", str(exc), field="project_id",
            action="Pass one project_id, or use all_projects=true only for an admin view.",
        ) from None
    except site_graph.GraphReadError as exc:
        status = memory_status()
        code = "memory_corrupt" if status.get("integrity") == "corrupt" else "graph_unavailable"
        raise SiteError(
            503, code, str(status.get("message") or exc),
            action="The snapshot is not readable; the page shows no rows and does not fall back to the whole store.",
        ) from None
    except FileNotFoundError:
        raise SiteError(
            503, "memory_unavailable", "The memory store is not there.",
            action="The path is listed on the Memory page; no rows are invented.",
        ) from None


@router.get("/memory/graph/{node_id}")
def memory_node(node_id: str) -> dict[str, Any]:
    status = memory_status()
    if not status.get("available"):
        raise SiteError(503, "memory_unavailable", str(status.get("message") or "The memory store is not available."))
    raise SiteError(404, "unknown_node", f"No graph node {node_id!r} is readable through this route yet.")


@router.get("/memory/contradictions")
def memory_contradictions(status: str = "") -> dict[str, Any]:
    if not memory_status().get("available"):
        raise SiteError(503, "memory_unavailable", "The memory store is not there, so no contradictions are shown.")
    return {"items": [], "status": status or "open", "note": "The rebuilt reader does not invent contradiction rows."}


@router.get("/memory/history")
def memory_history(kind: str = "") -> dict[str, Any]:
    if not memory_status().get("available"):
        raise SiteError(503, "memory_unavailable", "The memory store is not there, so no history is shown.")
    return {"items": [], "kind": kind or None}


@router.post("/memory/snapshot")
def memory_snapshot(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    raise SiteError(503, "snapshot_not_built", "A memory snapshot is not built in this pass.")


@router.post("/memory/captures")
def memory_capture(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    raise SiteError(503, "capture_not_built", "J-Space capture is not built in this pass.")


@router.get("/memory/captures/{job_id}")
def memory_capture_status(job_id: str) -> dict[str, Any]:
    raise SiteError(404, "unknown_capture", f"No capture named {job_id!r}.")


@router.get("/memory/captures/{job_id}/export")
def memory_capture_export(job_id: str) -> FileResponse:
    raise SiteError(404, "unknown_capture", f"No capture named {job_id!r}.")


@router.post("/memory/captures/{job_id}/cancel")
def memory_capture_cancel(job_id: str, request: Request) -> dict[str, Any]:
    _mutation(request)
    raise SiteError(404, "unknown_capture", f"No capture named {job_id!r}.")


@router.post("/memory/rag")
def memory_rag(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    raise SiteError(
        503, "rag_not_built",
        "The Graph RAG trace is not built in this pass. Nothing was run.",
    )


@router.get("/memory/rag/{trace_id}")
def memory_rag_status(trace_id: str) -> dict[str, Any]:
    raise SiteError(404, "unknown_trace", f"No RAG trace named {trace_id!r}.")


@router.post("/memory/rag/{trace_id}/cancel")
def memory_rag_cancel(trace_id: str, request: Request) -> dict[str, Any]:
    _mutation(request)
    raise SiteError(404, "unknown_trace", f"No RAG trace named {trace_id!r}.")


@router.get("/memory/rag/{trace_id}/export")
def memory_rag_export(trace_id: str) -> FileResponse:
    raise SiteError(404, "unknown_trace", f"No RAG trace named {trace_id!r}.")


# ---------------------------------------------------------------------- code
_CODE_EXCLUDES = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache",
    ".mypy_cache", "store", "vault", "runs", "exports", "checkpoints",
    "snapshots", "logs", "data", "site-packages",
}


def _code_root() -> Path:
    return config.PROJECT.resolve()


def _code_path(root_id: str, raw: str) -> Path:
    if root_id not in {"", "project"}:
        raise SiteError(404, "unknown_root", f"No code root named {root_id!r}.")
    relative = str(raw or "").replace("\\", "/").strip("/")
    if not relative:
        return _code_root()
    candidate = (_code_root() / relative).resolve()
    if not candidate.is_relative_to(_code_root()):
        raise SiteError(403, "unsafe_path", "That path is outside the project.")
    parts = set(candidate.relative_to(_code_root()).parts)
    if parts & _CODE_EXCLUDES:
        raise SiteError(403, "protected_path", "That folder is not open to the Code page.")
    return candidate


@router.get("/code/tree")
def code_tree(root_id: str = "project", path: str = "") -> dict[str, Any]:
    folder = _code_path(root_id, path)
    if not folder.is_dir():
        raise SiteError(404, "not_a_folder", f"{path!r} is not a folder.")
    items = []
    try:
        for item in sorted(folder.iterdir(), key=lambda child: (not child.is_dir(), child.name.lower())):
            if item.name in _CODE_EXCLUDES:
                continue
            try:
                if item.is_symlink():
                    continue
                items.append(
                    {
                        "name": item.name,
                        "path": item.relative_to(_code_root()).as_posix(),
                        "kind": "dir" if item.is_dir() else "file",
                        "bytes": item.stat().st_size if item.is_file() else None,
                    }
                )
            except OSError:
                continue
            if len(items) >= 500:
                break
    except OSError as exc:
        raise SiteError(403, "unreadable_folder", f"The folder cannot be read: {exc}") from None
    return {"root_id": "project", "path": folder.relative_to(_code_root()).as_posix(), "items": items}


@router.get("/code/file")
def code_file(root_id: str = "project", path: str = "", start: int = 0, count: int = 2000) -> dict[str, Any]:
    file = _code_path(root_id, path)
    if not file.is_file():
        raise SiteError(404, "not_a_file", f"{path!r} is not a file.")
    max_view = int(settings().get("code", {}).get("max_view_bytes") or 2_000_000)
    size = file.stat().st_size
    if size > max_view:
        raise SiteError(413, "too_large", f"The file is {size} bytes; the viewer limit is {max_view}.", field="path")
    try:
        text = file.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise SiteError(403, "unreadable_file", f"The file cannot be read: {exc}") from None
    max_edit = int(settings().get("code", {}).get("max_edit_bytes") or 200_000)
    lines = text.splitlines()
    first = max(0, int(start))
    last = min(len(lines), first + max(1, int(count)))
    return {
        "root_id": "project",
        "path": file.relative_to(_code_root()).as_posix(),
        "text": "\n".join(lines[first:last]),
        "start": first,
        "count": last - first,
        "lines": len(lines),
        "bytes": size,
        "sha256": file_sha256(file),
        "editable": size <= max_edit,
        "max_edit_bytes": max_edit,
    }


@router.put("/code/file")
def code_save(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    body = _body(payload)
    file = _code_path(str(body.get("root_id") or "project"), str(body.get("path") or ""))
    if not file.is_file():
        raise SiteError(404, "not_a_file", "Only an existing file can be saved from this page.")
    text = str(body.get("text") if body.get("text") is not None else "")
    raw = text.encode("utf-8")
    max_edit = int(settings().get("code", {}).get("max_edit_bytes") or 200_000)
    # The limit is on the file, not only on the new text: a file already above
    # the edit limit stays read-only even if the proposed replacement is tiny.
    if file.stat().st_size > max_edit:
        raise SiteError(
            413, "too_large",
            f"The file is {file.stat().st_size} bytes; the edit limit is {max_edit}.",
            field="path",
            action="Open it read-only, or raise the code edit limit in Settings.",
        )
    if len(raw) > max_edit:
        raise SiteError(413, "too_large", f"The edit is {len(raw)} bytes; the limit is {max_edit}.", field="text")
    expected = str(body.get("expected_sha256") or "")
    if not expected:
        raise SiteError(400, "missing_hash", "The editor needs the file's current sha256.", field="expected_sha256")
    actual = file_sha256(file)
    if expected != actual:
        raise SiteError(
            409, "conflict", "The file changed since it was opened. Reopen it before saving.",
            field="expected_sha256", details={"current_sha256": actual},
        )
    before = file.read_text(encoding="utf-8", errors="replace")
    temporary = file.with_suffix(file.suffix + ".site-tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, file)
    change = _record_change(file.relative_to(_code_root()).as_posix(), before, text)
    return {
        "path": file.relative_to(_code_root()).as_posix(),
        "sha256": file_sha256(file),
        "bytes": file.stat().st_size,
        "editable": file.stat().st_size <= max_edit,
        "change_id": change["id"],
    }


def _changes_dir() -> Path:
    return data_dir("code", "changes")


def _record_change(path: str, before: str, after: str) -> dict[str, Any]:
    identifier = f"chg-{time.strftime('%Y%m%d-%H%M%S')}-{token()[:4]}"
    record = {
        "id": identifier,
        "path": path,
        "before": before,
        "after": after,
        "created_at": now_iso(),
        "reverted": False,
    }
    write_json(_changes_dir() / f"{identifier}.json", record)
    return record


@router.get("/code/changes")
def code_changes(root_id: str = "project", limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
    if root_id not in {"", "project"}:
        raise SiteError(404, "unknown_root", f"No code root named {root_id!r}.")
    rows = []
    for path in sorted(_changes_dir().glob("*.json"), reverse=True)[:limit]:
        payload = read_json(path, {})
        if isinstance(payload, dict):
            rows.append(
                {
                    "id": payload.get("id"),
                    "path": payload.get("path"),
                    "created_at": payload.get("created_at"),
                    "reverted": payload.get("reverted"),
                    "added": _line_count(str(payload.get("after") or "")) - _line_count(str(payload.get("before") or "")),
                }
            )
    return {"items": rows}


def _line_count(text: str) -> int:
    return len(text.splitlines())


@router.get("/code/changes/{change_id}")
def code_change(change_id: str) -> dict[str, Any]:
    payload = read_json(_changes_dir() / f"{slug(change_id)}.json", None)
    if not isinstance(payload, dict):
        raise SiteError(404, "unknown_change", f"No change {change_id!r}.")
    return payload


@router.post("/code/revert")
def code_revert(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    body = _body(payload)
    if not body.get("confirm"):
        raise SiteError(400, "confirm_required", "Confirm the revert first.")
    change = code_change(str(body.get("change_id") or ""))
    if change.get("reverted"):
        raise SiteError(409, "already_reverted", "That change was already reverted.")
    file = _code_path("project", str(change.get("path") or ""))
    if not file.is_file():
        raise SiteError(404, "not_a_file", "The changed file is gone.")
    file.write_text(str(change.get("before") or ""), encoding="utf-8", newline="\n")
    change["reverted"] = True
    write_json(_changes_dir() / f"{change['id']}.json", change)
    return {**change, "reverted": True}


@router.post("/code/propose")
def code_propose(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    body = _body(payload)
    file = _code_path("project", str(body.get("path") or ""))
    if not file.is_file():
        raise SiteError(404, "not_a_file", "Choose an existing file.")
    instruction = str(body.get("instruction") or "").strip()
    if not instruction:
        raise SiteError(400, "empty_instruction", "Say what to change.", field="instruction")
    server = _running_server()
    port = int(server.get("port") or 8000)
    try:
        response = httpx.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={
                "model": server.get("model_id"),
                "messages": [
                    {"role": "system", "content": "Return the complete replacement file only."},
                    {"role": "user", "content": f"File: {file.name}\n\n{file.read_text(encoding='utf-8', errors='replace')}\n\nChange: {instruction}"},
                ],
                "temperature": 0.2,
                "max_tokens": 4096,
            },
            timeout=180,
        )
        text = response.json()["choices"][0]["message"]["content"]
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise SiteError(503, "server_unreachable", f"The local model did not answer: {type(exc).__name__}.") from None
    proposal_id = f"prop-{time.strftime('%Y%m%d-%H%M%S')}-{token()[:4]}"
    record = {
        "id": proposal_id,
        "path": file.relative_to(_code_root()).as_posix(),
        "text": str(text),
        "created_at": now_iso(),
        "model_id": server.get("model_id"),
    }
    write_json(data_dir("code", "proposals") / f"{proposal_id}.json", record)
    return JSONResponse(status_code=202, content=record)


@router.post("/code/apply")
def code_apply(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    body = _body(payload)
    if not body.get("confirm"):
        raise SiteError(400, "confirm_required", "Confirm the apply first.")
    proposal_id = str(body.get("proposal_id") or "")
    proposal = read_json(data_dir("code", "proposals") / f"{slug(proposal_id)}.json", None)
    if not isinstance(proposal, dict):
        raise SiteError(404, "unknown_proposal", f"No proposal {proposal_id!r}.")
    file = _code_path("project", str(proposal.get("path") or ""))
    if not file.is_file():
        raise SiteError(404, "not_a_file", "The file is gone.")
    before = file.read_text(encoding="utf-8", errors="replace")
    file.write_text(str(proposal.get("text") or ""), encoding="utf-8", newline="\n")
    return _record_change(file.relative_to(_code_root()).as_posix(), before, str(proposal.get("text") or ""))


@router.post("/code/tasks")
def code_task_create(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    raise SiteError(
        503, "code_task_not_built",
        "The multi-step code task with command approval is not built in this pass. Nothing was run.",
        action="Use Propose and Apply for a one-file change.",
    )


@router.get("/code/tasks/{task_id}")
def code_task_get(task_id: str) -> dict[str, Any]:
    raise SiteError(404, "unknown_task", f"No code task {task_id!r}.")


@router.post("/code/tasks/{task_id}/approve")
def code_task_approve(task_id: str, request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    raise SiteError(404, "unknown_task", f"No code task {task_id!r}.")


@router.post("/code/tasks/{task_id}/stop")
def code_task_stop(task_id: str, request: Request) -> dict[str, Any]:
    _mutation(request)
    raise SiteError(404, "unknown_task", f"No code task {task_id!r}.")


@router.post("/code/tasks/{task_id}/undo")
def code_task_undo(task_id: str, request: Request) -> dict[str, Any]:
    _mutation(request)
    raise SiteError(404, "unknown_task", f"No code task {task_id!r}.")


@router.get("/code/folders")
def code_folders() -> dict[str, Any]:
    return {"items": [{"id": "project", "name": "This project", "path": str(_code_root()), "writable": True}]}


# ---------------------------------------------------------------------- eval
def _fixed_eval_count() -> int:
    """The fixed set's real line count; never a hard-coded 300."""

    path = config.PROJECT / "data" / "eval" / "fixed_v2.jsonl"
    try:
        with path.open("r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return 0


def _eval_defaults() -> dict[str, Any]:
    models = _model_list()
    servable = next((item for item in models if item.get("servable")), None)
    server = serve_status()
    facts = site_llamacpp.facts()
    gguf = str(server.get("gguf") or facts.get("gguf") or "")
    gguf_name = Path(gguf).name if gguf else "GGUF model"
    gguf_model = {
        "id": str(server.get("model_id") or facts.get("alias") or "gguf"),
        "display_name": f"{gguf_name} (llama.cpp)",
        "status": "ready" if facts.get("ready") else "not ready",
        "usable": bool(facts.get("ready") and facts.get("gguf_exists")),
        "transport": "llamacpp",
        "gguf": gguf or None,
    }
    transport = str(server.get("engine") or ("pytorch" if servable else "llamacpp"))
    return {
        "models": models,
        "default_model": servable["id"] if servable else None,
        "gguf_model": gguf_model,
        "transport": transport,
        "transports": [
            {
                "id": "llamacpp",
                "label": "llama.cpp (GGUF)",
                "ready": bool(facts.get("ready") and facts.get("gguf_exists")),
                "model": gguf_model,
            },
            {
                "id": "pytorch",
                "label": "PyTorch",
                "ready": bool(servable),
                "models": models,
            },
        ],
        "suites": ["fixed", "evalscope"],
        "fixed": {
            "path": str(config.PROJECT / "data" / "eval" / "fixed_v2.jsonl"),
            "items": _fixed_eval_count(),
        },
        "limits": [100, 500, 1000, 5000],
        "contexts": [4096, 8192, 16384, 32768, 65536, 131072, 256000],
        "server": server,
        "card_busy": site_jobs.blocking(),
    }


@router.get("/eval/defaults")
def eval_defaults() -> dict[str, Any]:
    return _eval_defaults()


@router.post("/eval/preview")
def eval_preview(payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    body = _body(payload)
    suite = str(body.get("suite") or "fixed")
    if suite not in {"fixed", "evalscope"}:
        raise SiteError(400, "invalid_suite", "Suite must be fixed or evalscope.", field="suite")
    server = serve_status()
    transport = str(body.get("transport") or server.get("engine") or "")
    if not transport:
        transport = "pytorch" if _model_list(servable=True) else "llamacpp"
    if transport not in {"llamacpp", "pytorch"}:
        raise SiteError(400, "invalid_transport", "Transport must be llamacpp or pytorch.", field="transport")
    facts = site_llamacpp.facts()
    gguf = str(server.get("gguf") or facts.get("gguf") or "")
    if transport == "llamacpp":
        model_id = str(body.get("model_id") or server.get("model_id") or facts.get("alias") or "gguf").strip()
        model_ready = bool(facts.get("ready") and facts.get("gguf_exists"))
        model = {"id": model_id, "usable": model_ready, "display_name": Path(gguf).name if gguf else "GGUF model"}
        same = bool(server.get("running") and server.get("engine") == "llamacpp")
    else:
        model_id = str(body.get("model_id") or "").strip()
        if not model_id:
            raise SiteError(400, "missing_model", "Choose a model.", field="model_id")
        model = _model_or_error(model_id)
        model_ready = bool(model.get("usable"))
        same = bool(server.get("running") and server.get("model_id") == model["id"])
    blocking: list[str] = []
    if not model_ready:
        blocking.append("model is not ready")
    if not server.get("running"):
        blocking.append("no model server is running")
    elif not same:
        blocking.append(
            f"the running server is not this model on {transport}"
            if transport == "pytorch"
            else "the running server is not llama.cpp"
        )
    block = site_jobs.blocking()
    if block and block.get("kind") in {"train", "capture"}:
        blocking.append(f"the card is held by {block.get('kind')}")
    limit = int(body.get("limit") or 100)
    if suite == "fixed":
        limit = max(1, min(limit, 300))
    return {
        "model_id": model["id"],
        "transport": transport,
        "transport_label": "llama.cpp (GGUF)" if transport == "llamacpp" else "PyTorch",
        "gguf": gguf or None,
        "suite": suite,
        "limit": limit,
        "ctx": int(body.get("ctx") or 8192),
        "batch_size": int(body.get("batch_size") or 1),
        "seed": int(body.get("seed") or 42),
        "model_ready": model_ready,
        "server_ready": bool(server.get("running")),
        "same_model": same,
        "card_busy": bool(block),
        "blocking": blocking,
        "can_start": not blocking,
    }


def _eval_view(job: dict[str, Any]) -> dict[str, Any]:
    view = site_jobs.job_view(job)
    folder = Path(str(view["folder"]))
    result = read_json(folder / "result.json", None)
    if isinstance(result, dict):
        view["result"] = result
    job_config = read_json(folder / "config.json", None)
    if isinstance(job_config, dict):
        view["config"] = job_config
    return view


def _eval_finalize(
    job_id: str, folder: Path, report_path: Path, transport: str, model_id: str, gguf: str | None
) -> None:
    """Wait for the child, then write the transport beside its score."""

    job: dict[str, Any] = {}
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        try:
            job = site_jobs.load(job_id)
        except SiteError:
            return
        if job.get("state") in {"finished", "failed", "stopped"}:
            break
        time.sleep(0.5)
    report = read_json(report_path, None)
    result = {
        "transport": transport,
        "model_id": model_id,
        "gguf": gguf,
        "state": job.get("state"),
        "exit_code": (job.get("terminal") or {}).get("exit_code"),
        "score": (report or {}).get("score") if isinstance(report, dict) else None,
        "total": (report or {}).get("total") if isinstance(report, dict) else None,
        "summary": (report or {}).get("summary") if isinstance(report, dict) else None,
        "report": str(report_path) if report_path.is_file() else None,
    }
    write_json(folder / "result.json", result)


@router.post("/eval/jobs")
def eval_create(request: Request, payload: dict[str, Any] | None = Body(default=None)) -> dict[str, Any]:
    _mutation(request)
    body = _body(payload)
    preview = eval_preview(body)
    if not preview["server_ready"] or not preview["same_model"]:
        raise SiteError(
            409, "server_required",
            "Start the chosen model on the Serve page. The eval does not start a model of its own.",
            action="Open Serve, start the model, then try the eval again.",
        )
    if not preview["can_start"]:
        raise SiteError(409, "eval_blocked", "; ".join(preview["blocking"]), action="Clear the blocking item and preview again.")
    if preview["suite"] != "fixed":
        raise SiteError(
            503, "eval_not_built",
            "The EvalScope suite is not built in this pass. Nothing was run.",
            action="Choose the fixed suite.",
        )
    job_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(2).hex()}"
    folder = site_root() / "jobs" / job_id
    report_path = folder / "report.json"
    server = serve_status()
    base_url = str(server.get("proxy_url") or f"http://127.0.0.1:{server.get('port')}")
    fixed = config.PROJECT / "data" / "eval" / "fixed_v2.jsonl"
    command = [
        sys.executable,
        str(config.PROJECT / "scripts" / "run_eval.py"),
        "--base-url", base_url,
        "--eval", str(fixed),
        "--limit", str(preview["limit"]),
        "--greedy",
        "--out", str(report_path),
    ]
    config_payload = {
        "model_id": preview["model_id"],
        "transport": preview["transport"],
        "gguf": preview["gguf"],
        "suite": "fixed",
        "limit": preview["limit"],
        "ctx": preview["ctx"],
        "batch_size": preview["batch_size"],
        "seed": preview["seed"],
        "report": str(report_path),
    }
    job = site_jobs.create("eval", job_id=job_id, config_payload=config_payload, command=command)
    site_jobs.start(job_id)
    threading.Thread(
        target=_eval_finalize,
        args=(job_id, folder, report_path, preview["transport"], preview["model_id"], preview["gguf"]),
        daemon=True,
        name=f"eval-result-{job_id}",
    ).start()
    return JSONResponse(status_code=202, content=_eval_view(site_jobs.load(job_id)))


@router.get("/eval/jobs")
def eval_jobs(limit: int = Query(50, ge=1, le=200), cursor: str = "") -> dict[str, Any]:
    rows = [_eval_view(row) for row in site_jobs.list_jobs("eval", limit)]
    return {"items": rows}


@router.get("/eval/jobs/{job_id}")
def eval_job(job_id: str) -> dict[str, Any]:
    job = site_jobs.load(job_id)
    if job.get("kind") != "eval":
        raise SiteError(404, "unknown_eval", f"No eval job {job_id!r}.")
    return _eval_view(job)


@router.post("/eval/jobs/{job_id}/stop")
def eval_stop(job_id: str, request: Request) -> dict[str, Any]:
    _mutation(request)
    job = site_jobs.load(job_id)
    if job.get("kind") != "eval":
        raise SiteError(404, "unknown_eval", f"No eval job {job_id!r}.")
    return _eval_view(site_jobs.stop(job_id))


@router.get("/eval/dashboard")
def eval_dashboard() -> dict[str, Any]:
    jobs = site_jobs.list_jobs("dashboard", 1)
    if jobs:
        return {"running": jobs[0].get("state") in {"running", "starting", "adopted"}, "job": site_jobs.job_view(jobs[0])}
    return {"running": False, "job": None, "configured": bool(config.EVALSCOPE and config.EVALSCOPE.is_dir())}


@router.post("/eval/dashboard")
def eval_dashboard_start(request: Request) -> dict[str, Any]:
    _mutation(request)
    raise SiteError(
        503, "evalscope_missing",
        "The EvalScope dashboard is not built in this pass. No process was started.",
    )


@router.delete("/eval/dashboard")
def eval_dashboard_stop(request: Request) -> dict[str, Any]:
    _mutation(request)
    raise SiteError(404, "not_running", "No EvalScope dashboard was started by this site.")
