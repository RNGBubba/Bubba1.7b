"""FastAPI entry point for the local Bubba trainer dashboard."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import psutil
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from trainer import internals as capture_events
from trainer import rag_trace

from . import (
    chat,
    chatview,
    codeguard,
    codetask,
    codeview,
    config,
    datasets,
    evalpage,
    evalscope,
    fixed_eval,
    history,
    internals,
    jobs,
    locations,
    metrics,
    overview,
    runform,
    serving,
    snapshots,
)
from .site_api import router as site_router
from .site_store import SiteError
from .schemas import (
    ChatNew,
    ChatSave,
    ChatTurn,
    CodeApply,
    CodeApprove,
    CodePropose,
    CodeRevert,
    CodeSave,
    CodeStart,
    DatasetDownload,
    DatasetImport,
    DatasetPreview,
    DoctorRun,
    DownloadAll,
    ExportRequest,
    JSpaceCapture,
    PathSetting,
    RagTrace,
    RunConfig,
    ServingEngine,
    ServingGguf,
    ServingStart,
    TargetGoal,
)

LOG = logging.getLogger("trainwebsite.main")

# Metadata calls hit the Hub; the preview and info panels used to fire one per
# keystroke. A small per-client window keeps the API process responsive (TW-12).
_RATE_LOCK = threading.Lock()
_RATE: dict[str, list[float]] = {}
_RATE_WINDOW = 10.0
_RATE_MAX = 20


def _rate_limit(request: Request) -> None:
    client = request.client.host if request.client else "local"
    now = time.monotonic()
    with _RATE_LOCK:
        hits = [stamp for stamp in _RATE.get(client, []) if now - stamp < _RATE_WINDOW]
        if len(hits) >= _RATE_MAX:
            raise HTTPException(status_code=429, detail="too many metadata requests; wait a moment")
        hits.append(now)
        _RATE[client] = hits


@asynccontextmanager
async def lifespan(_: FastAPI):
    config.ensure_dirs()
    jobs.trainer.cleanup_stale()
    jobs.exporter.cleanup_stale()
    jobs.internals.cleanup_stale()
    datasets.cleanup_stale_jobs()
    datasets.ensure_worker()
    # The rebuilt site's jobs recover separately from the old run store.  A
    # live child is adopted; a dead one is reported failed or stopped.
    from . import site_jobs

    site_jobs.recover()
    # One inference server at most: a console that starts kills the child its
    # predecessor left behind, and a console that stops takes the child with it.
    serving.manager.cleanup_stale()
    try:
        yield
    finally:
        serving.manager.stop_if_owned()


app = FastAPI(title="TrainWebsite", version=config.VERSION, lifespan=lifespan)

# The fresh page surface is registered before the old page routes, so a page
# name that exists in both places resolves to the rebuilt page.  The old files
# stay on disk for the carried-over tests but are no longer the site's pages.
SITE_WEB = config.WEB / "site"


@app.get("/", response_class=FileResponse)
def site_start() -> FileResponse:
    return FileResponse(SITE_WEB / "index.html")


for _page in ("train", "serve", "chat", "code", "memory", "eval", "settings"):

    def _site_page(_path: str = _page) -> FileResponse:
        return FileResponse(SITE_WEB / "index.html")

    app.add_api_route(f"/{_page}", _site_page, methods=["GET"], response_class=FileResponse)


@app.get("/favicon.ico", include_in_schema=False)
def site_favicon() -> Response:
    return Response(status_code=204)


# Flatten the router: FastAPI 0.165 keeps an ``_IncludedRouter`` wrapper that
# has no ``path`` attribute, and the carried tests read ``app.routes`` path by
# path.  Adding the APIRoute objects directly keeps that public shape.
for _route in site_router.routes:
    app.router.routes.append(_route)
if SITE_WEB.is_dir():
    app.mount("/site", StaticFiles(directory=str(SITE_WEB), html=True), name="site")


def _error_body(message: str, kind: str, code: str) -> dict[str, Any]:
    """The same envelope the inference server uses (T-10).

    ``detail`` stays as an alias because the dashboard already reads it.
    """

    return {"error": {"message": message, "type": kind, "code": code}, "detail": message}


@app.exception_handler(HTTPException)
async def _http_error(_: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_body(str(exc.detail), "invalid_request_error", f"http_{exc.status_code}"),
    )


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # The rebuilt API keeps its one shape and its 400 mapping even when FastAPI
    # rejects a query value before the route runs.  Old routes keep their old
    # 422 envelope for the carried tests.
    if request.url.path.startswith("/api/v2"):
        from .site_store import SiteError, request_id

        errors = exc.errors()
        first = errors[0] if errors else {}
        location = first.get("loc") or ()
        field = str(location[-1]) if location else None
        error = SiteError(
            400,
            "validation_error",
            "A value in this request is not valid.",
            action="Use a whole number inside the shown range.",
            field=field,
            details={"errors": errors[:3]},
        )
        return JSONResponse(status_code=400, content=error.payload(request_id()))
    return JSONResponse(
        status_code=422,
        content=_error_body("request body is invalid", "invalid_request_error", "validation_error"),
    )


@app.exception_handler(SiteError)
async def _site_error(_: Request, exc: SiteError) -> JSONResponse:
    """The rebuilt site's one error shape."""

    from .site_store import request_id

    return JSONResponse(status_code=exc.status, content=exc.payload(request_id()))


# --------------------------------------------------------------------- system
@app.get("/api/health")
def health() -> dict[str, Any]:
    gpu = metrics.gpu_stats()
    return {
        "ok": True,
        "version": config.VERSION,
        "cuda": gpu is not None,
        "gpu": gpu.get("name") if gpu else None,
        "active_run": jobs.trainer.active(),
    }


@app.get("/api/models")
def models() -> dict[str, Any]:
    items = config.model_registry()
    usage = metrics.model_usage()
    empty = {"tokens": 0, "steps": 0, "runs": 0, "last_trained_at": None}
    for item in items:
        item["usage"] = usage.get(item.get("id")) or usage.get(item.get("folder")) or dict(empty)
        # The picker shows the same carried-forward tokens and steps as the
        # Server and Chat cards, from the one helper they share.
        item["training"] = serving.training_facts(Path(item["path"]))
    return {"items": items}


@app.get("/api/gpu")
def gpu() -> dict[str, Any]:
    return metrics.gpu_stats() or {}


# ------------------------------------------------------------------ benchmarks
@app.get("/api/evalscope/reports")
def evalscope_reports() -> dict[str, Any]:
    """The EvalScope reports on disk. Read only: a run is a command, not a button."""

    return evalscope.reports()


@app.get("/api/fixed-eval/reports")
def fixed_eval_reports() -> dict[str, Any]:
    """The fixed-eval reports: score, noise band, set size and seeds. Read only."""

    return fixed_eval.reports()


# ---------------------------------------------------------------------- doctor
@app.get("/api/doctor")
def doctor_state() -> dict[str, Any]:
    if jobs.doctor.running():
        return {"available": False, "running": True}
    payload = config.read_json(config.DOCTOR_PATH, None)
    if not isinstance(payload, dict):
        return {"available": False, "running": False}
    payload = dict(payload)
    payload["available"] = True
    payload["running"] = False
    return payload


@app.post("/api/doctor")
def run_doctor(request: Request, body: DoctorRun | None = None) -> dict[str, Any]:
    config.require_mutation(request)
    active = jobs.trainer.active()
    if active:
        raise HTTPException(
            status_code=409,
            detail=f"run {active} is using the GPU; stop it before running the doctor",
        )
    # ``model`` is optional: without it the doctor keeps its v1 default. With a
    # folder name or a model id it tests that export, so v2 can be checked too.
    model = (body.model if body else "") or ""
    jobs.doctor.start(model or None)
    return {"started": True, "model": model or None}


# ------------------------------------------------------------------------ runs
@app.get("/api/runs")
def list_runs() -> dict[str, Any]:
    return {"items": metrics.list_runs()}


@app.get("/api/overview")
def overview_data(run_id: str | None = Query(None, max_length=80)) -> dict[str, Any]:
    """The Overview numbers: one token count, the pace, the settings and the rest."""

    return overview.data(run_id)


@app.get("/api/processes")
def list_processes() -> dict[str, Any]:
    """Our own python processes, so nobody has to hunt in Task Manager.

    ``training`` holds any process running trainer/train.py with the run id and
    step it reached; ``helpers`` holds the export, doctor and serving children
    the console starts. Stopping one goes through ``/api/processes/{pid}/stop``.
    """

    training: list[dict[str, Any]] = []
    helpers: list[dict[str, Any]] = []
    root = str(config.PROJECT)
    # The venv's python.exe starts the real interpreter as a child with the same
    # command line, so one command would otherwise be listed twice. Keep the
    # parent: stopping it kills the pair.
    pairs: dict[int, str] = {}
    for process in psutil.process_iter(["pid", "ppid", "cmdline"]):
        pairs[process.info["pid"]] = " ".join(
            str(part) for part in (process.info.get("cmdline") or [])
        )
    for process in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        args = " ".join(str(part) for part in (process.info.get("cmdline") or []))
        if "python" not in str(process.info.get("name") or "").lower():
            continue
        if root not in args and "trainer" not in args:
            continue
        parent_command = pairs.get(int(process.info.get("ppid") or 0), "")
        if parent_command and parent_command == args:
            continue
        run_id = None
        parts = str(process.info.get("cmdline") or [])
        if isinstance(parts, str):
            parts = parts.split()
        for index, part in enumerate(parts):
            if part == "--config" and index + 1 < len(parts):
                run_id = os.path.basename(os.path.dirname(str(parts[index + 1])))
        step = None
        state = None
        if run_id:
            try:
                status = metrics.read_status(run_id)
                step, state = status.get("step"), status.get("state")
            except Exception:  # noqa: BLE001 - a missing run is not an error here
                pass
        item = {
            "pid": process.info["pid"],
            "started": process.info.get("create_time"),
            "command": args[:240],
            "run_id": run_id,
            "step": step,
            "state": state,
        }
        (training if "trainer/train.py" in args or "trainer\\train.py" in args else helpers).append(
            item
        )
    return {"training": training, "helpers": helpers}


@app.post("/api/processes/{pid}/stop")
def stop_process(pid: int, request: Request) -> dict[str, Any]:
    """Stop one of our python processes by pid, and nothing else."""

    config.require_mutation(request)
    listed = list_processes()
    known = {item["pid"] for item in listed["training"] + listed["helpers"]}
    if pid not in known:
        raise HTTPException(status_code=404, detail=f"pid {pid} is not one of our processes")
    config.kill_tree(pid)
    return {"stopped": pid}


@app.get("/api/run-form/defaults")
def run_form_defaults() -> dict[str, Any]:
    """The real RAM of this machine and the batch the last run used."""

    return runform.defaults()


@app.post("/api/runs")
def create_run(body: RunConfig, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    model_path, model = config.resolve_model(body.model)
    dataset = datasets.by_id(body.dataset_id)
    payload = body.model_dump()
    # A 7B Mixture-of-Experts in bf16 is 14 GB, and this card holds 12 GB. The
    # experts go to int8 and the run trains the attention, which is the only
    # shape that fits. The choice is recorded in the run config, not hidden.
    if not payload.get("expert_lora_r") and int(model.get("params") or 0) >= 6_000_000_000:
        payload["expert_lora_r"] = 0
        payload["expert_lora_alpha"] = 0
        payload["expert_lora_int8"] = True
        payload["expert_host_quantise"] = True
    payload.update(
        {
            "model_path": str(model_path),
            "model_folder": model_path.name,
            "model_label": model.get("label"),
            "model_hash": model.get("hash"),
            # An imported folder is read where it is; a download from the shard
            # folder. One lookup, so the Start page needs no special step.
            "dataset_path": str(datasets.dataset_root(body.dataset_id)),
            "dataset_repo": dataset.get("repo"),
            "dataset_rows": dataset.get("rows"),
            "dataset_format": dataset.get("trainer_format") or dataset.get("format"),
            "dataset_imported": bool(dataset.get("imported")),
            # The dashboard and trainer use these only for an honest epoch
            # warning. They are estimates, not a replacement for tokens_seen.
            "dataset_estimated_tokens": dataset.get("estimated_tokens"),
            "dataset_train_tokens": dataset.get("train_tokens"),
            "dataset_train_rows": dataset.get("train_rows"),
            "dataset_eval_rows": dataset.get("eval_rows"),
            "model_untrained": bool(model.get("untrained")),
            "name": body.name.strip()
            or f"{model.get('label') or model_path.name} · "
            f"{dataset.get('repo') or dataset.get('name') or body.dataset_id}",
        }
    )
    run_id = jobs.trainer.start(payload)
    return {"id": run_id, "status": metrics.read_status(run_id)}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    folder = config.run_dir(run_id)
    if not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")
    cfg = metrics.read_config(run_id)
    usage = metrics.model_usage()
    model_key = str(cfg.get("model") or cfg.get("model_folder") or "").strip()
    model_usage = usage.get(model_key) or usage.get(str(cfg.get("model_folder") or "").strip())
    model_usage = dict(model_usage or {"tokens": 0, "steps": 0, "runs": 0, "last_trained_at": None})
    # ``tokens`` stays our own half for the maths; ``tokens_total`` is the one
    # number the pages print: base training plus every run of this model.
    try:
        model_usage["tokens_total"] = snapshots.base_tokens(model_key)
    except Exception:  # noqa: BLE001 - a missing folder is not a failed page
        model_usage.setdefault("tokens_total", int(model_usage.get("tokens") or 0))
    return {
        "config": cfg,
        "status": metrics.read_status(run_id),
        "summary": metrics.summary(run_id),
        "checkpoints": metrics.checkpoints(run_id),
        "usage": metrics.run_usage(run_id),
        "model_usage": model_usage,
    }


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    jobs.trainer.stop(run_id)
    return {"ok": True, "state": metrics.read_status(run_id).get("state")}


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str, request: Request) -> dict[str, Any]:
    """Remove a run folder. An active run is refused with a 409."""

    config.require_mutation(request)
    return jobs.delete_run(run_id)


@app.get("/api/runs/{run_id}/metrics")
def run_metrics(
    run_id: str,
    since: int = Query(default=0, ge=0),
    offset: int = Query(default=0, ge=0),
    tail: bool = True,
) -> dict[str, Any]:
    """Metrics records. ``tail=false`` pages from ``offset`` (TW-33)."""

    folder = config.run_dir(run_id)
    if not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")
    # TW-11: the size before the read is the byte offset the stream should use,
    # so no record written after this response is lost.
    stream_offset = metrics.file_size(run_id, "metrics.jsonl")
    return {
        "items": metrics.read_metrics(run_id, since, offset=offset, tail=tail),
        "offset": stream_offset,
    }


@app.get("/api/runs/{run_id}/log")
def run_log(
    run_id: str,
    offset: int = Query(default=0, ge=0),
    tail: bool = Query(default=False),
) -> dict[str, Any]:
    folder = config.run_dir(run_id)
    if not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")
    text, new_offset = metrics.read_log(run_id, offset, tail=tail)
    return {"text": text, "offset": new_offset}


@app.get("/api/runs/{run_id}/checkpoints")
def run_checkpoints(run_id: str) -> dict[str, Any]:
    folder = config.run_dir(run_id)
    if not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")
    return {"items": metrics.checkpoints(run_id)}


def event_offsets(
    run_id: str, metrics_offset: int | None, log_offset: int | None
) -> tuple[int, int]:
    """Where the live stream starts (TW-11).

    A caller that already has history passes the byte offsets it holds, so the
    bytes written between that read and the stream opening are not lost. With
    no offset, the stream starts at the current end (the old behaviour).
    """

    start_metrics = (
        metrics.file_size(run_id, "metrics.jsonl")
        if metrics_offset is None
        else max(0, int(metrics_offset))
    )
    start_log = (
        metrics.file_size(run_id, "train.log") if log_offset is None else max(0, int(log_offset))
    )
    return start_metrics, start_log


@app.get("/api/runs/{run_id}/events")
async def run_events(
    run_id: str,
    request: Request,
    metrics_offset: int | None = Query(default=None, ge=0),
    log_offset: int | None = Query(default=None, ge=0),
) -> StreamingResponse:
    if not (config.run_dir(run_id) / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")

    async def stream():
        # TW-11: start where the page already is when it says so; otherwise start
        # at the current end so a long run is not replayed on every reconnect.
        metrics_cursor, log_cursor = event_offsets(run_id, metrics_offset, log_offset)
        last_status: str | None = None
        ticks = 0
        yield "retry: 3000\n\n"
        while True:
            if await request.is_disconnected():
                break
            try:
                items, metrics_cursor = metrics.read_metrics_since(run_id, metrics_cursor)
                for item in items:
                    yield config.sse("metrics", item)
                text, log_cursor = metrics.read_log(run_id, log_cursor)
                if text:
                    yield config.sse("log", {"text": text, "offset": log_cursor})
                status = metrics.read_status(run_id)
                serialised = json.dumps(status, sort_keys=True, default=str)
                if serialised != last_status:
                    last_status = serialised
                    yield config.sse("status", status)
                if ticks % 2 == 0:
                    gpu_payload = metrics.gpu_stats()
                    if gpu_payload:
                        yield config.sse("gpu", gpu_payload)
            except Exception:  # noqa: BLE001 - keep the stream alive
                # Log the real fault, send a fixed message with a reference, and
                # back off so a broken run cannot spin the loop (T-11).
                ref = secrets.token_hex(4)
                LOG.exception("event stream failed (ref %s)", ref)
                yield config.sse("error", {"message": f"stream error (ref {ref})"})
                await asyncio.sleep(min(10.0, 1.2 * (2 ** min(ticks, 3))))
            ticks += 1
            yield ": ping\n\n"
            await asyncio.sleep(1.2)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/runs/{run_id}/export")
def export_state(run_id: str) -> dict[str, Any]:
    folder = config.run_dir(run_id)
    if not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="run not found")
    return metrics.export_state(run_id)


@app.get("/api/exports/{run_id}/serve-command")
def export_serve_command(run_id: str) -> dict[str, Any]:
    """The exact command that serves this run's merged export (TW-25, TW-28).

    Declared before the file route so ``serve-command`` is not read as a file
    name. Nothing is started: the console prints the command and the user runs it.
    """

    config.run_dir(run_id)  # validates the id
    base = (config.OUT_EXPORTS / run_id).resolve()
    folder = (base / "merged").resolve()
    if not folder.is_relative_to(base) or not (folder / "config.json").is_file():
        raise HTTPException(status_code=404, detail="no merged export for this run")
    return {
        "path": str(folder),
        "command": config.serve_command(folder),
        "verified": (folder / "manifest.json").is_file(),
    }


@app.get("/api/exports/{run_id}/{file_path:path}")
def export_file(run_id: str, file_path: str) -> FileResponse:
    config.run_dir(run_id)  # validates the id
    base = (config.OUT_EXPORTS / run_id).resolve()
    target = (base / file_path).resolve()
    if not target.is_relative_to(base) or not target.is_file():
        raise HTTPException(status_code=404, detail="export file not found")
    return FileResponse(target, filename=target.name)


@app.post("/api/runs/{run_id}/export")
def start_export(run_id: str, body: ExportRequest, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    active = jobs.trainer.active()
    if active:
        raise HTTPException(
            status_code=409,
            detail=f"run {active} is still active; stop it before exporting",
        )
    jobs.exporter.start(run_id, body.kind, body.quant, body.checkpoint, body.overwrite)
    return {"job_id": f"{run_id}:{body.kind}"}


# -------------------------------------------------------------------- datasets
@app.get("/api/datasets")
def dataset_list() -> dict[str, Any]:
    return {"items": datasets.installed()}


@app.get("/api/datasets/search")
def dataset_search(q: str = "", limit: int = Query(default=20, ge=1, le=50)) -> dict[str, Any]:
    return {"items": datasets.search(q, limit)}


@app.get("/api/datasets/info")
def dataset_info(repo: str, request: Request) -> dict[str, Any]:
    _rate_limit(request)
    return datasets.info(repo)


@app.post("/api/datasets/preview")
def dataset_preview(body: DatasetPreview, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    _rate_limit(request)
    return datasets.preview(body)


@app.post("/api/datasets/download")
def dataset_download(body: DatasetDownload, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    active = jobs.trainer.dataset_in_use(datasets.dataset_slug(body.repo, body.config, body.split))
    if active:
        raise HTTPException(
            status_code=409,
            detail=f"run {active} is training on this dataset; stop it before replacing the data",
        )
    job_id = datasets.start_download(body)
    return {"job_id": job_id}


@app.get("/api/datasets/jobs")
def dataset_jobs(include_stale: bool = False) -> dict[str, Any]:
    return {"items": datasets.list_jobs(include_stale=include_stale)}


@app.post("/api/datasets/jobs/{job_id}/cancel")
def dataset_cancel(job_id: str, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return datasets.cancel(job_id)


@app.post("/api/datasets/download-all")
def dataset_download_all(body: DownloadAll, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    active = jobs.trainer.active()
    if active:
        in_use = metrics.read_config(active).get("dataset_id")
        planned = {
            datasets.dataset_slug(entry["repo"], entry.get("config"), entry["split"])
            for entry in config.FIVE_DATASETS
        }
        if in_use in planned:
            raise HTTPException(
                status_code=409,
                detail=f"run {active} is training on one of these datasets; stop it before replacing the data",
            )
    ids = datasets.download_all(body.mode, body.rows)
    return {"jobs": ids}


@app.delete("/api/datasets/{dataset_id}")
def dataset_delete(dataset_id: str, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    # Check every non-terminal run's LOCK, not only the one this server started:
    # a trainer launched before the check still holds the shard paths (TW-13).
    active = jobs.trainer.dataset_in_use(dataset_id)
    if active:
        raise HTTPException(
            status_code=409,
            detail=f"run {active} is training on this dataset; stop it before deleting the data",
        )
    return datasets.delete(dataset_id) or {"ok": True}


@app.get("/api/datasets/scan")
def dataset_scan(path: str = "") -> dict[str, Any]:
    """What a folder holds, before it is registered. Writes nothing."""

    return datasets.scan_folder(path)


@app.post("/api/datasets/import")
def dataset_import(body: DatasetImport, request: Request) -> dict[str, Any]:
    """Register a folder the owner already has, in place (never copied)."""

    config.require_mutation(request)
    return datasets.import_folder(body.path, body.name, body.text_field)


@app.get("/api/datasets/space")
def dataset_space(
    repo: str = "",
    config_name: str = Query(default="", alias="config"),
    split: str = "train",
    rows: int = 0,
    full: bool = False,
) -> dict[str, Any]:
    """The size a download needs, against the free space on its drive."""

    return datasets.space_check(repo or None, config_name or None, split, rows or None, full)


@app.get("/api/paths")
def paths_status() -> dict[str, Any]:
    """Every big folder, whether it is there, how much is in it and how much is free."""

    return locations.status()


@app.post("/api/paths")
def paths_save(body: PathSetting, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    try:
        return locations.set_path(body.key, body.path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ------------------------------------------------------------------- internals
# Phase 0/1 of TrainWebsiteExpansion.md: read-only views over a snapshot of the
# memory store. Nothing here opens store/ and nothing here touches the GPU.
_AS_OF = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?)?(Z|[+-]\d{2}:?\d{2})?$")


def _internals_failure(exc: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail=f"memory snapshot unavailable: {exc}")


def _internal_read(call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run a read against the snapshot and turn a failure into one envelope."""

    try:
        return call()
    except (FileNotFoundError, OSError, sqlite3.Error) as exc:
        LOG.warning("internals read failed: %s", exc)
        raise _internals_failure(exc) from exc


@app.get("/api/internals/status")
def internals_status() -> dict[str, Any]:
    payload = internals.status()
    payload["trainer"] = {"active": jobs.trainer.active()}
    # The manager knows whether a capture can run now, and why not when it cannot.
    payload["views"]["jspace"] = jobs.internals.availability()
    # A trace only reads a copy of the store, so this view is available whenever
    # the store is; the payload adds its size and the kept-trace count.
    payload["views"]["rag"] = rag_trace.availability()
    if not payload["store"]["present"]:
        raise HTTPException(
            status_code=503, detail=str(payload.get("error") or "memory store not found")
        )
    return payload


@app.post("/api/internals/snapshot")
def internals_snapshot(request: Request) -> dict[str, Any]:
    """Copy the store again. The only write is the throwaway copy."""

    config.require_mutation(request)
    try:
        return internals.refresh()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, sqlite3.Error) as exc:
        raise _internals_failure(exc) from exc


@app.get("/api/internals/graph")
def internals_graph(
    types: str = "",
    as_of: str | None = None,
    limit: int = Query(default=500, ge=1, le=2000),
    expired: bool = True,
) -> dict[str, Any]:
    wanted = [item for item in re.split(r"[,\s]+", types.strip()) if item]
    stamp = (as_of or "").strip() or None
    if stamp is not None and not _AS_OF.fullmatch(stamp):
        raise HTTPException(
            status_code=400,
            detail="as_of must be an ISO-8601 date or timestamp, e.g. 2026-12-08",
        )
    return _internal_read(
        lambda: internals.graph(types=wanted, as_of=stamp, limit=limit, include_expired=expired)
    )


@app.get("/api/internals/graph/node/{node_id}")
def internals_node(node_id: str) -> dict[str, Any]:
    try:
        return internals.node_detail(node_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="unknown node") from exc
    except (FileNotFoundError, OSError, sqlite3.Error) as exc:
        raise _internals_failure(exc) from exc


@app.get("/api/internals/contradictions")
def internals_contradictions(
    status: str = "disputed",
    limit: int = Query(default=200, ge=1, le=1000),
) -> dict[str, Any]:
    label = (status or "").strip() or "all"
    return _internal_read(lambda: internals.contradictions(label, limit))


# ------------------------------------------------------- internals: J-Space
# Phase 3/4 of TrainWebsiteExpansion.md. The job manager starts one short
# subprocess that owns the model; this process never loads a model itself.
@app.post("/api/internals/jspace/capture", status_code=202)
def internals_jspace_capture(body: JSpaceCapture, request: Request) -> dict[str, Any]:
    """Start one capture. 409 while a run or another capture holds the GPU."""

    config.require_mutation(request)
    job_id = jobs.internals.start(body.model_dump())
    return {"job_id": job_id}


@app.get("/api/internals/jspace/jobs")
def internals_jspace_jobs() -> dict[str, Any]:
    return {"items": jobs.internals.jobs()}


@app.get("/api/internals/jspace/jobs/{job_id}")
def internals_jspace_job(job_id: str) -> dict[str, Any]:
    return jobs.internals.job(job_id)


@app.post("/api/internals/jspace/jobs/{job_id}/cancel")
def internals_jspace_cancel(job_id: str, request: Request) -> dict[str, Any]:
    """Stop one capture now and remove its folder. A finished one is left alone."""

    config.require_mutation(request)
    return jobs.internals.stop(job_id)


@app.get("/api/internals/jspace/jobs/{job_id}/export")
def internals_jspace_export(job_id: str) -> FileResponse:
    """Download a finished capture's ``result.json`` under a clear name."""

    path, name = jobs.internals.export_path(job_id)
    return FileResponse(path, media_type="application/json", filename=name)


@app.get("/api/internals/jspace/jobs/{job_id}/events")
async def internals_jspace_events(
    job_id: str,
    request: Request,
    offset: int = Query(default=0, ge=0),
) -> StreamingResponse:
    """Replay a capture's events, then follow it until ``done`` or ``error``.

    ``offset`` is a byte offset into ``events.jsonl``; the default 0 replays the
    whole capture, so a reload after ``done`` still shows every layer.
    """

    # Validate before the stream opens: an unknown id must be a 404, not an
    # endless error stream. ``job()`` raises it.
    jobs.internals.job(job_id)
    path = jobs.internals.events_path(job_id)

    async def stream():
        cursor = offset
        ticks = 0
        idle = 0
        yield "retry: 3000\n\n"
        while True:
            if await request.is_disconnected():
                break
            try:
                items, cursor = capture_events.read_events(path, cursor)
                finished = False
                for item in items:
                    yield config.sse(str(item.get("event") or "message"), item)
                    if item.get("event") in {"done", "error"}:
                        finished = True
                if finished:
                    break
                idle = 0 if items else idle + 1
                # A capture killed before it wrote its last event must not leave
                # the page waiting forever.
                if idle >= 5 and not jobs.internals.running():
                    try:
                        record = jobs.internals.job(job_id)
                    except HTTPException:
                        # A stopped capture has no folder left, by design.
                        yield config.sse(
                            "error",
                            {
                                "message": (
                                    "the capture was stopped and its folder was removed; "
                                    "nothing is left to read."
                                )
                            },
                        )
                        break
                    state = str(record.get("state") or "unknown")
                    if state in {"completed", "finished", "failed", "stopped"}:
                        yield config.sse(
                            "error",
                            {
                                "message": (
                                    "the capture ended without a result; "
                                    f"state={state}. See data/internals/jobs for the log."
                                )
                            },
                        )
                        break
            except Exception:  # noqa: BLE001 - keep the stream alive
                ref = secrets.token_hex(4)
                LOG.exception("capture stream failed (ref %s)", ref)
                yield config.sse("error", {"message": f"stream error (ref {ref})"})
                await asyncio.sleep(1.2)
            ticks += 1
            if ticks % 4 == 0:
                yield ": ping\n\n"
            await asyncio.sleep(0.4)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ------------------------------------------------------- internals: Graph RAG
# Phase 2 of TrainWebsiteExpansion.md. The trace runs the production retrieval
# path against a throwaway copy of the store, so it writes nothing to store/ and
# can run while a training run holds the GPU: it never touches the model.
@app.post("/api/internals/rag/trace")
def internals_rag_trace(body: RagTrace, request: Request) -> dict[str, Any]:
    """Trace one query: seeds, two hops, the pack and the prompt block."""

    config.require_mutation(request)
    try:
        return rag_trace.trace(
            body.query,
            budget=body.budget,
            max_tokens=body.max_tokens,
            reason=body.reason,
            limit=body.limit,
        )
    except rag_trace.TraceCancelled as exc:
        raise HTTPException(status_code=409, detail="the trace was cancelled") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        # Vector rows that point past the end of a missing shard make the
        # retriever raise; that is a store problem, not a bad request.
        raise HTTPException(
            status_code=503, detail=f"the trace could not read the store copy: {exc}"
        ) from exc
    except (OSError, sqlite3.Error) as exc:
        raise _internals_failure(exc) from exc


@app.get("/api/internals/rag/latest")
def internals_rag_latest() -> dict[str, Any]:
    """The newest trace record on disk, so a reload keeps the view."""

    return {"trace": rag_trace.last_trace()}


@app.post("/api/internals/rag/cancel")
def internals_rag_cancel(request: Request) -> dict[str, Any]:
    """Ask the running trace to stop. False when none was running."""

    config.require_mutation(request)
    return {"cancelled": rag_trace.request_cancel()}


@app.get("/api/internals/rag/trace/{trace_id}")
def internals_rag_trace_one(trace_id: str) -> dict[str, Any]:
    """One trace, from the in-memory history first, then from disk."""

    entry = history.get("trace", trace_id)
    payload = entry.get("payload") if entry else None
    if not isinstance(payload, dict):
        try:
            payload = rag_trace.load_trace(trace_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail="unknown trace") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=404, detail="this trace is no longer on disk")
    return {"trace": payload}


@app.get("/api/internals/rag/trace/{trace_id}/export")
def internals_rag_export(trace_id: str) -> Response:
    """Download one trace's JSON under a name that names the question."""

    try:
        path = rag_trace.trace_path(trace_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="unknown trace") from exc
    payload = rag_trace.load_trace(trace_id)
    if not isinstance(payload, dict):
        # The JSON ring keeps ten files; a trace opened from history can be
        # older than its file, and its payload is still in memory.
        entry = history.get("trace", trace_id)
        payload = entry.get("payload") if entry else None
    if not isinstance(payload, dict):
        raise HTTPException(status_code=404, detail="this trace is no longer on disk")
    name = rag_trace.export_name(payload)
    if path.is_file():
        return FileResponse(path, media_type="application/json", filename=name)
    return JSONResponse(
        payload,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


@app.get("/api/internals/history")
def internals_history() -> dict[str, Any]:
    """The last 20 captures and traces, newest first. Lost on restart."""

    return history.snapshot()


# ------------------------------------------------------------------- serving
# Piece 3: one inference server, controlled from the console. The console keeps
# one child process and never serves a model itself.
@app.get("/api/serving/models")
def serving_models() -> dict[str, Any]:
    return serving.manager.models()


@app.get("/api/serving/status")
def serving_status() -> dict[str, Any]:
    return serving.manager.status()


@app.get("/api/serving/log")
def serving_log(lines: int = Query(60, ge=1, le=400)) -> dict[str, Any]:
    return serving.manager.log(lines)


@app.get("/api/serving/estimate")
def serving_estimate(
    folder: str = Query(..., min_length=1, max_length=300),
    limit: int | None = Query(None, ge=1, le=1_048_576),
    cache: str | None = Query(None, max_length=8),
) -> dict[str, Any]:
    """What the server needs in memory at one context limit. Computed here."""

    return serving.manager.estimate_for(folder, limit, cache)


@app.post("/api/serving/start")
def serving_start(body: ServingStart, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    # One card, one job: a training run holds the card, and a model server
    # started beside it would take memory the run has already counted.
    holder = evalpage.card_holder()
    if holder and holder.get("kind") != "eval":
        raise HTTPException(
            status_code=409,
            detail=(
                f"The card is busy: run {holder.get('run_id')} is training. "
                "Stop the run before you start a model server."
            ),
        )
    return serving.manager.start(
        body.folder,
        body.port,
        jspace=body.jspace,
        context_limit=body.context_limit,
        cache=body.cache,
        engine=body.engine,
    )


@app.post("/api/serving/engine")
def serving_engine(body: ServingEngine, request: Request) -> dict[str, Any]:
    """Save the engine the page starts next. Refused while a server runs."""

    config.require_mutation(request)
    return serving.manager.set_engine(body.engine)


@app.post("/api/serving/gguf")
def serving_gguf(body: ServingGguf, request: Request) -> dict[str, Any]:
    """Point the llama.cpp engine at an existing GGUF file."""

    config.require_mutation(request)
    return serving.manager.set_gguf(body.path)


@app.post("/api/serving/gguf/export")
def serving_gguf_export(request: Request) -> dict[str, Any]:
    """Export the GGUF from the weights folder. Only this button starts it."""

    config.require_mutation(request)
    return serving.manager.export_gguf()


@app.post("/api/target")
def set_target(body: TargetGoal, request: Request) -> dict[str, Any]:
    """Save the token goal. Every page reads it from the same file."""

    config.require_mutation(request)
    # The goal never sits below what the weights have already seen: a goal under
    # the current count would draw a bar past its end and read as a bug.
    seen = 0
    try:
        seen = int((overview.data().get("tokens") or {}).get("total") or 0)
    except Exception:  # noqa: BLE001 - a goal save must not fail on a ledger read
        seen = 0
    if body.target_tokens and seen and int(body.target_tokens) < seen:
        raise HTTPException(
            status_code=400,
            detail=(
                f"the goal cannot be below the {seen:,} tokens already seen; set a goal above that"
            ),
        )
    try:
        tokens = config.set_target_tokens(body.target_tokens)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {"target_tokens": tokens}


@app.post("/api/serving/stop")
def serving_stop(request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return serving.manager.stop()


# ---------------------------------------------------------------------- chat
# Piece 4: the console is a plain OpenAI client for the server piece 3 runs.
@app.get("/api/chat/state")
def chat_state() -> dict[str, Any]:
    return chat.store.state()


@app.get("/api/chat/conversations/{conversation_id}")
def chat_conversation(conversation_id: str) -> dict[str, Any]:
    return chat.store.load(conversation_id)


@app.post("/api/chat/conversations")
def chat_create(body: ChatNew, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return chat.store.create(body.title, body.model)


@app.put("/api/chat/conversations/{conversation_id}")
def chat_save(conversation_id: str, body: ChatSave, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return chat.store.save(conversation_id, body.title, body.messages, body.model)


@app.delete("/api/chat/conversations/{conversation_id}")
def chat_delete(conversation_id: str, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return chat.store.delete(conversation_id)


@app.post("/api/chat/stream")
async def chat_stream(body: ChatTurn, request: Request) -> StreamingResponse:
    config.require_mutation(request)
    return await chat.stream(body, request)


@app.get("/api/chat/turns/{conversation_id}/{index}")
def chat_turn(conversation_id: str, index: int) -> dict[str, Any]:
    """What one saved answer used, read back from the store after a reload."""

    return chatview.turn_detail(conversation_id, index)


@app.get("/api/chat/graph")
def chat_graph(limit: int = Query(default=200, ge=1, le=500)) -> dict[str, Any]:
    """The graph as it is today, with one line saying it is not per project."""

    return chatview.project_graph(limit=limit)


# ----------------------------------------------------------------------- code
# Piece 5: one agent loop over one folder. The guard and the loop live in
# codeguard.py and codetask.py; these routes only read and start them.
@app.get("/api/code/state")
def code_state(folder: str = Query("", max_length=400)) -> dict[str, Any]:
    return {
        "server": chat.store.server(),
        "tasks": codetask.manager.list(folder or None),
        "defaults": {
            "auto_safe": True,
            "command_timeout_s": codetask.DEFAULT_COMMAND_TIMEOUT_S,
            "max_steps": codetask.DEFAULT_MAX_STEPS,
            "max_minutes": codetask.DEFAULT_MAX_SECONDS // 60,
        },
        "limits": {
            "max_read_bytes": codeguard.MAX_READ_BYTES,
            "max_write_bytes": codeguard.MAX_WRITE_BYTES,
            "blocked": sorted(codeguard.BLOCKED_DIRS),
            "commands": [
                "python",
                "py",
                "pytest",
                "ruff",
                "npm",
                "node",
                "git status",
                "git diff",
                "git log",
            ],
        },
        "default_folder": codeguard.default_folder(),
    }


@app.get("/api/code/folders")
def code_folders(path: str = Query("", max_length=400)) -> dict[str, Any]:
    """The folder picker: folders only, one level at a time."""

    try:
        return codeguard.browse(path)
    except codeguard.GuardError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.get("/api/code/tasks")
def code_tasks(folder: str = Query("", max_length=400)) -> dict[str, Any]:
    return codetask.manager.list(folder or None)


@app.post("/api/code/tasks")
def code_start(body: CodeStart, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return codetask.manager.start(
        body.folder,
        body.goal,
        {
            "auto_safe": body.auto_safe,
            "command_timeout_s": body.command_timeout_s,
            "max_steps": body.max_steps,
            "max_minutes": body.max_minutes,
        },
    )


@app.get("/api/code/tasks/{task_id}")
def code_task(task_id: str) -> dict[str, Any]:
    return codetask.manager.get(task_id)


@app.post("/api/code/tasks/{task_id}/stop")
def code_stop(task_id: str, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return codetask.manager.stop(task_id)


@app.post("/api/code/tasks/{task_id}/approve")
def code_approve(task_id: str, body: CodeApprove, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return codetask.manager.approve(task_id, body.index, body.approve)


@app.post("/api/code/tasks/{task_id}/undo")
def code_undo(task_id: str, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return codetask.manager.undo(task_id)


# The three-pane page (piece C2): tree, windowed viewer, change log, editor.
@app.get("/api/code/tree")
def code_tree(
    folder: str = Query(..., min_length=1, max_length=400),
    path: str = Query(".", max_length=400),
) -> dict[str, Any]:
    """One folder level of the tree, folders first."""

    return codeview.tree(codeview.root_of(folder), path)


@app.get("/api/code/file")
def code_file(
    folder: str = Query(..., min_length=1, max_length=400),
    path: str = Query(..., min_length=1, max_length=400),
    start: int = Query(0, ge=0, le=10_000_000),
    count: int = Query(codeview.VIEW_LINES, ge=1, le=2_000),
) -> dict[str, Any]:
    """A window of lines, so a big file never arrives whole."""

    return codeview.read_window(codeview.root_of(folder), path, start, count)


@app.post("/api/code/save")
def code_save(body: CodeSave, request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    root = codeview.root_of(body.folder)
    return codeview.save_text(root, body.path, body.text, by="you")


@app.get("/api/code/changes")
def code_changes(
    folder: str = Query(..., min_length=1, max_length=400),
    limit: int = Query(100, ge=1, le=500),
) -> dict[str, Any]:
    """Every change in this folder, newest first."""

    return codeview.changes(folder, limit)


@app.get("/api/code/change")
def code_change(
    folder: str = Query(..., min_length=1, max_length=400),
    task: str | None = Query(None, max_length=64),
    step: int | None = Query(None, ge=0, le=10_000),
    edit: str | None = Query(None, max_length=64),
) -> dict[str, Any]:
    """One change with its diff, read when the row is opened."""

    return codeview.change(folder, task, step, edit)


@app.post("/api/code/revert")
def code_revert(body: CodeRevert, request: Request) -> dict[str, Any]:
    """Put one change back. A real write, and a new entry in the log."""

    config.require_mutation(request)
    if not body.confirm:
        raise HTTPException(
            status_code=400,
            detail="a revert writes to disk; the page asks first and sends confirm: true",
        )
    return codeview.revert(body.folder, body.task, body.step, body.edit)


@app.post("/api/code/propose")
def code_propose(body: CodePropose, request: Request) -> dict[str, Any]:
    """The model's new whole file for the open file. Nothing is written."""

    config.require_mutation(request)
    return codeview.propose(body.folder, body.path, body.instruction)


@app.post("/api/code/apply")
def code_apply(body: CodeApply, request: Request) -> dict[str, Any]:
    """Write a proposal the page has shown. Only a click sends this."""

    config.require_mutation(request)
    return codeview.apply(body.folder, body.path, body.text, reason=body.reason)


def _snapshot_error(exc: snapshots.SnapshotError) -> HTTPException:
    text = str(exc)
    if "is running" in text:
        return HTTPException(status_code=409, detail=text)
    if "not on disk" in text:
        return HTTPException(status_code=404, detail=text)
    return HTTPException(status_code=400, detail=text)


@app.get("/api/snapshots")
def snapshots_state() -> dict[str, Any]:
    """Every snapshot, the disk it sits on, and the token goal for the percent."""

    return snapshots.state()


@app.post("/api/snapshots/{snapshot_id}/rollback")
def snapshot_rollback(snapshot_id: str, request: Request) -> dict[str, Any]:
    """Snapshot the current weights, then put the chosen snapshot back."""

    config.require_mutation(request)
    try:
        return snapshots.rollback(snapshot_id)
    except snapshots.SnapshotError as exc:
        raise _snapshot_error(exc) from exc


@app.delete("/api/snapshots/{snapshot_id}")
def snapshot_delete(snapshot_id: str, request: Request) -> dict[str, Any]:
    """Delete one snapshot folder and nothing else."""

    config.require_mutation(request)
    try:
        return snapshots.delete(snapshot_id)
    except snapshots.SnapshotError as exc:
        raise _snapshot_error(exc) from exc


# ------------------------------------------------------------------------ eval
@app.get("/eval", response_class=HTMLResponse)
def eval_page() -> Any:
    """The Eval page. A route, not a static file: the mount below is last."""

    path = config.WEB / "eval.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="web/eval.html is missing")
    return FileResponse(path)


@app.get("/eval/plotly.min.js")
def eval_plotly() -> Any:
    """The local Plotly the dashboard's charts ask for, so they draw offline."""

    path = evalpage.plotly_file()
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"no local Plotly at {path}")
    return FileResponse(path, media_type="application/javascript")


@app.get("/api/eval/defaults")
def eval_defaults() -> dict[str, Any]:
    """Both forms, filled with the script's own defaults."""

    return {
        "defaults": evalpage.defaults(),
        "availability": evalpage.manager.availability(),
        "dashboard": evalpage.dashboard.status(),
    }


@app.post("/api/eval/preview")
def eval_preview(body: dict[str, Any]) -> dict[str, Any]:
    """The exact command and the files it will write. Nothing runs."""

    return evalpage.preview(body)


@app.post("/api/eval/start")
def eval_start(body: dict[str, Any], request: Request) -> dict[str, Any]:
    """Start one eval. It takes the card lock, or refuses and says who has it."""

    config.require_mutation(request)
    job_id = evalpage.manager.start(body)
    return {"ok": True, "job_id": job_id, **evalpage.manager.status(job_id)}


@app.get("/api/eval/status")
def eval_status(job_id: str | None = Query(None, max_length=80)) -> dict[str, Any]:
    """Rows done, the dataset running now, the log tail and the scores."""

    return evalpage.manager.status(job_id)


@app.post("/api/eval/stop")
def eval_stop(request: Request, job_id: str | None = Query(None, max_length=80)) -> dict[str, Any]:
    config.require_mutation(request)
    return evalpage.manager.stop(job_id)


@app.get("/api/eval/dashboard")
def eval_dashboard() -> dict[str, Any]:
    return evalpage.dashboard.status()


@app.post("/api/eval/dashboard/start")
def eval_dashboard_start(request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return evalpage.dashboard.start()


@app.post("/api/eval/dashboard/stop")
def eval_dashboard_stop(request: Request) -> dict[str, Any]:
    config.require_mutation(request)
    return evalpage.dashboard.stop()


# ---------------------------------------------------------------------- static
if config.WEB.is_dir():
    app.mount("/", StaticFiles(directory=str(config.WEB), html=True), name="web")
else:

    @app.get("/", response_class=HTMLResponse)
    def placeholder() -> str:
        return (
            "<!doctype html><meta charset='utf-8'><title>TrainWebsite</title>"
            "<body style='background:#0b0d10;color:#e8edf3;font:16px system-ui;padding:48px'>"
            "<h1>TrainWebsite API is running</h1>"
            "<p>The dashboard files are missing from <code>TrainWebsite/web</code>.</p>"
            "</body>"
        )
