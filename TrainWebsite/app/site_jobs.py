"""One job state machine, one supervisor and one GPU lease.

Every long job is a durable ``job.json`` plus a process fingerprint and a
supervisor heartbeat.  A console restart adopts a live process; a dead process
is reported as interrupted, failed or stopped, never as running.  A terminal
state is never reopened. The four recovery states and the page action are in
``vault/20 Trainer/Recovery States.md``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from . import config
from .site_store import (
    LIVE,
    STATES,
    TERMINAL,
    SiteError,
    now_iso,
    read_json,
    site_root,
    slug,
    token,
    write_json,
)

LOG = logging.getLogger("trainwebsite")

_LOCK = threading.RLock()
_WATCHERS: dict[str, threading.Thread] = {}
_HEARTBEAT_SECONDS = 0.4
_STALE_SECONDS = 15.0
# A serve child must stop itself: its cleanup stops llama-server.  A hard
# terminate would leave the model on the card, so the child gets SIGBREAK first
# and a terminate only after this grace.
_STOP_SIGNALLED: set[str] = set()
_STOP_DEADLINES: dict[str, float] = {}
_SERVE_STOP_GRACE_S = 15.0
# The Popen handle keeps the exit code after the OS process is gone.  psutil
# loses it, and a completed job must not read as failed because the watcher
# polled after the process exited.
_PROCESSES: dict[str, subprocess.Popen[bytes]] = {}


def _signal_stop(job_id: str, job: dict[str, Any], process: psutil.Process) -> None:
    """Ask a job to stop: a serve child gets its own cleanup, others terminate."""

    if job.get("kind") == "serve" and os.name == "nt":
        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
            _STOP_DEADLINES[job_id] = time.monotonic() + _SERVE_STOP_GRACE_S
            LOG.warning("stop: sent Ctrl+Break to %s", job_id)
            return
        except (psutil.Error, OSError, ValueError):
            LOG.warning("stop: Ctrl+Break failed for %s; terminating", job_id)
    try:
        process.terminate()
    except psutil.Error:
        pass


def _jobs_root() -> Path:
    path = site_root() / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _folder(job_id: str, kind: str = "") -> Path:
    if kind == "train":
        return config.RUNS / job_id
    return _jobs_root() / job_id


def _all_folders() -> list[Path]:
    folders: list[Path] = []
    if config.RUNS.is_dir():
        folders.extend(item for item in config.RUNS.iterdir() if item.is_dir())
    root = _jobs_root()
    folders.extend(item for item in root.iterdir() if item.is_dir())
    return sorted(set(folders))


def _job_path(folder: Path) -> Path:
    return folder / "job.json"


def load(job_id: str) -> dict[str, Any]:
    for folder in _all_folders():
        if folder.name != job_id:
            continue
        payload = read_json(_job_path(folder), None)
        if isinstance(payload, dict) and payload.get("id") == job_id:
            return payload
    raise SiteError(404, "unknown_job", f"No job named {job_id!r}.", field="job_id")


def _save(job: dict[str, Any]) -> dict[str, Any]:
    folder = _folder(str(job["id"]), str(job.get("kind") or ""))
    job["updated_at"] = now_iso()
    write_json(_job_path(folder), job)
    return job


def create(
    kind: str,
    *,
    job_id: str | None = None,
    config_payload: dict[str, Any] | None = None,
    command: list[str] | None = None,
    cwd: str | None = None,
    state: str = "queued",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if kind not in {"train", "export", "download", "eval", "dashboard", "capture", "code_task", "doctor", "serve"}:
        raise SiteError(400, "invalid_job_kind", f"Unknown job kind: {kind}", field="kind")
    if state not in STATES:
        raise SiteError(400, "invalid_job_state", f"Unknown job state: {state}")
    identifier = job_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{token()[:4]}"
    folder = _folder(identifier, kind)
    folder.mkdir(parents=True, exist_ok=True)
    if config_payload is not None:
        write_json(folder / "config.json", config_payload)
    job: dict[str, Any] = {
        "schema": 1,
        "id": identifier,
        "kind": kind,
        "state": state,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "started_at": None,
        "ended_at": None,
        "attempt": 0,
        "pid": None,
        "pid_fingerprint": None,
        "owner": {"install_id": "local", "started_by": "api", "console_epoch": 1},
        "supervisor": {"epoch": 1, "heartbeat_at": None, "adopted_at": None},
        "stop_requested_at": None,
        "terminal": {"state": None, "exit_code": None, "reason": None},
        "merge": {"state": "skipped", "checkpoint": None, "reason": "finished_only"},
        "error": None,
        "command": list(command or []),
        "cwd": cwd or str(config.ROOT),
    }
    if extra:
        job.update(extra)
    _save(job)
    return job


def _fingerprint(pid: int, config_arg: str | None = None, cwd: str | None = None) -> dict[str, Any]:
    try:
        process = psutil.Process(pid)
        cmdline = " ".join(process.cmdline())
        return {
            "create_time_ns": int(process.create_time() * 1_000_000_000),
            "exe": process.exe(),
            "cmdline_sha256": hashlib.sha256(cmdline.encode("utf-8", "replace")).hexdigest(),
            "config_arg": config_arg,
            "cwd": cwd or process.cwd(),
        }
    except (psutil.Error, OSError) as exc:
        raise SiteError(409, "stale_pid", f"The process cannot be fingerprinted: {exc}") from None


def _match_fingerprint(job: dict[str, Any], saved: dict[str, Any] | None = None) -> bool:
    expected = saved or job.get("pid_fingerprint")
    if not isinstance(expected, dict) or not job.get("pid"):
        return False
    try:
        process = psutil.Process(int(job["pid"]))
        actual = int(process.create_time() * 1_000_000_000)
        if int(expected.get("create_time_ns") or 0) != actual:
            return False
        exe = str(expected.get("exe") or "")
        if exe and os.path.normcase(process.exe()) != os.path.normcase(exe):
            return False
        cmdline_hash = str(expected.get("cmdline_sha256") or "")
        if cmdline_hash:
            actual_hash = hashlib.sha256(
                " ".join(process.cmdline()).encode("utf-8", "replace")
            ).hexdigest()
            if actual_hash != cmdline_hash:
                return False
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except (psutil.Error, OSError, ValueError):
        return False


def _read_status(folder: Path) -> dict[str, Any]:
    payload = read_json(folder / "status.json", {})
    return payload if isinstance(payload, dict) else {}


def _write_result(job: dict[str, Any], state: str, exit_code: int | None, reason: str) -> None:
    folder = _folder(str(job["id"]), str(job.get("kind") or ""))
    payload: dict[str, Any] = {
        "schema": 1,
        "job_id": job["id"],
        "kind": job.get("kind"),
        "state": state,
        "exit_code": exit_code,
        "reason": reason,
        "finished_at": now_iso(),
        "status": _read_status(folder),
    }
    # The trainer writes its own result.json before it exits. The job record and
    # the run record answer different questions, so the run's file is kept here:
    # its base hash, adapter path and answers must survive the final write.
    existing = read_json(folder / "result.json", None)
    if isinstance(existing, dict):
        if str(existing.get("schema") or "").startswith("bubba.trainer.result/") and "job_id" not in existing:
            payload["trainer"] = existing
        elif isinstance(existing.get("trainer"), dict):
            # A second write (a failed stop, then a finish) keeps the run file.
            payload["trainer"] = existing["trainer"]
    write_json(folder / "result.json", payload)


def _finish(job: dict[str, Any], exit_code: int | None, reason: str = "") -> dict[str, Any]:
    """Move a live job to one terminal state, exactly once."""

    with _LOCK:
        current = load(str(job["id"]))
        if current.get("state") in TERMINAL:
            return current
        folder = _folder(str(current["id"]), str(current.get("kind") or ""))
        status = _read_status(folder)
        status_state = str(status.get("state") or "").lower()
        stopped = bool(current.get("stop_requested_at"))
        state = "failed"
        why = reason
        # A finished job must have a positive proof of exit code 0.  ``None``
        # is not proof; it means the supervisor could not read the code.
        # The fixed-eval runner writes its report and exits 0; that report is
        # its completed status, because the third-party script has no status
        # protocol of its own.
        eval_completed = (
            current.get("kind") == "eval"
            and exit_code == 0
            and (folder / "report.json").is_file()
        )
        completed = (status_state in {"completed", "finished"} and exit_code == 0) or eval_completed
        if completed:
            state = "finished"
            why = "completed"
        elif status_state == "interrupted":
            # A dead process reached no verdict. This is the recover.py state,
            # not a failure, and the page offers Resume for it.
            state = "interrupted"
            why = str(status.get("message") or "the process is gone").strip()
        elif stopped and status_state in {"stopped", "cancelled", "canceled"}:
            state = "stopped"
            why = "stop requested"
        elif stopped and exit_code is None:
            state = "stopped"
            why = "stop requested; the exit code was not readable"
        elif stopped and int(exit_code) != 0:
            state = "stopped"
            why = "stop requested"
        elif stopped:
            # A clean exit after a stop request is still a stop, not a finish:
            # the serve CLI exits 0 on Ctrl+Break after it stopped its child.
            state = "stopped"
            why = "stop requested"
        if state == "failed":
            # A trainer that saw a broken condition (a model file pulled away)
            # writes the plain reason to its status first.  Use it instead of
            # the generic exit-code line.  A hard kill leaves the last running
            # status and its step, so name the step the process died at.
            status_message = str(status.get("message") or "").strip()
            status_step = status.get("step")
            if status_state == "failed" and status_message:
                why = status_message
            elif status_step is not None and current.get("kind") == "train":
                why = (
                    f"the process is gone at step {status_step}; "
                    f"last status: {status_message or 'not recorded'}"
                )
            elif not why and exit_code is not None:
                why = f"the process exited with code {exit_code} before writing a completed status"
            why = why or "the process disappeared before writing a completed status"
        current["state"] = state
        current["ended_at"] = now_iso()
        current["terminal"] = {"state": state, "exit_code": exit_code, "reason": why}
        if state in {"failed", "stopped", "interrupted"}:
            # Keep the last complete checkpoint visible on the failure card.
            current["terminal"]["checkpoint"] = _last_checkpoint(current)
        current["error"] = (
            None if state in {"finished", "interrupted"} else {"code": state, "message": why}
        )
        if state == "finished":
            # This pass fixed the policy: only a clean finish may merge.  A
            # stopped or failed checkpoint stays for an explicit export.
            current["merge"] = {
                "state": "pending",
                "checkpoint": _last_checkpoint(current),
                "reason": "finished_only",
            }
        # The result file is written before the terminal state is visible, so
        # ``finished`` always implies a result on disk (contract invariant 3).
        _write_result(current, state, exit_code, why)
        _save(current)
        _STOP_SIGNALLED.discard(str(current["id"]))
        _STOP_DEADLINES.pop(str(current["id"]), None)
        _PROCESSES.pop(str(current["id"]), None)
        release(str(current["id"]))
        return current


def _finish_watched(job: dict[str, Any], exit_code: int | None, reason: str = "") -> bool:
    """Close a job, but keep the watcher alive if its record is briefly locked."""

    try:
        _finish(job, exit_code, reason)
        return True
    except OSError as exc:
        LOG.warning("supervisor could not save %s terminal state: %s", job.get("id"), exc)
        return False


def _last_checkpoint(job: dict[str, Any]) -> str | None:
    folder = _folder(str(job["id"]), str(job.get("kind") or ""))
    root = folder / "checkpoints"
    try:
        found = sorted(item.name for item in root.iterdir() if item.is_dir())
    except OSError:
        return None
    return found[-1] if found else None


def _watch(job_id: str) -> None:
    while True:
        with _LOCK:
            try:
                job = load(job_id)
            except SiteError:
                return
            if job.get("state") in TERMINAL:
                return
            pid = job.get("pid")
            folder = _folder(job_id, str(job.get("kind") or ""))
            if not pid:
                if job.get("state") == "queued":
                    time.sleep(0.2)
                    continue
                if _finish_watched(job, None, "no pid after start"):
                    return
            if not _match_fingerprint(job):
                handle = _PROCESSES.get(job_id)
                code = None
                if handle is not None:
                    try:
                        code = handle.poll()
                    except OSError:
                        code = None
                if code is not None:
                    if _finish_watched(job, int(code), "the process exited"):
                        return
                    time.sleep(0.2)
                    continue
                if _finish_watched(job, None, "stale_pid: the process no longer matches its fingerprint"):
                    return
                time.sleep(0.2)
                continue
            process = psutil.Process(int(pid))
            if job.get("state") == "adopted":
                job["state"] = "running"
                job["started_at"] = job.get("started_at") or now_iso()
                job["supervisor"]["adopted_at"] = job.get("supervisor", {}).get("adopted_at") or now_iso()
            if job.get("state") == "starting":
                job["state"] = "running"
                job["started_at"] = now_iso()
            job["supervisor"]["heartbeat_at"] = now_iso()
            job["supervisor"]["epoch"] = int(job.get("supervisor", {}).get("epoch") or 1) + 1
            if (folder / "STOP").exists() and job_id not in _STOP_SIGNALLED:
                if job.get("state") not in {"stopping", "stopped"}:
                    job["state"] = "stopping"
                job["stop_requested_at"] = job.get("stop_requested_at") or now_iso()
                _STOP_SIGNALLED.add(job_id)
                _signal_stop(job_id, job, process)
            try:
                _save(job)
            except OSError as exc:
                LOG.warning("supervisor could not save %s heartbeat: %s", job_id, exc)
                time.sleep(0.2)
                continue
        try:
            exit_code = process.wait(timeout=0.25)
        except psutil.TimeoutExpired:
            deadline = _STOP_DEADLINES.get(job_id)
            if deadline is not None and time.monotonic() > deadline:
                _STOP_DEADLINES.pop(job_id, None)
                try:
                    process.terminate()
                except psutil.Error:
                    pass
            continue
        except psutil.Error:
            exit_code = None
        with _LOCK:
            try:
                current = load(job_id)
            except SiteError:
                return
            if current.get("state") in TERMINAL:
                return
            if not _finish_watched(current, int(exit_code) if exit_code is not None else None):
                time.sleep(0.2)
                continue
        return


def start(job_id: str, command: list[str] | None = None, cwd: str | None = None) -> dict[str, Any]:
    with _LOCK:
        job = load(job_id)
        if job.get("state") != "queued":
            raise SiteError(409, "job_state", f"Job {job_id} is {job.get('state')}, not queued.")
        args = list(command or job.get("command") or [])
        if not args:
            raise SiteError(400, "no_command", "This job has no command to start.")
        folder = _folder(job_id, str(job.get("kind") or ""))
        log_path = folder / "log.txt"
        job["state"] = "starting"
        job["attempt"] = int(job.get("attempt") or 0) + 1
        job["started_at"] = now_iso()
        job["cwd"] = cwd or job.get("cwd") or str(config.ROOT)
        _save(job)
        log_handle = log_path.open("ab")
        # A trusted vendor base needs the trainer's one opt-in. It travels in the
        # job record, so a restart of the job starts with the same environment.
        job_env = {**os.environ, **{str(k): str(v) for k, v in (job.get("env") or {}).items()}}
        job_env["PYTHONUNBUFFERED"] = "1"
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        try:
            process = subprocess.Popen(
                args,
                cwd=job["cwd"],
                env=job_env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
                start_new_session=os.name != "nt",
            )
        except (OSError, ValueError) as exc:
            log_handle.close()
            job["state"] = "failed"
            job["ended_at"] = now_iso()
            job["terminal"] = {"state": "failed", "exit_code": None, "reason": f"spawn failed: {exc}"}
            job["error"] = {"code": "spawn_failed", "message": str(exc)}
            _save(job)
            _write_result(job, "failed", None, str(exc))
            raise SiteError(500, "spawn_failed", f"The process could not start: {exc}") from None
        log_handle.close()
        job["pid"] = process.pid
        job["pid_fingerprint"] = _fingerprint(process.pid, cwd=job["cwd"])
        _PROCESSES[job_id] = process
        _save(job)
    watcher = threading.Thread(target=_watch, args=(job_id,), name=f"site-job-{job_id}", daemon=True)
    _WATCHERS[job_id] = watcher
    watcher.start()
    return load(job_id)


def stop(job_id: str) -> dict[str, Any]:
    with _LOCK:
        job = load(job_id)
        if job.get("state") in TERMINAL:
            raise SiteError(409, "job_state", f"Job {job_id} already {job.get('state')}.")
        if job.get("state") == "queued":
            job["state"] = "stopped"
            job["ended_at"] = now_iso()
            job["stop_requested_at"] = now_iso()
            job["terminal"] = {"state": "stopped", "exit_code": None, "reason": "stop before spawn"}
            _save(job)
            return job
        folder = _folder(job_id, str(job.get("kind") or ""))
        (folder / "STOP").write_text("stop\n", encoding="utf-8")
        job["stop_requested_at"] = job.get("stop_requested_at") or now_iso()
        job["state"] = "stopping"
        _save(job)
        pid = job.get("pid")
        if pid and not _match_fingerprint(job):
            return _finish(job, None, "stale_pid: the process no longer matches its fingerprint")
        if pid and not psutil.pid_exists(int(pid)):
            return _finish(job, None, "the process was already gone")
        return job


def record_recovery(job_id: str, reason: str, checkpoint: str | None = None) -> dict[str, Any]:
    """Put the trainer's plain recovery reason on an already-closed job.

    Startup may have closed the job before a page load. The trainer script is
    still the authority on the step and last checkpoint; this keeps the page's
    reason from being the supervisor's generic line. A stale close becomes
    ``interrupted``, the same state the trainer now writes.
    """

    with _LOCK:
        job = load(job_id)
        if job.get("state") not in {"failed", "interrupted"}:
            return job
        job["terminal"] = {
            "state": "interrupted",
            "exit_code": (job.get("terminal") or {}).get("exit_code"),
            "reason": reason,
            "checkpoint": checkpoint,
        }
        job["error"] = None
        job["state"] = "interrupted"
        _save(job)
        _write_result(job, "interrupted", (job.get("terminal") or {}).get("exit_code"), reason)
        return job


def recover() -> dict[str, Any]:
    """Attach to live jobs and honestly close dead ones after a restart."""

    touched: list[str] = []
    for folder in _all_folders():
        payload = read_json(_job_path(folder), None)
        if not isinstance(payload, dict) or payload.get("id") != folder.name:
            continue
        job = payload
        if job.get("state") in TERMINAL:
            continue
        touched.append(str(job["id"]))
        if not job.get("pid"):
            job["state"] = "failed"
            job["ended_at"] = now_iso()
            job["terminal"] = {"state": "failed", "exit_code": None, "reason": "no process was recorded"}
            job["error"] = {"code": "no_pid", "message": "The console restarted before the process started."}
            _save(job)
            _write_result(job, "failed", None, "no process was recorded")
            continue
        if _match_fingerprint(job):
            job["state"] = "adopted"
            job["supervisor"]["adopted_at"] = now_iso()
            _save(job)
            watcher = threading.Thread(target=_watch, args=(str(job["id"]),), daemon=True)
            _WATCHERS[str(job["id"])] = watcher
            watcher.start()
            continue
        status = _read_status(folder)
        status_state = str(status.get("state") or "").lower()
        stopped = bool(job.get("stop_requested_at"))
        # A dead process with a completed status is a finished run, not a
        # stale pid.  Read the status before deciding the fingerprint is stale;
        # a live process with the wrong fingerprint is still refused.
        if status_state in {"completed", "finished"} and not (
            job.get("pid") and psutil.pid_exists(int(job["pid"])) and not _match_fingerprint(job)
        ):
            job["state"] = "finished"
            job["ended_at"] = now_iso()
            job["terminal"] = {"state": "finished", "exit_code": 0, "reason": "completed before restart"}
            job["merge"] = {
                "state": "pending",
                "checkpoint": _last_checkpoint(job),
                "reason": "finished_only",
            }
            _write_result(job, "finished", 0, "completed before restart")
            _save(job)
            continue
        # The trainer may have written interrupted before this scan. It is a
        # terminal, resumable state, not a failure and not a stale pid.
        if status_state == "interrupted":
            reason = str(status.get("message") or "the process is gone").strip()
            checkpoint = status.get("last_checkpoint") or status.get("resume_from")
            job["state"] = "interrupted"
            job["ended_at"] = now_iso()
            job["terminal"] = {
                "state": "interrupted",
                "exit_code": None,
                "reason": reason,
                "checkpoint": checkpoint,
            }
            job["error"] = None
            _save(job)
            _write_result(job, "interrupted", None, reason)
            continue
        # A saved pid that does not match is a stale record, not a missing
        # process.  Never signal it and never call it running.
        if job.get("pid") and not _match_fingerprint(job):
            job["state"] = "failed"
            job["ended_at"] = now_iso()
            job["terminal"] = {"state": "failed", "exit_code": None, "reason": "stale_pid: it does not match the saved fingerprint"}
            job["error"] = {"code": "stale_pid", "message": "The pid was reused or the process changed; it was not signalled."}
            _write_result(job, "failed", None, "stale_pid")
            _save(job)
            continue
        if stopped or status_state in {"stopped", "cancelled", "canceled"}:
            job["state"] = "stopped"
            job["ended_at"] = now_iso()
            job["terminal"] = {"state": "stopped", "exit_code": None, "reason": "stop requested"}
            _save(job)
            _write_result(job, "stopped", None, "stop requested")
        else:
            # recover.py may have written the step and last complete checkpoint
            # before this reconciliation; keep that plain reason on the job.
            message = str(status.get("message") or "").strip()
            step = status.get("step")
            if message and ("process" in message.lower() or "gone" in message.lower()):
                reason = message
            else:
                reason = (
                    f"process is gone at step {step}; last status: {message or 'not recorded'}"
                )
            checkpoint = status.get("last_checkpoint") or status.get("resume_from")
            job["state"] = "failed"
            job["ended_at"] = now_iso()
            job["terminal"] = {
                "state": "failed",
                "exit_code": None,
                "reason": reason,
                "checkpoint": checkpoint,
            }
            job["error"] = {"code": "process_gone", "message": reason}
            _save(job)
            _write_result(job, "failed", None, reason)
    return {"checked": touched, "count": len(touched)}


def list_jobs(kind: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for folder in _all_folders():
        payload = read_json(_job_path(folder), None)
        if not isinstance(payload, dict) or payload.get("id") != folder.name:
            continue
        if kind and payload.get("kind") != kind:
            continue
        # A run is listed only when it also has an immutable config.
        if payload.get("kind") == "train" and not (folder / "config.json").is_file():
            continue
        rows.append(payload)
    rows.sort(key=lambda row: str(row.get("created_at") or ""), reverse=True)
    return rows[:limit]


def legacy_count() -> int:
    if not config.RUNS.is_dir():
        return 0
    count = 0
    for folder in config.RUNS.iterdir():
        if not folder.is_dir():
            continue
        if not (folder / "job.json").is_file() or not (folder / "config.json").is_file():
            count += 1
    return count


def active(kind: str | None = None) -> list[dict[str, Any]]:
    return [row for row in list_jobs(kind) if row.get("state") in LIVE]


def export_path(job: dict[str, Any]) -> str | None:
    """The file or folder an export job wrote, when it is on disk."""

    if job.get("kind") != "export":
        return None
    run_id = str(job.get("run_id") or "").strip()
    if not run_id:
        return None
    root = config.OUT_EXPORTS / run_id
    kind = str(job.get("export_kind") or "")
    if kind == "merged":
        path = root / "merged"
        return str(path) if (path / "config.json").is_file() else None
    if kind == "gguf":
        try:
            files = sorted((root / "gguf").glob("*.gguf"), key=lambda item: item.stat().st_mtime, reverse=True)
        except OSError:
            return None
        return str(files[0]) if files else None
    return None


def job_view(job: dict[str, Any]) -> dict[str, Any]:
    folder = _folder(str(job["id"]), str(job.get("kind") or ""))
    status = _read_status(folder)
    metrics_path = folder / "metrics.jsonl"
    metrics: list[dict[str, Any]] = []
    try:
        with metrics_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if len(metrics) >= 200:
                    break
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    metrics.append(row)
    except OSError:
        pass
    payload = dict(job)
    payload["status"] = status
    payload["metrics"] = metrics
    payload["log_path"] = str(folder / "log.txt")
    payload["folder"] = str(folder)
    if payload.get("kind") == "export":
        payload["export_path"] = export_path(payload)
    return payload


# ------------------------------------------------------------------ GPU lease
def lease_path() -> Path:
    return site_root() / "gpu-lease.json"


def lease() -> dict[str, Any]:
    payload = read_json(lease_path(), {})
    if not isinstance(payload, dict):
        return {}
    holder = payload.get("holder")
    if isinstance(holder, dict):
        fake_job = {"pid": holder.get("pid"), "pid_fingerprint": holder.get("pid_fingerprint")}
        if not _match_fingerprint(fake_job):
            try:
                lease_path().unlink()
            except OSError:
                pass
            return {}
    return payload


def acquire(kind: str, identifier: str, pid: int | None = None, fingerprint: dict[str, Any] | None = None) -> dict[str, Any]:
    if kind not in {"train", "serve", "capture"}:
        raise SiteError(400, "invalid_lease", "Only train, serve and capture hold the card.")
    current = lease()
    holder = current.get("holder") if isinstance(current, dict) else None
    if holder and holder.get("id") != identifier:
        raise SiteError(
            409, "card_busy",
            f"The card is in use by {holder.get('kind')} {holder.get('id')}.",
            action="Stop that job first; it is never stopped for you.",
            details={"holder": holder},
        )
    payload = {
        "holder": {
            "kind": kind,
            "id": identifier,
            "pid": pid,
            "pid_fingerprint": fingerprint,
        },
        "consumers": current.get("consumers", []) if isinstance(current, dict) else [],
        "acquired_at": current.get("acquired_at") if isinstance(current, dict) and holder else now_iso(),
        "heartbeat_at": now_iso(),
    }
    write_json(lease_path(), payload)
    return payload


def release(identifier: str) -> None:
    current = lease()
    holder = current.get("holder") if isinstance(current, dict) else None
    if isinstance(holder, dict) and holder.get("id") == identifier:
        try:
            lease_path().unlink()
        except OSError:
            pass


def blocking() -> dict[str, Any] | None:
    payload = lease()
    holder = payload.get("holder") if isinstance(payload, dict) else None
    return holder if isinstance(holder, dict) else None


def processes() -> list[dict[str, Any]]:
    """Only processes this site started, with their saved fingerprints."""

    rows: list[dict[str, Any]] = []
    for job in list_jobs(limit=1000):
        if job.get("state") in TERMINAL or not job.get("pid"):
            continue
        if not _match_fingerprint(job):
            continue
        rows.append(
            {
                "pid": job["pid"],
                "kind": job.get("kind"),
                "id": job.get("id"),
                "state": job.get("state"),
                "started_at": job.get("started_at"),
                "owned": True,
            }
        )
    return rows


def stop_process(pid: int) -> dict[str, Any]:
    for job in list_jobs(limit=1000):
        if int(job.get("pid") or 0) != int(pid):
            continue
        if not _match_fingerprint(job):
            raise SiteError(409, "stale_pid", "That pid no longer matches the process this site started.")
        stopped = stop(str(job["id"]))
        return {"stopped": int(pid), "job": stopped}
    raise SiteError(
        404, "unknown_process",
        "That pid is not a process this site started. It was not stopped.",
    )
