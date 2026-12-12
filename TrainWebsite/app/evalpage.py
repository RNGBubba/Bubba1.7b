"""The Eval page: two forms, one job at a time, and the EvalScope dashboard.

The owner asked for EvalScope inside the site instead of beside it. This module
is the server side of that page:

- ``DEFAULTS`` reads the real defaults out of ``scripts/evalscope_bench.py``, so
  the form can never drift from the script it runs.
- ``preview()`` builds the exact command and names the files it will write, so
  the page can show both before a button is pressed.
- ``EvalManager`` runs one eval as a child process, the same shape as
  ``InternalsManager``: a job folder, ``job.json``, a watchdog thread, ``stop()``.
- ``Dashboard`` starts and stops ``evalscope service`` as a child of this
  process, so the console's Windows job ends it with the window.

An eval takes the card, so it takes ``runs/.active.lock``, the same lock the
trainer uses. A busy card is refused with the name of the run that holds it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from . import config, serving

LOG = __import__("logging").getLogger(__name__)

DASHBOARD_PORT = 8766
DASHBOARD_HOST = "127.0.0.1"
# The chart HTML asks for this file. It is a local copy beside the install, so
# the charts draw with no internet; the path follows configs/paths.json.
PLOTLY_NAME = "plotly-2.35.2.min.js"
ENGINE_PORTS = {"llamacpp": 8021, "pytorch": 8011}
KEEP = 20
ACTIVE_STATES = {"starting", "running"}


def _bench_module():
    """``scripts/evalscope_bench.py`` as a module, for its defaults only."""

    path = config.PROJECT / "scripts" / "evalscope_bench.py"
    spec = importlib.util.spec_from_file_location("evalscope_bench_defaults", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot read {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plotly_file() -> Path:
    """The local Plotly copy, under the EvalScope folder from paths.json."""

    return config.EVALSCOPE / "static" / PLOTLY_NAME


def defaults() -> dict[str, Any]:
    """Every field of both forms, filled with the value the script uses."""

    bench = _bench_module()
    return {
        "our": {
            "stage": "before",
            "model": "bubba-7b-a1b",
            "datasets": bench.DEFAULT_DATASETS,
            "limit": bench.DEFAULT_LIMIT,
            "label": "before mix-v2",
            "engine": "pytorch",
            "ctx": bench.DEFAULT_CTX,
            "dataset_args": bench.DEFAULT_DATASET_ARGS,
            "batch_size": 1,
        },
        "evalscope": {
            "datasets": "humaneval,gsm8k",
            "subsets": "",
            "limit": 50,
            "model": "bubba-7b-a1b",
            "ctx": 4096,
            "engine": "pytorch",
            "output": "site-run",
            "label": "site run",
        },
        "dashboard": {"port": DASHBOARD_PORT, "url": f"http://{DASHBOARD_HOST}:{DASHBOARD_PORT}/"},
        "plotly": str(plotly_file()),
    }


# ------------------------------------------------------------------ the card
def _lock_path() -> Path:
    return config.RUNS / ".active.lock"


def card_holder() -> dict[str, Any]:
    """The run that holds the card, when its pid is still alive."""

    payload = config.read_json(_lock_path(), {}) or {}
    if not isinstance(payload, dict):
        return {}
    pid = payload.get("pid")
    if isinstance(pid, int) and config.pid_alive(pid):
        return payload
    return {}


def _take_card(job_id: str) -> None:
    """Create ``runs/.active.lock`` exclusively, or say who has it."""

    path = _lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"run_id": f"eval-{job_id}", "pid": os.getpid(), "kind": "eval", "at": config.now_iso()}
    )
    for attempt in range(2):
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            holder = card_holder()
            if holder and attempt == 0:
                run_id = holder.get("run_id") or "another job"
                kind = "training" if holder.get("kind") != "eval" else "an eval"
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"The card is busy: run {run_id} is {kind}. An eval needs the whole card."
                    ),
                ) from None
            # A lock whose holder is gone is stale: clear it and try once more.
            try:
                path.unlink()
            except OSError:
                pass
            continue
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(payload)
        return
    raise HTTPException(status_code=409, detail="The card is busy: the lock could not be taken.")


def _release_card() -> None:
    payload = config.read_json(_lock_path(), {}) or {}
    if isinstance(payload, dict) and payload.get("pid") == os.getpid():
        try:
            _lock_path().unlink()
        except OSError:
            pass


# ------------------------------------------------------------------ commands
def _step_count(model: str) -> int:
    for root in config.MODEL_ROOTS:
        lineage = Path(root) / model / "lineage.json"
        try:
            payload = json.loads(lineage.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        try:
            return int(payload.get("steps_total") or 0)
        except (TypeError, ValueError):
            return 0
    return 0


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M")


def _dataset_args(form: dict[str, Any]) -> str:
    """The ``--dataset-args`` JSON: subsets and the needle window, when given."""

    subsets = [item.strip() for item in str(form.get("subsets") or "").split(",") if item.strip()]
    if not subsets:
        return str(form.get("dataset_args") or "")
    return json.dumps({"bfcl_v4": {"subset_list": subsets}})


def preview(form: dict[str, Any]) -> dict[str, Any]:
    """The exact command, and the files it will write, before it runs."""

    kind = str(form.get("kind") or "our")
    if kind == "our":
        model = str(form.get("model") or "bubba-7b-a1b")
        stage = str(form.get("stage") or "before")
        steps = _step_count(model)
        folder = config.EVALSCOPE / "reports" / f"{model}-step{steps:06d}-{stage}-{_stamp()}"
        argv = [
            sys.executable,
            str(config.PROJECT / "scripts" / "evalscope_bench.py"),
            "--stage",
            stage,
            "--model",
            model,
            "--datasets",
            str(form.get("datasets") or ""),
            "--limit",
            str(int(form.get("limit") or 0)),
            "--engine",
            str(form.get("engine") or "pytorch"),
            "--ctx",
            str(int(form.get("ctx") or 4096)),
            "--no-server",
        ]
        if form.get("label"):
            argv += ["--label", str(form["label"])]
        if form.get("dataset_args"):
            argv += ["--dataset-args", str(form["dataset_args"])]
        if form.get("batch_size"):
            argv += ["--batch-size", str(int(form["batch_size"]))]
        notes = [
            f"Writes {folder.name}/scores.json and summary.md.",
            "Needs the model server on port "
            f"{ENGINE_PORTS.get(str(form.get('engine') or 'pytorch'), 8011)}.",
        ]
        outputs = {
            "folder": str(folder),
            "files": ["scores.json", "summary.md"],
        }
    else:
        name = str(form.get("output") or "site-run")
        folder = config.EVALSCOPE / "reports" / name
        argv = [
            str(config.EVALSCOPE / ".venv" / "Scripts" / "evalscope.exe"),
            "eval",
            "--model",
            str(form.get("model") or "bubba-7b-a1b"),
            "--api-url",
            f"http://127.0.0.1:{ENGINE_PORTS.get(str(form.get('engine') or 'pytorch'), 8011)}/v1",
            "--api-key",
            "none",
            "--eval-type",
            "openai_api",
            "--datasets",
            *[item.strip() for item in str(form.get("datasets") or "").split(",") if item.strip()],
            "--limit",
            str(int(form.get("limit") or 0)),
            "--work-dir",
            str(folder),
            "--no-timestamp",
            "--ignore-errors",
        ]
        args = _dataset_args(form)
        if args:
            argv += ["--dataset-args", args]
        notes = [
            f"Writes {folder.name}/reports/, predictions/ and reviews/.",
            "The dashboard scans this folder, so the run shows up there at once.",
        ]
        outputs = {
            "folder": str(folder),
            "files": ["reports/", "predictions/", "reviews/", "logs/"],
        }
    return {
        "kind": kind,
        "command": subprocess.list2cmdline(argv),
        "argv": argv,
        "outputs": outputs,
        "notes": notes,
    }


# ------------------------------------------------------------------ the jobs
def _new_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"eval-{stamp}-{secrets.token_hex(2)}"


PROGRESS_RE = re.compile(r"Evaluating\[([^\]]+)\]:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)")
OVERALL_RE = re.compile(r"Running\[eval\]:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)")


def progress_from_log(text: str) -> dict[str, Any]:
    """Rows done out of rows total, and the dataset running now."""

    dataset = None
    done = total = None
    for match in PROGRESS_RE.finditer(text):
        dataset = match.group(1)
        done, total = int(match.group(2)), int(match.group(3))
    overall = None
    for match in OVERALL_RE.finditer(text):
        overall = {"done": int(match.group(1)), "total": int(match.group(2))}
    return {"dataset": dataset, "done": done, "total": total, "overall": overall}


class EvalManager:
    """One eval at a time, as a child process, with the card lock held."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: str | None = None
        self._process: subprocess.Popen[bytes] | None = None

    @property
    def root(self) -> Path:
        return config.DATA / "eval" / "jobs"

    @staticmethod
    def _valid_id(job_id: str) -> str:
        text = str(job_id or "")
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", text) or text in {".", ".."}:
            raise HTTPException(status_code=400, detail="invalid eval id")
        return text

    def job_dir(self, job_id: str) -> Path:
        root = self.root.resolve()
        folder = (root / self._valid_id(job_id)).resolve()
        if not folder.is_relative_to(root):
            raise HTTPException(status_code=400, detail="invalid eval path")
        return folder

    def _write_job(self, folder: Path, **fields: Any) -> dict[str, Any]:
        from . import lockfile

        return lockfile.update_json(folder / "job.json", **fields, updated_at=config.now_iso())

    def _running_locked(self) -> str | None:
        if self._active and self._process is not None and self._process.poll() is None:
            return self._active
        return None

    def _foreign_running(self) -> str | None:
        for item in self.jobs():
            if item.get("state") in ACTIVE_STATES and config.pid_alive(int(item.get("pid") or 0)):
                return str(item.get("job_id") or "") or None
        return None

    def active(self) -> str | None:
        with self._lock:
            job_id = self._running_locked()
            if job_id:
                return job_id
            self._active = None
            self._process = None
        return self._foreign_running()

    def jobs(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return items
        for folder in self.root.iterdir():
            if not folder.is_dir():
                continue
            payload = config.read_json(folder / "job.json", {}) or {}
            if isinstance(payload, dict) and payload:
                payload.setdefault("job_id", folder.name)
                items.append(payload)
        items.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        return items

    def availability(self) -> dict[str, Any]:
        """Whether a run can start now, and the plain sentence that says why not."""

        holder = card_holder()
        if holder:
            run_id = holder.get("run_id") or "another job"
            kind = "training" if holder.get("kind") != "eval" else "an eval"
            return {
                "available": False,
                "reason": f"The card is busy: run {run_id} is {kind}. An eval needs the whole card.",
                "holder": holder,
            }
        active = self.active()
        if active:
            return {
                "available": False,
                "reason": f"Eval {active} is already running.",
                "holder": None,
            }
        status = serving.manager.status()
        return {
            "available": True,
            "reason": "ready",
            "holder": None,
            "server": {
                "running": bool(status.get("running")),
                "port": status.get("port"),
                "model": status.get("model_id") or status.get("model"),
            },
        }

    # ---------------------------------------------------------------- start
    def start(self, form: dict[str, Any]) -> str:
        if not isinstance(form, dict):
            raise HTTPException(status_code=400, detail="the form must be an object")
        kind = str(form.get("kind") or "our")
        if kind not in {"our", "evalscope"}:
            raise HTTPException(status_code=400, detail="unknown form")
        plan = preview(form)
        with self._lock:
            mine = self._running_locked()
            if mine:
                raise HTTPException(status_code=409, detail=f"eval {mine} is already running")
            other = self._foreign_running()
            if other:
                raise HTTPException(status_code=409, detail=f"eval {other} is already running")
            job_id = _new_id()
            # The card lock is taken before the folder exists, so a refusal
            # leaves nothing behind.
            _take_card(job_id)
            folder = self.job_dir(job_id)
            folder.mkdir(parents=True, exist_ok=True)
            config.write_json(folder / "form.json", form)
            config.write_json(
                folder / "job.json",
                {
                    "job_id": job_id,
                    "kind": kind,
                    "state": "starting",
                    "pid": None,
                    "command": plan["command"],
                    "outputs": plan["outputs"],
                    "label": form.get("label"),
                    "created_at": config.now_iso(),
                },
            )
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            log_path = folder / "run.log"
            handle = None
            try:
                handle = log_path.open("ab")
                process = subprocess.Popen(
                    plan["argv"],
                    cwd=str(config.PROJECT),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
            except OSError as exc:
                _release_card()
                self._write_job(
                    folder,
                    state="failed",
                    error=str(exc),
                    message=f"could not start the eval: {exc}",
                    finished_at=config.now_iso(),
                )
                raise HTTPException(
                    status_code=500, detail=f"could not start the eval: {exc}"
                ) from exc
            finally:
                if handle is not None:
                    handle.close()
            self._active = job_id
            self._process = process
            self._write_job(folder, state="running", pid=process.pid, message="eval running")
            threading.Thread(
                target=self._watch,
                args=(job_id, folder, process),
                name=f"watch-{job_id}",
                daemon=True,
            ).start()
            self._prune(job_id)
        return job_id

    def _watch(self, job_id: str, folder: Path, process: subprocess.Popen[bytes]) -> None:
        try:
            code = process.wait()
        except Exception:  # noqa: BLE001 - the watchdog must never crash the server
            LOG.exception("eval watchdog could not wait for %s", job_id)
            code = -1
        finally:
            _release_card()
        if not folder.is_dir():
            with self._lock:
                if self._active == job_id:
                    self._active = None
                    self._process = None
            return
        current = config.read_json(folder / "job.json", {}) or {}
        if current.get("state") not in {"completed", "failed", "stopped"}:
            self._write_job(
                folder,
                state="completed" if code == 0 else "failed",
                message="eval finished" if code == 0 else f"eval exited with code {code}",
                error=None if code == 0 else f"exit code {code}",
                finished_at=config.now_iso(),
            )
        with self._lock:
            if self._active == job_id:
                self._active = None
                self._process = None

    def _prune(self, keep_id: str) -> None:
        for item in self.jobs()[KEEP:]:
            job_id = str(item.get("job_id") or "")
            if not job_id or job_id == keep_id or item.get("state") in ACTIVE_STATES:
                continue
            folder = self.root / job_id
            try:
                for path in folder.iterdir():
                    path.unlink()
                folder.rmdir()
            except OSError:
                pass

    # ---------------------------------------------------------------- status
    def status(self, job_id: str | None = None) -> dict[str, Any]:
        active = self.active()
        chosen = job_id or active
        if not chosen:
            latest = self.jobs()
            chosen = str(latest[0].get("job_id")) if latest else None
        if not chosen:
            return {"job": None, "running": False, "availability": self.availability()}
        folder = self.job_dir(chosen)
        job = config.read_json(folder / "job.json", {}) or {}
        if not isinstance(job, dict) or not job:
            raise HTTPException(status_code=404, detail="no such eval")
        log_path = folder / "run.log"
        text, _ = config.tail_text(log_path, 0, 65536, tail=True) if log_path.is_file() else ("", 0)
        progress = progress_from_log(text)
        started = job.get("started_at") or job.get("created_at")
        elapsed = None
        if started:
            try:
                began = datetime.fromisoformat(str(started))
                elapsed = round((datetime.now(began.tzinfo) - began).total_seconds(), 1)
            except ValueError:
                elapsed = None
        scores: dict[str, Any] = {}
        scores_path = Path(str((job.get("outputs") or {}).get("folder") or "")) / "scores.json"
        if scores_path.is_file():
            payload = config.read_json(scores_path, {}) or {}
            scores = payload.get("scores") or {}
        return {
            "job": job,
            "job_id": chosen,
            "running": chosen == active,
            "state": job.get("state"),
            "progress": progress,
            "elapsed_s": elapsed,
            "log_tail": "\n".join(text.splitlines()[-40:]),
            "scores": scores,
            "outputs": job.get("outputs") or {},
            "availability": self.availability(),
        }

    def stop(self, job_id: str | None = None) -> dict[str, Any]:
        chosen = job_id or self.active()
        if not chosen:
            return {"ok": True, "message": "nothing is running"}
        folder = self.job_dir(chosen)
        job = config.read_json(folder / "job.json", {}) or {}
        pid = int(job.get("pid") or 0)
        if pid:
            config.kill_tree(pid)
        self._write_job(
            folder, state="stopped", message="stopped by the owner", finished_at=config.now_iso()
        )
        _release_card()
        with self._lock:
            if self._active == chosen:
                self._active = None
                self._process = None
        return {"ok": True, "message": f"stopped {chosen}"}


class Dashboard:
    """``evalscope service`` as a child of this process, on 127.0.0.1 only."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None

    @property
    def log_path(self) -> Path:
        return config.DATA / "eval" / "dashboard.log"

    def _health(self) -> bool:
        try:
            with urllib.request.urlopen(
                f"http://{DASHBOARD_HOST}:{DASHBOARD_PORT}/health", timeout=2
            ) as reply:
                return int(getattr(reply, "status", 0)) == 200
        except (urllib.error.URLError, OSError):
            return False

    def tail(self, lines: int = 12) -> str:
        """The last lines of the dashboard's log, for a start that died."""

        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        rows = [row for row in text.splitlines() if row.strip()]
        return "\n".join(rows[-lines:])

    def status(self) -> dict[str, Any]:
        with self._lock:
            process = self._process
            pid = process.pid if process is not None and process.poll() is None else None
        return {
            "running": self._health(),
            "pid": pid,
            "port": DASHBOARD_PORT,
            "url": f"http://{DASHBOARD_HOST}:{DASHBOARD_PORT}/",
            "log": str(self.log_path),
        }

    def start(self) -> dict[str, Any]:
        if self._health():
            return {"ok": True, "message": "the dashboard is already up", **self.status()}
        exe = config.EVALSCOPE / ".venv" / "Scripts" / "evalscope.exe"
        if not exe.is_file():
            raise HTTPException(status_code=500, detail=f"EvalScope is not installed at {exe}")
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return {"ok": True, "message": "the dashboard is starting", **self.status()}
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = self.log_path.open("ab")
            try:
                self._process = subprocess.Popen(
                    [
                        str(exe),
                        "service",
                        "--host",
                        DASHBOARD_HOST,
                        "--port",
                        str(DASHBOARD_PORT),
                        "--outputs",
                        str(config.EVALSCOPE / "reports"),
                    ],
                    cwd=str(config.EVALSCOPE),
                    # The service prints emoji. Inherited as cp1252, a child
                    # dies on the first print and never binds the port.
                    env={
                        **os.environ,
                        "PYTHONIOENCODING": "utf-8",
                        "PYTHONUTF8": "1",
                        "PYTHONUNBUFFERED": "1",
                    },
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
            except OSError as exc:
                raise HTTPException(
                    status_code=500, detail=f"could not start the dashboard: {exc}"
                ) from exc
            finally:
                handle.close()
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            if self._health():
                return {"ok": True, "message": "the dashboard is up", **self.status()}
            with self._lock:
                process = self._process
            # A child that has exited never binds the port. Read its log now
            # instead of making the owner wait out the whole budget.
            code = process.poll() if process is not None else None
            if code is not None:
                tail = self.tail()
                return {
                    "ok": False,
                    "message": (
                        f"the dashboard stopped on start (exit code {code}); "
                        f"its log says: {tail or 'nothing'}"
                    ),
                    "log_tail": tail,
                    "exit_code": code,
                    **self.status(),
                }
            time.sleep(0.5)
        return {
            "ok": False,
            "message": "the dashboard did not answer /health in 25 s; see its log",
            **self.status(),
        }

    def stop(self) -> dict[str, Any]:
        with self._lock:
            process = self._process
            self._process = None
        if process is not None and process.poll() is None:
            config.kill_tree(process.pid)
            return {"ok": True, "message": "the dashboard is stopped", **self.status()}
        return {"ok": True, "message": "the dashboard was not running", **self.status()}


manager = EvalManager()
dashboard = Dashboard()
