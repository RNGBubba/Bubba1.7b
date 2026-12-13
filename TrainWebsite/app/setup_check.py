"""The first-run check and the safe setup steps.

The page must tell a person what this PC has before it asks them to train or
serve anything.  This module only reads the machine, except for the one repair
the setup button may make: create an empty memory store with the project's own
schema.  It does not change the running Python.  It never downloads weights, changes a
driver, frees disk space or stops another program.  Those are named as actions
and the sequence stops there.

Everything is injectable so the tests can describe a whole machine without a
card, a model or the owner's live store.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from . import config, site_store

MIN_FREE_BYTES = 20_000_000_000
MIN_VRAM_MIB = 11_264
MIN_PYTHON = (3, 12)
MARKER_NAME = "setup.json"
CHECK_ORDER = (
    "windows",
    "python",
    "venv",
    "torch",
    "base",
    "model",
    "disk_project",
    "disk_model",
    "store",
    "port",
)
NEEDS = (
    ("Windows", "Windows 10 or 11. This site is local-only and Windows-only."),
    ("Python", "Python 3.12 or newer, running in a local virtual environment."),
    ("Card", "One NVIDIA card with 12 GB or more for training; the setup check reads the card but does not load a model."),
    ("Disk", "At least 20 GB free on the project drive and 20 GB on the model drive."),
    ("Model", "The LFM3-1.7B folder: config.json, a tokenizer and weights. The public copy is at huggingface.co/LiquidAI/LFM3-1.7B and needs no account."),
    ("Memory", "A local memory store at store/memory.sqlite3."),
    ("Port", "The local site port, normally 8765."),
)

TorchProbe = Callable[[Path], dict[str, Any]]
FreeBytes = Callable[[Path], int]
PortProbe = Callable[[int], dict[str, Any]]


def _action(value: str, fallback: str) -> str:
    """No failed check may show an empty action."""

    return value.strip() or fallback


def _free_bytes(path: Path) -> int:
    """Free space on the nearest existing parent of ``path``."""

    probe = path
    for _ in range(8):
        try:
            return int(shutil.disk_usage(probe).free)
        except OSError:
            if probe.parent == probe:
                break
            probe = probe.parent
    return 0


def _listener_pid(port: int) -> int | None:
    """The pid listening on ``port``, or None.

    ``psutil`` can need administrator rights for another user's socket.  A
    failure to read it must not turn a free port into a failure; the page then
    says the check could not name a holder.
    """

    try:
        for connection in psutil.net_connections(kind="tcp"):
            if not connection.laddr or connection.laddr.port != int(port):
                continue
            if connection.status != psutil.CONN_LISTEN:
                continue
            return int(connection.pid) if connection.pid else 0
    except (psutil.Error, OSError):
        return None
    return None


def _own_process(pid: int) -> bool:
    if pid in {os.getpid(), os.getppid()}:
        return True
    try:
        process = psutil.Process(pid)
        command = " ".join(process.cmdline()).lower()
        return "uvicorn" in command and str(config.PROJECT).lower() in command
    except (psutil.Error, OSError):
        return False


def _port_state(port: int) -> dict[str, Any]:
    pid = _listener_pid(port)
    if pid is None:
        # A listener may exist but psutil cannot name it.  A bind is the one
        # check we can make without guessing.
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
        except OSError:
            return {
                "free": False,
                "detail": f"Port {port} is in use.",
                "action": f"Stop the program on port {port}, then run the check again.",
            }
        return {"free": True, "detail": f"Port {port} is free.", "action": ""}
    if _own_process(pid):
        return {
            "free": True,
            "detail": f"This site is using port {port}.",
            "action": "",
        }
    name = ""
    try:
        name = psutil.Process(pid).name()
    except (psutil.Error, OSError):
        pass
    return {
        "free": False,
        "detail": f"Port {port} is used by {name or 'another program'} (pid {pid}).",
        "action": f"Stop that program, or choose another local site port, then run the check again.",
    }


def _probe_torch(python: Path) -> dict[str, Any]:
    """Read CUDA from the interpreter that runs torch, in a child process."""

    if not python.is_file():
        return {
            "ok": False,
            "detail": f"The trainer Python is missing: {python}.",
            "action": "Install Python 3.12 or newer and PyTorch with CUDA, then run the setup check again.",
        }
    code = (
        "import json, sys\n"
        "try:\n"
        "    import torch\n"
        "    info = {'ok': True, 'torch': torch.__version__, "
        "'cuda_version': torch.version.cuda, 'cuda': bool(torch.cuda.is_available()), "
        "'name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "
        "'total_mib': int(torch.cuda.get_device_properties(0).total_memory / 1048576) if torch.cuda.is_available() else 0, "
        "'devices': int(torch.cuda.device_count()) if torch.cuda.is_available() else 0}\n"
        "    print(json.dumps(info))\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'ok': False, 'detail': f'{type(exc).__name__}: {exc}'}))\n"
        "    sys.exit(3)\n"
    )
    try:
        result = subprocess.run(
            [str(python), "-c", code],
            cwd=str(config.PROJECT),
            capture_output=True,
            text=True,
            timeout=25,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "ok": False,
            "detail": f"The torch check did not run: {exc}.",
            "action": "Run the check again. If it still fails, open Start-TrainWebsite.cmd in a command window.",
        }
    lines = [line for line in (result.stdout or "").splitlines() if line.strip()]
    payload: dict[str, Any] = {}
    if lines:
        try:
            payload = json.loads(lines[-1])
        except ValueError:
            payload = {}
    if not isinstance(payload, dict) or not payload.get("ok"):
        detail = str(payload.get("detail") or (result.stderr or result.stdout or "torch did not answer").strip()[-300:])
        return {
            "ok": False,
            "detail": f"torch could not load: {detail}",
            "action": f"Install PyTorch with CUDA in {python}. Use the command in the README, then run the check again.",
        }
    if not payload.get("cuda"):
        return {
            "ok": False,
            "detail": "PyTorch is installed, but it cannot see a CUDA card.",
            "action": "Install the CUDA build of PyTorch and update the NVIDIA driver, then run the check again.",
        }
    total_mib = int(payload.get("total_mib") or 0)
    if total_mib and total_mib < MIN_VRAM_MIB:
        return {
            "ok": False,
            "detail": f"{payload.get('name') or 'The NVIDIA card'} has {total_mib / 1024:.1f} GB; training needs about 12 GB.",
            "action": "Use a 12 GB NVIDIA card for training, or change the trainer to a smaller model, then run the check again.",
        }
    detail = (
        f"{payload.get('name') or 'NVIDIA card'}; torch {payload.get('torch')}, "
        f"CUDA {payload.get('cuda_version') or 'not reported'}"
    )
    if total_mib:
        detail += f", {total_mib:,} MiB"
    return {"ok": True, "detail": detail + ".", "action": ""}


def _store_problem(store: Path) -> str | None:
    """A plain reason the store is not usable, or None."""

    if not store.is_file():
        return "The memory store is missing."
    try:
        connection = sqlite3.connect(
            f"file:{store.resolve().as_posix()}?mode=ro",
            uri=True,
            timeout=5.0,
        )
        try:
            connection.execute("PRAGMA query_only=ON")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            check = str(connection.execute("PRAGMA quick_check").fetchone()[0])
        finally:
            connection.close()
    except (OSError, sqlite3.Error) as exc:
        return f"The memory store cannot be read: {exc}."
    if check.lower() != "ok":
        return f"The memory store did not pass its read check: {check}."
    if version < 4:
        return f"The memory store is an older schema ({version}); this build needs version 4."
    return None


def _base_path(paths: dict[str, Any], root: Path) -> Path | None:
    raw = str(paths.get("base_model") or "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    return path if path.is_absolute() else root / path


def _model_files(base: Path | None) -> tuple[bool, str]:
    if base is None:
        return False, "No base folder is named in configs/paths.json."
    if not base.is_dir():
        return False, f"The base folder is missing: {base}."
    config_file = base / "config.json"
    tokenizer = any((base / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json"))
    weights = any(base.glob("*.safetensors")) or any(base.glob("*.bin")) or any(base.glob("*.gguf"))
    missing = []
    if not config_file.is_file():
        missing.append("config.json")
    if not tokenizer:
        missing.append("a tokenizer file")
    if not weights:
        missing.append("a weight file (.safetensors, .bin or .gguf)")
    if missing:
        return False, f"{base} is missing {', '.join(missing)}."
    return True, f"{base} has config.json, a tokenizer and weights."


def _row(
    key: str,
    label: str,
    ok: bool,
    detail: str,
    *,
    action: str = "",
) -> dict[str, Any]:
    return {
        "key": key,
        "label": label,
        "ok": bool(ok),
        "state": "found" if ok else "missing",
        "detail": detail,
        "action": "" if ok else _action(action, "Fix this item, then run the check again."),
    }


def diagnose(
    root: Path | str | None = None,
    *,
    paths: dict[str, Any] | None = None,
    platform_name: str | None = None,
    python_version: tuple[int, ...] | None = None,
    site_python: Path | str | None = None,
    site_prefix: Path | str | None = None,
    site_base_prefix: Path | str | None = None,
    store_path: Path | str | None = None,
    port: int | None = None,
    torch_python: Path | str | None = None,
    torch_probe: TorchProbe | None = None,
    free_bytes: FreeBytes | None = None,
    port_probe: PortProbe | None = None,
) -> dict[str, Any]:
    """Inspect one machine.  Every missing check carries a next action."""

    project = Path(root or config.PROJECT)
    path_map = dict(paths or {"base_model": str(config.base_model_path() or "")})
    base = _base_path(path_map, project)
    # The site must run inside a local virtual environment with the web app.
    # The check reads the active environment, not merely a .venv file: the
    # trainer Python on this machine is a separate environment, and an empty
    # .venv is not an environment the site can use.
    active_python = Path(site_python) if site_python else Path(sys.executable)
    active_prefix = Path(site_prefix) if site_prefix else Path(sys.prefix)
    base_prefix = Path(site_base_prefix) if site_base_prefix else Path(sys.base_prefix)
    in_venv = active_prefix.resolve() != base_prefix.resolve()
    store = Path(store_path) if store_path else project / "store" / "memory.sqlite3"
    site_port = int(port or (site_store.settings().get("server") or {}).get("port") or 8765)
    free = free_bytes or _free_bytes
    port_state = (port_probe or _port_state)(site_port)
    system = platform_name or platform.system()
    version = tuple(python_version or sys.version_info[:3])
    trainer = Path(torch_python) if torch_python else Path(config.trainer_python())

    checks: list[dict[str, Any]] = []
    checks.append(
        _row(
            "windows",
            "Windows",
            system.lower() == "windows",
            f"Detected {system}." if system else "The operating system was not reported.",
            action="Run this site on Windows 10 or 11.",
        )
    )
    py_text = ".".join(str(part) for part in version)
    checks.append(
        _row(
            "python",
            "Python",
            version >= MIN_PYTHON,
            f"Python {py_text} is running the site.",
            action="Install Python 3.12 or newer, then run Start-TrainWebsite.cmd again.",
        )
    )
    checks.append(
        _row(
            "venv",
            "Local Python environment",
            in_venv and active_python.is_file(),
            (
                f"The site runs from the local environment {active_prefix}."
                if in_venv and active_python.is_file()
                else f"The site is not running from a local virtual environment (Python: {active_python})."
            ),
            action="Run Start-TrainWebsite.cmd. It creates and uses the local .venv.",
        )
    )
    torch_state = (torch_probe or _probe_torch)(trainer)
    checks.append(
        _row(
            "torch",
            "PyTorch with CUDA",
            bool(torch_state.get("ok")),
            str(torch_state.get("detail") or "torch did not report a state."),
            action=str(
                torch_state.get("action")
                or f"Install the CUDA build of PyTorch in {trainer}, then run the check again."
            ),
        )
    )
    checks.append(
        _row(
            "base",
            "Base folder",
            base is not None and base.is_dir(),
            f"The base folder is {base}." if base and base.is_dir() else (
                f"The base folder is missing: {base}." if base else "configs/paths.json does not name a base_model folder."
            ),
            action=(
                f"Put the LFM3-1.7B folder at {base or 'a local folder'} and set base_model in configs/paths.json. "
                "The public files are at huggingface.co/LiquidAI/LFM3-1.7B and need no account or token. "
                "This page does not download them."
            ),
        )
    )
    files_ok, files_detail = _model_files(base)
    checks.append(
        _row(
            "model",
            "Model files",
            files_ok,
            files_detail,
            action=(
                "Add config.json, a tokenizer file and at least one weight file to the base folder. "
                "Download the public folder from huggingface.co/LiquidAI/LFM3-1.7B (no account or token). "
                "The LFM Open License v1.0 applies; the text is in MODEL_CARD.md."
            ),
        )
    )
    project_free = int(free(project))
    drive = project.drive or str(project)
    checks.append(
        _row(
            "disk_project",
            "Project drive space",
            project_free >= MIN_FREE_BYTES,
            f"{drive} has {_bytes(project_free)} free; {_bytes(MIN_FREE_BYTES)} is needed.",
            action=f"Free at least {_bytes(MIN_FREE_BYTES)} on {drive}, then run the check again.",
        )
    )
    model_path = base or project
    model_free = int(free(model_path))
    model_drive = model_path.drive or str(model_path)
    checks.append(
        _row(
            "disk_model",
            "Model drive space",
            base is not None and model_free >= MIN_FREE_BYTES,
            (
                f"{model_drive} has {_bytes(model_free)} free; {_bytes(MIN_FREE_BYTES)} is needed."
                if base is not None
                else "The model drive is unknown until the base folder is set."
            ),
            action=(
                f"Free at least {_bytes(MIN_FREE_BYTES)} on {model_drive}, then run the check again."
                if base is not None
                else "Set base_model in configs/paths.json to the folder that holds LFM3."
            ),
        )
    )
    store_issue = _store_problem(store)
    checks.append(
        _row(
            "store",
            "Memory store",
            store_issue is None,
            f"The store is {store}." if store_issue is None else f"{store_issue} ({store}).",
            action="Start the site once to create an empty store, or run the setup button to make one.",
        )
    )
    in_use = not bool(port_state.get("free"))
    checks.append(
        _row(
            "port",
            f"Local port {site_port}",
            not in_use,
            str(port_state.get("detail") or f"Port {site_port} is free."),
            action=str(port_state.get("action") or f"Stop the program on port {site_port}, then run the check again."),
        )
    )
    by_key = {item["key"]: item for item in checks}
    ordered = [by_key[key] for key in CHECK_ORDER]
    first = next((item for item in ordered if not item["ok"]), None)
    return {
        "project": str(project),
        "port": site_port,
        "base_model": str(base) if base else None,
        "store": str(store),
        "ready": first is None,
        "first_failure": first,
        "checks": ordered,
        "needs": [{"label": label, "detail": detail} for label, detail in NEEDS],
        "summary": (
            "This PC is ready."
            if first is None
            else f"{sum(not item['ok'] for item in ordered)} check(s) need attention. Fix {first['label']} first."
        ),
    }


def _bytes(value: int) -> str:
    number = float(max(0, value))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if number < 1000 or unit == "TB":
            return f"{number:.0f} {unit}" if unit == "B" else f"{number:.1f} {unit}"
        number /= 1000
    return f"{number:.1f} TB"


def _marker() -> dict[str, Any]:
    value = site_store.read_json(site_store.site_root() / MARKER_NAME, {})
    return value if isinstance(value, dict) else {}


def flag() -> dict[str, Any]:
    """The cheap first-run flag.  No torch child and no disk walk."""

    marker = _marker()
    completed = bool(marker.get("completed_at"))
    return {
        "completed": completed,
        "completed_at": marker.get("completed_at"),
        "first_run": not completed,
    }


def status(**kwargs: Any) -> dict[str, Any]:
    payload = diagnose(**kwargs)
    marker = _marker()
    completed = bool(marker.get("completed_at"))
    payload["completed"] = completed
    payload["completed_at"] = marker.get("completed_at")
    payload["first_run"] = not completed
    payload["completed_checks"] = marker.get("checks") if completed else None
    return payload


def _repair_store(project: Path, store: Path) -> None:
    if store.exists():
        return
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(project)!r})\n"
        "from bubba.cognition.memory.db import connect\n"
        f"connection = connect({str(store)!r})\n"
        "connection.close()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(project),
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": str(project)},
    )
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or "store could not be created").strip()[-400:])


def run(**kwargs: Any) -> dict[str, Any]:
    """Run the safe missing steps in order and stop at the first failure."""

    def current() -> dict[str, Any]:
        return diagnose(**kwargs)

    before = current()
    steps: list[dict[str, Any]] = []
    for check in before["checks"]:
        if check["ok"]:
            steps.append(
                {
                    "key": check["key"],
                    "label": check["label"],
                    "state": "found",
                    "detail": check["detail"],
                    "action": "",
                }
            )
            continue
        try:
            if check["key"] == "store":
                project = Path(str(kwargs.get("root") or config.PROJECT))
                store = Path(
                    str(kwargs.get("store_path") or project / "store" / "memory.sqlite3")
                )
                _repair_store(project, store)
            else:
                steps.append(
                    {
                        "key": check["key"],
                        "label": check["label"],
                        "state": "failed",
                        "detail": check["detail"],
                        "action": check["action"],
                    }
                )
                break
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            steps.append(
                {
                    "key": check["key"],
                    "label": check["label"],
                    "state": "failed",
                    "detail": str(exc),
                    "action": check["action"],
                }
            )
            break
        after = {item["key"]: item for item in current()["checks"]}[check["key"]]
        steps.append(
            {
                "key": check["key"],
                "label": check["label"],
                "state": "fixed" if after["ok"] else "failed",
                "detail": after["detail"],
                "action": "" if after["ok"] else after["action"],
            }
        )
        if not after["ok"]:
            break
    final = status(**kwargs)
    failed = [item for item in steps if item["state"] == "failed"]
    final["steps"] = steps
    final["stopped_at"] = failed[0]["label"] if failed else None
    final["stopped_reason"] = failed[0]["detail"] if failed else None
    return final


def complete(**kwargs: Any) -> dict[str, Any]:
    payload = diagnose(**kwargs)
    if not payload["ready"]:
        first = payload["first_failure"] or {}
        raise site_store.SiteError(
            409,
            "setup_incomplete",
            f"Setup is not ready: {first.get('detail') or 'a check is missing.'}",
            action=str(first.get("action") or "Fix the first missing item, then run the check again."),
        )
    site_store.write_json(
        site_store.site_root() / MARKER_NAME,
        {
            "completed_at": site_store.now_iso(),
            "project": payload["project"],
            "checks": [item["key"] for item in payload["checks"] if item["ok"]],
        },
    )
    return status(**kwargs)
