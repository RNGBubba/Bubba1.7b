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
MIN_PYTHON = (3, 12)
MARKER_NAME = "setup.json"
CHECK_ORDER = (
    "windows",
    "python",
    "venv",
    "torch",
    "base",
    "model",
    "fit",
    "disk_project",
    "disk_model",
    "store",
    "port",
)
NEEDS = (
    ("Windows", "Windows 10 or 11. This site is local-only and Windows-only."),
    ("Python", "Python 3.12 or newer, running in a local virtual environment."),
    ("Card", "One NVIDIA card. The next step tests the chosen quant and context against its free memory; it does not assume a card size."),
    ("Disk", "At least 20 GB free on the project drive and 20 GB on the model drive."),
    ("Model", "The Bubba1.7b base folder: config.json, a tokenizer and weights. The public source is the model_source setting in configs/paths.json; no account is needed."),
    ("Memory", "A local memory store at store/memory.sqlite3."),
    ("Port", "The local site port, normally 8765."),
)

# The quant files we plan to offer. The bytes always come from a file on disk;
# there is no size table here. Q3_K_M is planned and has no file yet.
QUANT_ORDER = ("F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M")
PLANNED_QUANTS = {"Q3_K_M"}
CONTEXT_CHOICES = (4096, 8192, 16384, 32768, 65536, 131_072, 262_144)
DEFAULT_CONTEXT = 8192
DEFAULT_QUANT = "Q4_K_M"
# Measured on the RTX 3060: llama.cpp's KV buffer is 1,636 MiB at a 262,144-token
# window with q8_0 K and V. Smaller windows are scaled from that measured point
# and labelled an estimate. The quant file size is always read from the file.
KV_MEASURED_MIB = 1_636
KV_MEASURED_CONTEXT = 262_144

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


def _no_cuda_detail() -> tuple[str, str]:
    """Say why no CUDA card is usable, without turning it into a size failure."""

    exe = shutil.which("nvidia-smi")
    if not exe:
        return (
            "No NVIDIA card or driver is visible: nvidia-smi was not found.",
            "Use an NVIDIA card and install its current driver, then run the check again. A non-NVIDIA card cannot use this path.",
        )
    try:
        result = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        names = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        names = []
    if names:
        return (
            f"NVIDIA card found ({', '.join(names)}), but PyTorch cannot use it. The driver or the CUDA PyTorch build is wrong.",
            "Update the NVIDIA driver and install the CUDA build of PyTorch, then run the check again.",
        )
    return (
        "nvidia-smi reports no NVIDIA card. This machine has no NVIDIA GPU, or its driver is missing.",
        "Use an NVIDIA card and install its current driver, then run the check again. A non-NVIDIA card cannot use this path.",
    )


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
        "'free_mib': int(torch.cuda.mem_get_info(0)[0] / 1048576) if torch.cuda.is_available() else 0, "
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
        if not payload.get("cuda_version"):
            return {
                "ok": False,
                "detail": "This is a CPU-only build of PyTorch; it cannot use an NVIDIA card.",
                "action": "Install the CUDA build of PyTorch, then run the check again.",
            }
        detail, action = _no_cuda_detail()
        return {"ok": False, "detail": detail, "action": action}
    total_mib = int(payload.get("total_mib") or 0)
    free_mib = int(payload.get("free_mib") or 0)
    detail = (
        f"{payload.get('name') or 'NVIDIA card'}; torch {payload.get('torch')}, "
        f"CUDA {payload.get('cuda_version') or 'not reported'}"
    )
    if total_mib:
        detail += f", {total_mib:,} MiB total"
    if free_mib:
        detail += f", {free_mib:,} MiB free"
    return {
        "ok": True,
        "detail": detail + ".",
        "action": "",
        "name": payload.get("name"),
        "total_mib": total_mib,
        "free_mib": free_mib,
    }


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


def _serving_gguf(project: Path) -> Path | None:
    """The GGUF the serving config names, if the file still exists."""

    path = project / "configs" / "serving-llamacpp.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    raw = str(payload.get("gguf") or "").strip() if isinstance(payload, dict) else ""
    if not raw:
        return None
    value = Path(raw).expanduser()
    return value if value.is_absolute() else project / value


def _quant_label(path: Path) -> str:
    """Q4_K_M from the base Q4_K_M.gguf file, with no fixed file name."""

    return path.stem.rsplit("-", 1)[-1].upper()


def quant_options(
    base: Path | None = None,
    project: Path | None = None,
    files: list[Path | str] | None = None,
) -> list[dict[str, Any]]:
    """Every quant file on disk, plus the planned labels with no file.

    The bytes come from ``stat``.  No size is carried in this module's source.
    """

    project = Path(project or config.PROJECT)
    candidates: list[Path] = []
    if files is None:
        roots: list[Path] = []
        if base is not None and base.is_dir():
            roots.append(base)
        # The default scan is only for the real project. A test that uses a
        # temporary root must not see this machine's GGUF files.
        if project.resolve() == Path(config.PROJECT).resolve():
            roots.append(Path(config.GGUF))
            serving = _serving_gguf(project)
            if serving is not None:
                roots.append(serving.parent)
        for root in roots:
            try:
                candidates.extend(sorted(root.glob("*.gguf")) if root.is_dir() else [])
            except OSError:
                continue
    else:
        candidates = [Path(item) for item in files]
    found: dict[str, dict[str, Any]] = {}
    for path in candidates:
        if not path.is_file():
            continue
        if files is None and not any(
            token in path.name.lower() for token in ("lfm3", "bubba1.7b")
        ):
            continue
        label = _quant_label(path)
        if not label or label in found:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        found[label] = {
            "label": label,
            "path": str(path),
            "bytes": int(size),
            "built": True,
        }
    options: list[dict[str, Any]] = []
    for label in QUANT_ORDER:
        if label in found:
            options.append(found.pop(label))
        elif label in PLANNED_QUANTS:
            options.append({"label": label, "path": None, "bytes": None, "built": False})
    for label in sorted(found):
        options.append(found[label])
    return options


def _option(options: list[dict[str, Any]], label: str | None) -> dict[str, Any] | None:
    return next((item for item in options if item["label"] == label), None)


def selection(
    *,
    base: Path | None = None,
    project: Path | None = None,
    options: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The saved quant and context, or the honest default."""

    options = options if options is not None else quant_options(base, project)
    saved = site_store.settings().get("setup")
    saved = saved if isinstance(saved, dict) else {}
    built = [item for item in options if item["built"]]
    labels = {item["label"] for item in built}
    quant = str(saved.get("quant") or "")
    if quant not in labels:
        quant = DEFAULT_QUANT if DEFAULT_QUANT in labels else (built[0]["label"] if built else "")
    try:
        context = int(saved.get("context") or DEFAULT_CONTEXT)
    except (TypeError, ValueError):
        context = DEFAULT_CONTEXT
    if context not in CONTEXT_CHOICES:
        context = DEFAULT_CONTEXT
    chosen = _option(options, quant)
    return {
        "quant": quant or None,
        "context": context,
        "gguf": chosen.get("path") if chosen else None,
        "bytes": chosen.get("bytes") if chosen else None,
        "built": bool(chosen and chosen.get("built")),
    }


def select(
    quant: str,
    context: int,
    *,
    base: Path | None = None,
    project: Path | None = None,
    options: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Save one runnable choice.  A planned or missing quant is refused."""

    options = options if options is not None else quant_options(base, project)
    chosen = _option(options, str(quant or "").strip())
    if not chosen or not chosen.get("built"):
        raise site_store.SiteError(
            400, "quant_not_built",
            f"{quant or 'That quant'} has no file yet. Choose a built quant.",
            field="quant", action="Build the quant first, or choose a quant that exists.",
        )
    try:
        value = int(context)
    except (TypeError, ValueError):
        raise site_store.SiteError(400, "invalid_context", "Context must be a whole number.", field="context") from None
    if value not in CONTEXT_CHOICES:
        raise site_store.SiteError(
            400, "invalid_context",
            f"Context must be one of {', '.join(str(item) for item in CONTEXT_CHOICES)}.",
            field="context",
        )
    site_store.update_settings({"setup": {"quant": chosen["label"], "context": value, "chosen": True}})
    return selection(base=base, project=project, options=options)


def _kv_bytes(context: int) -> int:
    """The measured q8_0 KV anchor, scaled for another context (estimate)."""

    return int(round(KV_MEASURED_MIB * 1_048_576 * int(context) / KV_MEASURED_CONTEXT))


def _fit_rows(
    options: list[dict[str, Any]],
    choice: dict[str, Any],
    free_mib: int,
) -> list[dict[str, Any]]:
    """Every quant at the chosen context, with its measured file and fit."""

    context = int(choice["context"])
    free = int(free_mib or 0) * 1_048_576
    rows: list[dict[str, Any]] = []
    for option in options:
        row = dict(option)
        if not option.get("built"):
            row.update({
                "needs_bytes": None,
                "verdict": "not_built",
                "fits_context": None,
                "detail": "Not built yet. There is no file to measure.",
            })
            rows.append(row)
            continue
        need = int(option["bytes"]) + _kv_bytes(context)
        fits = bool(free) and need <= free
        smaller = [
            item for item in CONTEXT_CHOICES
            if item < context and int(option["bytes"]) + _kv_bytes(item) <= free
        ] if free else []
        if fits:
            verdict = "fits"
            detail = f"Fits at {context:,} tokens."
        elif smaller:
            verdict = "fits_smaller"
            detail = f"Fits at {max(smaller):,} tokens, not at {context:,}."
        else:
            verdict = "no_fit"
            detail = f"Does not fit at any offered context."
        row.update({
            "needs_bytes": need,
            "verdict": verdict,
            "fits_context": max(smaller) if (not fits and smaller) else None,
            "detail": detail,
        })
        rows.append(row)
    return rows


def _fit_check(
    choice: dict[str, Any],
    rows: list[dict[str, Any]],
    free_mib: int,
    name: str | None,
) -> dict[str, Any]:
    """Pass or fail the chosen quant/context, with the real shortfall."""

    chosen = _option(rows, choice.get("quant")) or {}
    context = int(choice["context"])
    free = int(free_mib or 0) * 1_048_576
    label = str(chosen.get("label") or choice.get("quant") or "the chosen quant")
    if not chosen.get("built") or not chosen.get("needs_bytes"):
        return {
            "ok": False,
            "detail": f"{label} has no file yet, so its memory cannot be measured.",
            "action": "Build that quant, or choose a quant that exists.",
            "status": "not_built",
        }
    need = int(chosen["needs_bytes"])
    if free and need <= free:
        return {
            "ok": True,
            "detail": (
                f"{label} at {context:,} tokens needs {_bytes(need)} "
                f"({_bytes(chosen['bytes'])} file + {_bytes(_kv_bytes(context))} KV estimate). "
                f"{name or 'The card'} has {_bytes(free)} free. Fits."
            ),
            "action": "",
            "status": "fits",
        }
    if not free:
        return {
            "ok": False,
            "detail": f"{label} at {context:,} tokens needs {_bytes(need)}; the card's free memory was not read.",
            "action": "Fix PyTorch with CUDA first, then run the check again.",
            "status": "unknown",
        }
    short = need - free
    alternatives = sorted(
        (
            item for item in rows
            if item.get("built")
            and item.get("label") != label
            and item.get("verdict") in {"fits", "fits_smaller"}
        ),
        key=lambda item: int(item.get("bytes") or 0),
    )
    smaller_contexts = [
        item for item in CONTEXT_CHOICES if int(chosen["bytes"]) + _kv_bytes(item) <= free
    ]
    parts: list[str] = []
    if smaller_contexts:
        parts.append(f"Choose {max(smaller_contexts):,} tokens with {label}; it fits.")
    if alternatives:
        alternative = alternatives[0]
        alternative_context = int(alternative.get("fits_context") or context)
        parts.append(f"Or choose {alternative['label']} at {alternative_context:,} tokens; it fits.")
    if not parts:
        parts.append(
            "No built quant fits this card at any offered context. "
            "Use a card with more free memory, or add a smaller quant file."
        )
    planned = next((item for item in rows if not item.get("built")), None)
    if planned and parts[0].startswith("Choose"):
        parts.append(f"{planned['label']} is planned but has no file yet.")
    return {
        "ok": False,
        "detail": (
            f"{label} at {context:,} tokens needs {_bytes(need)} "
            f"({_bytes(chosen['bytes'])} file + {_bytes(_kv_bytes(context))} KV estimate). "
            f"{name or 'The card'} has {_bytes(free)} free; short by {_bytes(short)}."
        ),
        "action": " ".join(parts),
        "status": "does_not_fit",
    }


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
    quant: str | None = None,
    context: int | None = None,
    quant_files: list[Path | str] | None = None,
) -> dict[str, Any]:
    """Inspect one machine.  Every missing check carries a next action."""

    project = Path(root or config.PROJECT)
    path_map = dict(paths or {"base_model": str(config.base_model_path() or "")})
    source = str(path_map.get("model_source") or config.MODEL_SOURCE or "").strip()
    source_text = source or "the model_source setting in configs/paths.json"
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
                f"Put the Bubba1.7b base folder at {base or 'a local folder'} and set base_model in configs/paths.json. "
                f"The public source is {source_text} "
                "and needs no account or token. This page does not download them."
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
                f"Download the public folder from {source_text} "
                "(no account or token). The LFM Open License v1.0 applies; the text is in MODEL_CARD.md."
            ),
        )
    )
    options = quant_options(base, project, quant_files)
    saved = selection(base=base, project=project, options=options) if (quant is None or context is None) else {}
    selected_quant = str(quant or saved.get("quant") or "")
    try:
        selected_context = int(context if context is not None else saved.get("context") or DEFAULT_CONTEXT)
    except (TypeError, ValueError):
        selected_context = DEFAULT_CONTEXT
    if selected_context not in CONTEXT_CHOICES:
        selected_context = DEFAULT_CONTEXT
    chosen = _option(options, selected_quant) or {}
    choice = {
        "quant": selected_quant or None,
        "context": selected_context,
        "gguf": chosen.get("path"),
        "bytes": chosen.get("bytes"),
        "built": bool(chosen.get("built")),
    }
    free_mib = int(torch_state.get("free_mib") or 0)
    fit_rows = _fit_rows(options, choice, free_mib)
    fit_state = _fit_check(choice, fit_rows, free_mib, torch_state.get("name"))
    checks.append(
        _row(
            "fit",
            "Quant fit",
            bool(fit_state["ok"]),
            str(fit_state["detail"]),
            action=str(fit_state["action"]),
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
                else "Set base_model in configs/paths.json to the folder that holds Bubba1.7b."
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
        "model_source": source or None,
        "store": str(store),
        "ready": first is None,
        "first_failure": first,
        "checks": ordered,
        "needs": [{"label": label, "detail": detail} for label, detail in NEEDS],
        "selection": choice,
        "context_choices": list(CONTEXT_CHOICES),
        "quant_options": fit_rows,
        "fit": fit_state,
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
    choice = payload.get("selection") or {}
    fit = payload.get("fit") or {}
    site_store.write_json(
        site_store.site_root() / MARKER_NAME,
        {
            "completed_at": site_store.now_iso(),
            "project": payload["project"],
            "checks": [item["key"] for item in payload["checks"] if item["ok"]],
            "quant": choice.get("quant"),
            "context": choice.get("context"),
            "gguf": choice.get("gguf"),
            "fit": fit.get("status"),
        },
    )
    return status(**kwargs)
