#!/usr/bin/env python3
"""One-stop local setup for Windows and Linux.

``Setup.cmd`` and ``Setup.sh`` are thin shells over this file.  The file uses
the Python standard library for the setup itself, and the project's own
virtual environment for the application checks.  It never signs in, calls a
cloud API, or writes model files outside the folders the person chose.

The first run checks the machine, asks for four big folders, shows the model
table, then fixes only the missing requirements.  A missing item gets two
choices: run one exact command after confirmation, or show one verified vendor
link.  A check that still fails stops the sequence with its reason.  A later
run with every check green shows the re-do/start/quit menu.

This module is deliberately usable before the web app's packages are installed.
Only ``--check`` reads; every install or directory change is confirmed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

import setup_shared as shared

APP_DIR = Path(__file__).resolve().parent
PROJECT = APP_DIR.parent
PATHS_FILE = PROJECT / "configs" / "paths.json"
REQUIREMENTS = APP_DIR / "requirements.txt"
STATE_FILE = APP_DIR / "data" / "site" / "setup.json"
README_LINE = (
    "Run `Setup.cmd` on Windows or `./Setup.sh` on Linux once; it checks the "
    "machine, chooses local folders, shows the model table, and starts the site."
)

DEFAULT_CONTEXT = shared.DEFAULT_CONTEXT
KV_MEASURED_MIB = shared.KV_MEASURED_MIB
KV_MEASURED_CONTEXT = shared.KV_MEASURED_CONTEXT
PLANNED_QUANTS = shared.PLANNED_QUANTS
QUANT_ORDER = shared.QUANT_ORDER
HUB_MODEL = shared.HUB_MODEL
HUB_MODEL_URL = "https://huggingface.co/MrBubbaJ/Bubba1.7b"
HUB_GGUF_NOTE = shared.HUB_GGUF_NOTE
MIN_FREE = shared.MIN_FREE
SITE_PORT = 8765


# --------------------------------------------------------------------- output
class SetupError(RuntimeError):
    """A setup step failed with a reason that belongs on the console."""


def human_bytes(value: int | None) -> str:
    if not value:
        return "unknown"
    number = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if number < 1000 or unit == "TB":
            return f"{number:.1f} {unit}"
        number /= 1000
    return f"{number:.1f} TB"


def human_mib(value: int) -> str:
    return f"{int(value):,} MiB"


def _quote(command: Iterable[str]) -> str:
    return " ".join(
        item if re.fullmatch(r"[A-Za-z0-9_./:=+-]+", item) else '"' + item.replace('"', '\\"') + '"'
        for item in command
    )


def _yes(answer: str, default: bool = False) -> bool:
    text = (answer or "").strip().lower()
    if not text:
        return default
    return text in {"y", "yes", "1"}


def _sha_free(path: Path) -> bool:
    return any(part.lower().startswith(".git") for part in path.parts)


# ------------------------------------------------------------------ machine IO
@dataclass
class Machine:
    """The small amount of machine state the setup needs, injectable for tests."""

    system: str = field(default_factory=lambda: platform.system())
    project: Path = PROJECT
    app: Path = APP_DIR
    python: Path = field(default_factory=lambda: Path(sys.executable))
    prefix: Path = field(default_factory=lambda: Path(sys.prefix))
    base_prefix: Path = field(default_factory=lambda: Path(sys.base_prefix))
    env: dict[str, str] = field(default_factory=lambda: dict(os.environ))
    simulated: bool = False
    sim_python_version: tuple[int, ...] | None = None
    sim_state: dict[str, bool] = field(default_factory=dict)

    @property
    def windows(self) -> bool:
        return self.system.lower().startswith("win")

    @property
    def linux(self) -> bool:
        return self.system.lower().startswith("linux")

    @property
    def venv(self) -> Path:
        return self.project / ".venv"

    @property
    def venv_python(self) -> Path:
        return self.venv / ("Scripts/python.exe" if self.windows else "bin/python")

    _web_cache: Path | None = None

    def web_python(self) -> Path:
        """The first local interpreter that can import the web app.

        The project .venv is the normal answer.  An existing checkout may use
        the trainer environment named in configs/paths.json; using it avoids a
        second multi-gigabyte install and matches start.ps1.
        """

        if self.simulated:
            return PurePosixPath("/usr/bin/python3.12")  # type: ignore[return-value]
        if self._web_cache is not None:
            return self._web_cache
        candidates: list[Path] = []
        for path in (self.venv_python, self.python):
            if path not in candidates:
                candidates.append(path)
        trainer = str(self.read_paths().get("trainer_python") or "").strip()
        if trainer:
            path = Path(trainer).expanduser()
            if path.is_file() and path not in candidates:
                candidates.append(path)
        for path in candidates:
            if not path.is_file():
                continue
            try:
                result = self.run([str(path), "-c", "import fastapi"], timeout=15)
            except SetupError:
                continue
            if result.returncode == 0:
                self._web_cache = path
                return path
        # Do not cache a fallback: the first pass may run before the .venv is
        # created, and a later pass must see the new interpreter.
        return self.venv_python if self.venv_python.is_file() else self.python

    @property
    def site_python(self) -> Path:
        return self.web_python()

    @property
    def paths_file(self) -> Path:
        return self.project / "configs" / "paths.json"

    def run(
        self,
        command: list[str],
        *,
        timeout: int = 30,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if self.simulated:
            raise SetupError("simulation does not run machine commands")
        try:
            return subprocess.run(
                command,
                cwd=str(cwd or self.project),
                env={**self.env, **(env or {})},
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SetupError(f"could not run {_quote(command)}: {exc}") from None

    def read_paths(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.paths_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def write_paths(self, payload: dict[str, Any]) -> None:
        self.paths_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.paths_file.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.paths_file)

    @property
    def marker_file(self) -> Path:
        return self.app / "data" / "site" / "setup.json"

    def marker(self) -> dict[str, Any]:
        try:
            payload = json.loads(self.marker_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def write_marker(self, payload: dict[str, Any]) -> None:
        self.marker_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.marker_file.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.marker_file)
        ready = self.venv / ".bubba-ready"
        ready.parent.mkdir(parents=True, exist_ok=True)
        ready.write_text("ready " + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n", encoding="utf-8")


# -------------------------------------------------------------------- paths
def _drive(path: Path) -> str | None:
    return path.drive.rstrip(":") if path.drive else None


def _other_windows_drives(project: Path) -> list[Path]:
    """Fixed drives other than C, project first, then A-Z."""
    found: list[Path] = []
    project_drive = _drive(project)
    if project_drive and project_drive.upper() != "C":
        found.append(Path(project_drive + ":\\"))
    for letter in "DEFGHIJKLMNOPQRSTUVWXYZ":
        candidate = Path(f"{letter}:\\")
        try:
            if candidate.is_dir() and candidate not in found:
                found.append(candidate)
        except OSError:
            continue
    return found


def default_folders(machine: Machine) -> dict[str, str]:
    """Safe defaults.  On Windows no default starts on C:."""
    if machine.windows:
        roots = _other_windows_drives(machine.project)
        if roots:
            root = roots[0] / "BubbaAI"
            return {
                "model": str(root / "models"),
                "datasets": str(root / "datasets"),
                "snapshots": str(root / "snapshots"),
                "gguf": str(root / "gguf"),
            }
        # There is no non-C drive to guess.  Empty values force an explicit
        # answer; a C: default would violate the owner's rule.
        return {"model": "", "datasets": "", "snapshots": "", "gguf": ""}
    home = Path.home()
    return {
        "model": str(home / "BubbaAI" / "models"),
        "datasets": str(home / "BubbaAI" / "datasets"),
        "snapshots": str(home / "BubbaAI" / "snapshots"),
        "gguf": str(home / "BubbaAI" / "gguf"),
    }


def _existing_defaults(machine: Machine, existing: dict[str, Any]) -> dict[str, str]:
    roots = existing.get("model_roots") or []
    model = str(roots[0]) if isinstance(roots, list) and roots else ""
    return {
        "model": model,
        "datasets": str(existing.get("datasets_root") or ""),
        "snapshots": str(existing.get("snapshots_root") or ""),
        "gguf": str(existing.get("gguf_root") or ""),
    }


def _clean_path(raw: str, project: Path) -> Path:
    path = Path(raw.strip()).expanduser()
    if not path.is_absolute():
        path = project / path
    return path


def _folder_problem(path: Path, machine: Machine, *, explicit: bool = False) -> str | None:
    if not str(path):
        return "The folder is empty."
    if path.exists() and not path.is_dir():
        return f"{path} is a file, not a folder."
    if path.anchor and path == Path(path.anchor):
        return f"{path} is a drive root. Choose a folder below it."
    if machine.windows and _drive(path) and _drive(path).upper() == "C" and not explicit:
        # An explicit answer may use C:, but a blank answer must never take it.
        return f"{path} is on C:. On Windows the default must not be on C:."
    return None


def ask_folders(
    machine: Machine,
    *,
    input_fn: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
) -> dict[str, Path]:
    """Ask for the four folders and save only after one confirmation."""

    existing = machine.read_paths()
    defaults = _existing_defaults(machine, existing)
    safe = default_folders(machine)
    for key, value in safe.items():
        if not defaults.get(key):
            defaults[key] = value
    labels = {
        "model": "Models (new model folders and exports)",
        "datasets": "Datasets (downloaded data)",
        "snapshots": "Snapshots (weights kept before a run)",
        "gguf": "GGUF files (the serving files)",
    }
    output("\nWhere should the big files live?")
    output("These folders are the only places setup writes model data.")
    chosen: dict[str, str] = {}
    for key in ("model", "datasets", "snapshots", "gguf"):
        default = defaults.get(key) or ""
        default_text = default or "no default: type a folder on a drive other than C:"
        while True:
            answer = input_fn(f"{labels[key]} [{default_text}]: ").strip()
            raw = answer or default
            if not raw:
                output("A folder is required. Type a path, for example E:\\BubbaAI\\datasets.")
                continue
            path = _clean_path(raw, machine.project)
            problem = _folder_problem(path, machine, explicit=bool(answer))
            if problem:
                output(problem)
                continue
            chosen[key] = str(path)
            break
    output("\nFolders:")
    for key in ("model", "datasets", "snapshots", "gguf"):
        output(f"  {key:9} {chosen[key]}")
    if not _yes(input_fn("Use these folders? [Y/n]: "), default=True):
        output("No folders were changed. Run Setup again when you are ready.")
        raise SetupError("folder choice was not confirmed")
    for key, raw in chosen.items():
        path = Path(raw)
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SetupError(f"could not make the {key} folder {path}: {exc}") from None
    payload = dict(existing)
    payload["model_roots"] = [chosen["model"]]
    payload["datasets_root"] = chosen["datasets"]
    payload["snapshots_root"] = chosen["snapshots"]
    payload["gguf_root"] = chosen["gguf"]
    payload.setdefault("token_cache_root", str(Path(chosen["datasets"]) / ".tokenized"))
    payload.setdefault("backup_root", str(Path(chosen["model"]).parent / "backups"))
    payload.setdefault("base_model", existing.get("base_model") or "")
    payload.setdefault("model_source", existing.get("model_source") or HUB_MODEL)
    machine.write_paths(payload)
    output("Folders saved in configs/paths.json. Existing models and stores were not changed.")
    return {key: Path(raw) for key, raw in chosen.items()}


# ------------------------------------------------------------------ model rows
def _quant_label(path: Path) -> str:
    return shared.quant_label(path)


def _local_ggufs(machine: Machine, paths: dict[str, Any]) -> list[Path]:
    return shared.local_ggufs(machine.project, paths)


def _hub_payload(repo: str, timeout: int = 15) -> dict[str, Any]:
    try:
        return shared.hub_payload(repo, timeout)
    except RuntimeError as exc:
        raise SetupError(str(exc)) from None


def _hub_size(payload: dict[str, Any]) -> tuple[int | None, bool, bool]:
    return shared.hub_size(payload)


def _card_memory(machine: Machine) -> dict[str, Any]:
    """The card rule: the same CUDA torch probe the page uses."""

    if machine.simulated:
        if machine.sim_state.get("card", True):
            return {"ok": True, "name": "Simulated NVIDIA RTX 3060", "free_mib": 8192}
        return {"ok": False, "detail": "Simulated: no NVIDIA driver is installed."}
    payload = _run_probe(machine)
    if payload.get("ok") and payload.get("cuda"):
        return {
            "ok": True,
            "name": payload.get("name") or "NVIDIA card",
            "free_mib": int(payload.get("free_mib") or 0),
        }
    return {
        "ok": False,
        "detail": str(payload.get("detail") or "PyTorch with CUDA did not report a card."),
    }


def _kv_mib(context: int = DEFAULT_CONTEXT) -> int:
    return int(round(KV_MEASURED_MIB * context / KV_MEASURED_CONTEXT))


def model_rows(
    machine: Machine,
    paths: dict[str, Any] | None = None,
    *,
    hub_fetch: Callable[[str], dict[str, Any]] = _hub_payload,
    card: dict[str, Any] | None = None,
    context: int | None = None,
) -> list[dict[str, Any]]:
    """One line per local quant and the public full model.

    File sizes are measured from the file.  The Hub full model is measured from
    the Hub's own file table.  The memory number is an estimate: file plus the
    measured KV anchor scaled to the default context.  The card column uses the
    card's free memory at this moment.
    """

    paths = paths if paths is not None else machine.read_paths()
    card = card if card is not None else _card_memory(machine)
    free_mib = int(card.get("free_mib") or 0) if card.get("ok") else 0
    hub_size = None
    hub_ok = False
    hub_gguf = False
    hub_gguf_rows: list[dict[str, Any]] = []
    hub_error = ""
    try:
        payload = hub_fetch(HUB_MODEL)
        hub_size, hub_ok, hub_gguf = _hub_size(payload)
        hub_gguf_rows = shared.hub_ggufs(payload)
    except SetupError as exc:
        hub_error = str(exc)
    table_context = int(context or shared.setup_choice(machine.project)[1])
    return shared.model_rows(
        machine.project,
        paths,
        context=table_context,
        card_free_mib=free_mib,
        hub_size=hub_size,
        hub_ok=hub_ok,
        hub_gguf=hub_gguf,
        hub_gguf_rows=hub_gguf_rows,
        hub_error=hub_error,
        include_hub=True,
    )


def print_model_table(rows: list[dict[str, Any]], card: dict[str, Any] | None = None, *, context: int = DEFAULT_CONTEXT) -> None:
    card = card or {}
    name = card.get("name") or "the card"
    free = f", {human_mib(card['free_mib'])} free" if card.get("ok") else ""
    print(f"\nModel table at {context:,} tokens, card: {name}{free}")
    print("  NAME / KIND                      SIZE (source)       MEMORY NEED (estimate)  CARD")
    for row in rows:
        size = human_bytes(row.get("size")) if row.get("size") is not None else "unknown"
        need = human_bytes(row.get("need")) if row.get("need") is not None else "-"
        print(
            f"  {row['name'][:30]:30} {row['kind'][:18]:18} {size:10} "
            f"{need:15} {row['fit']:12}"
        )
        print(f"    size: {row['size_source']}; memory: {row['memory_source']}")
        if row.get("detail"):
            print(f"    {row['detail']}")
    print("  Measured = read from the file or Hub now. Estimate = file plus the measured KV cost.")
    print("  A row marked 'not built' or 'not uploaded' is not offered as a runnable file.")


# -------------------------------------------------------------------- checks
@dataclass
class Check:
    key: str
    label: str
    ok: bool
    detail: str
    action: str = ""
    size: str = ""
    why: str = ""
    install: list[str] | None = None
    link: str | None = None
    admin: bool = False
    reboot: bool = False
    blocked: bool = False
    env: dict[str, str] | None = None


def _run_probe(machine: Machine) -> dict[str, Any]:
    if machine.simulated:
        if machine.sim_state.get("torch", False):
            return {
                "ok": True, "cuda": True, "torch": "2.15.0+cu132", "cuda_version": "13.2",
                "name": "Simulated NVIDIA RTX 3060", "total_mib": 12288, "free_mib": 8192,
            }
        return {"ok": False, "cuda": False, "detail": "Simulated: the Linux CUDA packages are not installed."}
    code = (
        "import json, sys\n"
        "try:\n"
        " import torch\n"
        " print(json.dumps({'ok': True, 'cuda': bool(torch.cuda.is_available()), "
        "'torch': torch.__version__, 'cuda_version': torch.version.cuda, "
        "'name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "
        "'total_mib': int(torch.cuda.get_device_properties(0).total_memory / 1048576) if torch.cuda.is_available() else 0, "
        "'free_mib': int(torch.cuda.mem_get_info(0)[0] / 1048576) if torch.cuda.is_available() else 0}))\n"
        "except Exception as exc:\n"
        " print(json.dumps({'ok': False, 'detail': f'{type(exc).__name__}: {exc}'}))\n"
    )
    try:
        result = machine.run([str(machine.web_python()), "-c", code], timeout=30)
    except SetupError as exc:
        return {"ok": False, "detail": str(exc), "cuda": False}
    lines = [line for line in (result.stdout or "").splitlines() if line.strip()]
    try:
        payload = json.loads(lines[-1]) if lines else {}
    except ValueError:
        payload = {}
    if not isinstance(payload, dict) or not payload.get("ok"):
        return {
            "ok": False,
            "cuda": False,
            "detail": str(payload.get("detail") or (result.stderr or result.stdout or "torch did not answer").strip()[-300:]),
        }
    return payload


def _port_free(port: int) -> tuple[bool, str]:
    # A site this project already started is not a collision. It is the state a
    # later setup run should offer to start or leave alone.
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as response:
            if int(response.status) == 200:
                return True, f"port {port} is already serving this site."
    except (OSError, ValueError, urllib.error.URLError):
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    except OSError as exc:
        return False, f"port {port} is in use: {exc}"
    return True, f"port {port} is free."


def checks(
    machine: Machine,
    paths: dict[str, Any],
    *,
    port: int = SITE_PORT,
    hub_fetch: Callable[[str], dict[str, Any]] = _hub_payload,
    port_probe: Callable[[int], tuple[bool, str]] = _port_free,
) -> list[Check]:
    version = machine.sim_python_version or sys.version_info[:3]
    py_ok = tuple(version) >= (3, 12)
    checks_out: list[Check] = []
    system_ok = machine.windows or machine.linux
    checks_out.append(
        Check(
            "os", "Windows or Linux", system_ok, f"Detected {machine.system}.",
            "Use Windows 10/11 or a current Linux distribution.", size="none",
            why="The one-stop installer has a Windows and a Linux path.",
        )
    )
    checks_out.append(
        Check(
            "python", "Python 3.12+", py_ok,
            f"Python {'.'.join(str(x) for x in version)} is running the setup check{(' (simulated)' if machine.simulated else '')}.",
            "Install Python 3.12 or newer, then run Setup again.",
            size="about 30 MB (estimate)",
            why="The site and the trainer need Python 3.12 or newer.",
            install=(
                ["winget", "install", "-e", "--id", "Python.Python.3.12"]
                if machine.windows
                else ["sudo", "apt-get", "install", "-y", "python3.12", "python3.12-venv"]
            ),
            link=(
                "https://www.python.org/downloads/windows/" if machine.windows
                else "https://www.python.org/downloads/source/"
            ),
            admin=not machine.windows,
        )
    )
    web_python = machine.web_python()
    venv_ok = bool(machine.sim_state.get("venv", False)) if machine.simulated else (
        machine.venv_python.is_file() or (web_python.is_file() and web_python != machine.python)
    )
    in_venv = machine.prefix.resolve() != machine.base_prefix.resolve()
    if machine.simulated:
        venv_detail = f"Simulated Linux environment {machine.venv}. No command was run."
    elif venv_ok:
        venv_detail = f"The local environment is {web_python.parent.parent}; it will be used for packages."
    else:
        venv_detail = "The project virtual environment is not there yet."
    checks_out.append(
        Check(
            "venv", "Local Python environment", venv_ok,
            venv_detail,
            f"Run {machine.venv_python}.",
            size="about 15 MB (estimate)",
            why="The web app and the trainer install into a local .venv, not into the system Python.",
            install=[str(machine.python), "-m", "venv", str(machine.venv)],
            link="https://docs.python.org/3/library/venv.html",
        )
    )
    packages_ok = False
    packages_detail = "The local environment is not there yet."
    if machine.simulated:
        packages_ok = bool(machine.sim_state.get("packages", False))
        packages_detail = (
            "Simulated: fastapi, uvicorn, psutil, httpx and huggingface_hub import."
            if packages_ok else "Simulated: the Linux web packages are missing."
        )
    elif web_python.is_file():
        result = machine.run(
            [str(web_python), "-c", "import fastapi, uvicorn, psutil, httpx, huggingface_hub"],
            timeout=30,
        )
        packages_ok = result.returncode == 0
        if packages_ok:
            packages_detail = "fastapi, uvicorn, psutil, httpx and huggingface_hub import."
        else:
            output = (result.stderr or result.stdout).strip().splitlines()
            packages_detail = "The web packages do not import: " + (
                next((line for line in reversed(output) if "Error" in line or "Module" in line), output[-1] if output else "no output")
            )
    checks_out.append(
        Check(
            "packages", "Web packages", packages_ok, packages_detail,
            "Install the web packages in the local environment.",
            size="about 4.5 GB with PyTorch (estimate)",
            why="The local site needs FastAPI, Uvicorn, psutil and the Hub client.",
            install=[
                str(machine.venv_python if machine.venv_python.is_file() else web_python), "-m", "pip", "install",
                "-r", str(machine.app / "requirements.txt"),
                "--extra-index-url", "https://download.pytorch.org/whl/cu132",
            ],
            link="https://pypi.org/project/fastapi/",
        )
    )
    torch = _run_probe(machine) if packages_ok else {"ok": False, "cuda": False, "detail": "Web packages are missing."}
    cuda_ok = bool(torch.get("ok") and torch.get("cuda"))
    torch_detail = str(torch.get("detail") or "")
    if cuda_ok:
        torch_detail = f"{torch.get('name')}; torch {torch.get('torch')}, CUDA {torch.get('cuda_version') or 'not reported'}; {human_mib(torch.get('free_mib') or 0)} free."
    checks_out.append(
        Check(
            "torch", "PyTorch with CUDA", cuda_ok, torch_detail or "PyTorch with CUDA is ready.",
            "Install the CUDA build of PyTorch, or fix the NVIDIA driver.",
            size="about 2.5 GB (estimate)",
            why="Training and the local card fit check need a CUDA build of PyTorch.",
            install=[
                str(machine.venv_python if machine.venv_python.is_file() else web_python), "-m", "pip", "install", "--force-reinstall",
                "torch==2.15.0", "--index-url", "https://download.pytorch.org/whl/cu132",
            ],
            link=(
                "https://pytorch.org/get-started/locally/#windows" if machine.windows
                else "https://pytorch.org/get-started/locally/#linux"
            ),
        )
    )
    card = (
        {"ok": True, "name": torch.get("name") or "NVIDIA card", "free_mib": int(torch.get("free_mib") or 0)}
        if cuda_ok else {"ok": False, "detail": torch_detail or "PyTorch with CUDA is not available, so the card was not read."}
    )
    card_ok = bool(card.get("ok"))
    card_name = str(card.get("name") or "")
    driver_link = (
        "https://www.nvidia.com/en-us/drivers/details/282412/"
        if machine.windows and "3060" in card_name
        else "https://www.nvidia.com/en-us/drivers/unix/" if machine.linux
        else "https://www.nvidia.com/en-us/drivers/"
    )
    checks_out.append(
        Check(
            "card", "NVIDIA card", card_ok,
            f"{card.get('name')}; {human_mib(card.get('free_mib') or 0)} free." if card_ok else str(card.get("detail")),
            "Install or update the NVIDIA driver, then run the check again.",
            size="about 600 MB (estimate; driver package varies)",
            why="The chosen GGUF runs on the local NVIDIA card; no cloud GPU is used.",
            install=(
                ["winget", "install", "-e", "--id", "Nvidia.GeForceExperience",
                 "--accept-package-agreements", "--accept-source-agreements"]
                if machine.windows
                else ["sudo", "ubuntu-drivers", "autoinstall"]
            ),
            link=driver_link,
            admin=True,
            reboot=True,
        )
    )
    base = _clean_path(str(paths.get("base_model") or ""), machine.project) if paths.get("base_model") else None
    missing_model = []
    if not base or not base.is_dir():
        missing_model.append("the base folder")
    else:
        if not (base / "config.json").is_file():
            missing_model.append("config.json")
        if not any((base / name).is_file() for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json", "spiece.model")):
            missing_model.append("a tokenizer file")
        if not any(base.glob("*.safetensors")) and not any(base.glob("*.bin")) and not any(base.glob("*.gguf")):
            missing_model.append("a weight file (.safetensors, .bin or .gguf)")
    model_ok, model_detail = shared.model_files(base)
    model_repo = str(paths.get("model_source") or HUB_MODEL)
    target = base or (Path((paths.get("model_roots") or [str(machine.project / "TrainWebsite" / "exports")])[0]) / model_repo.split("/")[-1])
    hf = web_python.parent / ("hf.exe" if machine.windows else "hf")
    checks_out.append(
        Check(
            "model", "Model files", model_ok, model_detail,
            "Download the public model or set base_model to an existing folder.",
            size="about 3.5 GB (measured Hub file table)",
            why="The base model is the weights every training run and serving start reads.",
            install=[str(hf), "download", model_repo, "--local-dir", str(target)],
            link="https://huggingface.co/" + urllib.parse.quote(model_repo, safe="/"),
            env={"HF_HOME": str(target / ".hf-cache")},
        )
    )
    store = _clean_path(str(paths.get("store") or ""), machine.project) if paths.get("store") else machine.project / "store" / "memory.sqlite3"
    store_ok = False
    store_detail = f"Memory store: {store}."
    if machine.simulated and machine.sim_state.get("store"):
        store_ok = True
        store_detail = f"Simulated: the memory store is {store} at schema 4."
    else:
        problem = shared.store_problem(store)
        if problem:
            store_detail = problem
        else:
            store_ok = True
            store_detail = f"The store is {store}."
    checks_out.append(
        Check(
            "store", "Memory store", store_ok, store_detail,
            "Create the empty local store, or repair it before the site starts.",
            size="0 MB (local file)",
            why="Chat keeps its memory in one local SQLite file. No memory leaves this PC.",
            install=[
                str(web_python), "-c",
                "from bubba.cognition.memory.db import connect; connection = connect(%r); connection.close()" % str(store),
            ],
            link=None,
        )
    )
    free = 0
    try:
        free = int(shutil.disk_usage(machine.project).free)
    except OSError:
        pass
    disk_ok = free >= MIN_FREE
    checks_out.append(
        Check(
            "disk", "Project drive space", disk_ok,
            f"{machine.project} has {human_bytes(free)} free; {human_bytes(MIN_FREE)} is needed.",
            f"Free space on {machine.project.drive or machine.project}, then run the check again.",
            size="none", why="The local site, logs and the first checkpoint need room on the project drive.",
        )
    )
    folder_specs = [
        ("models", (paths.get("model_roots") or [""])[0] if isinstance(paths.get("model_roots"), list) else paths.get("model_roots")),
        ("datasets", paths.get("datasets_root")),
        ("snapshots", paths.get("snapshots_root")),
        ("GGUFs", paths.get("gguf_root")),
    ]
    folder_parts: list[str] = []
    folder_ok = True
    for label, value in folder_specs:
        if not value:
            continue
        folder = _clean_path(str(value), machine.project)
        probe = folder
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            available = shutil.disk_usage(probe).free
        except OSError:
            available = 0
        folder_parts.append(f"{label} {folder} has {human_bytes(available)} free")
        folder_ok = folder_ok and available >= MIN_FREE
    checks_out.append(
        Check(
            "folder_space", "Chosen folder space", folder_ok,
            "; ".join(folder_parts) + "." if folder_parts else "No big folders are configured yet.",
            "Free space on the chosen folder drives, then run the check again.",
            size="none", why="Downloads, snapshots and GGUFs write only into the folders chosen above; each drive needs 20 GB free.",
        )
    )
    port_ok, port_detail = (True, f"port {port} is free (simulated).") if machine.simulated else port_probe(port)
    checks_out.append(
        Check(
            "port", f"Local port {port}", port_ok, port_detail,
            f"Stop the program on port {port}, or choose another port in Settings.",
            size="none", why="The site binds one loopback port. Another program on it would collide.",
        )
    )

    # The ordered list, labels and words are in setup_shared.  This method only
    # adds the installer's install and link metadata to those rows.
    rows = shared.model_rows(machine.project, paths, include_hub=False)
    wanted_quant, wanted_context = shared.setup_choice(machine.project)
    chosen = next((row for row in rows if row.get("label") == wanted_quant and row.get("built")), None)
    chosen = chosen or next((row for row in rows if row.get("built")), None)
    fit_state = shared.fit_status(
        rows,
        str(chosen.get("label") if chosen else ""),
        wanted_context,
        int(card.get("free_mib") or 0) if card.get("ok") else 0,
        str(card.get("name") or "The card"),
    )
    folder_ok, folder_detail = shared.folder_space(machine.project, paths)
    model_path = base or machine.project
    model_free = shared.free_bytes(model_path)
    model_label = (
        f"{model_path.drive or model_path} has {shared.human_bytes(model_free)} free; {shared.human_bytes(MIN_FREE)} is needed."
        if base is not None else "The model drive is unknown until the base folder is set."
    )
    base_action = (
        f"Put the base model folder at {base or 'a local folder'} and set base_model in configs/paths.json. "
        f"The public source is https://huggingface.co/{model_repo} and needs no account or token."
    )
    metadata: dict[str, dict[str, Any]] = {
        "os": {"size": "none", "why": "The one-stop installer has a Windows and a Linux path."},
        "python": {
            "size": "about 30 MB (estimate)",
            "why": "The site and the trainer need Python 3.12 or newer.",
            "install": ["winget", "install", "-e", "--id", "Python.Python.3.12"] if machine.windows else ["sudo", "apt-get", "install", "-y", "python3.12", "python3.12-venv"],
            "link": "https://www.python.org/downloads/windows/" if machine.windows else "https://www.python.org/downloads/source/",
            "admin": not machine.windows,
        },
        "venv": {
            "size": "about 15 MB (estimate)",
            "why": "The web app and the trainer install into a local .venv, not into the system Python.",
            "install": [str(machine.python), "-m", "venv", str(machine.venv)],
            "link": "https://docs.python.org/3/library/venv.html",
        },
        "packages": {
            "size": "about 4.5 GB with PyTorch (estimate)",
            "why": "The local site needs FastAPI, Uvicorn, psutil and the Hub client.",
            "install": [str(machine.venv_python if machine.venv_python.is_file() else web_python), "-m", "pip", "install", "-r", str(machine.app / "requirements.txt"), "--extra-index-url", "https://download.pytorch.org/whl/cu132"],
            "link": "https://pypi.org/project/fastapi/",
        },
        "torch": {
            "size": "about 2.5 GB (estimate)",
            "why": "Training and the local card fit check need a CUDA build of PyTorch.",
            "install": [str(machine.venv_python if machine.venv_python.is_file() else web_python), "-m", "pip", "install", "--force-reinstall", "torch==2.15.0", "--index-url", "https://download.pytorch.org/whl/cu132"],
            "link": "https://pytorch.org/get-started/locally/#windows" if machine.windows else "https://pytorch.org/get-started/locally/#linux",
        },
        "card": {
            "size": "about 600 MB (estimate; driver package varies)",
            "why": "The chosen GGUF runs on the local NVIDIA card; no cloud GPU is used.",
            "install": ["winget", "install", "-e", "--id", "Nvidia.GeForceExperience", "--accept-package-agreements", "--accept-source-agreements"] if machine.windows else ["sudo", "ubuntu-drivers", "autoinstall"],
            "link": driver_link,
            "admin": True,
            "reboot": True,
        },
        "base": {
            "size": "about 3.5 GB (measured Hub file table)",
            "why": "The base model folder is where the trainer and server read the weights.",
            "install": [str(hf), "download", model_repo, "--local-dir", str(target)],
            "link": "https://huggingface.co/" + urllib.parse.quote(model_repo, safe="/"),
            "env": {"HF_HOME": str(target / ".hf-cache")},
        },
        "model": {
            "size": "about 3.5 GB (measured Hub file table)",
            "why": "The base model is the weights every training run and serving start reads.",
            "install": [str(hf), "download", model_repo, "--local-dir", str(target)],
            "link": "https://huggingface.co/" + urllib.parse.quote(model_repo, safe="/"),
            "env": {"HF_HOME": str(target / ".hf-cache")},
        },
        "fit": {"size": "none", "why": "The chosen quant and context must fit in the card before the first run."},
        "disk_project": {"size": "none", "why": "The local site, logs and first checkpoint need room on the project drive."},
        "disk_model": {"size": "none", "why": "The model folder and its first export need room."},
        "folder_space": {"size": "none", "why": "Downloads, snapshots and GGUFs write only into the chosen folders; each drive needs 20 GB free."},
        "store": {
            "size": "0 MB (local file)",
            "why": "Chat keeps its memory in one local SQLite file. No memory leaves this PC.",
            "install": [str(web_python), "-c", "from bubba.cognition.memory.db import connect; connection = connect(%r); connection.close()" % str(store)],
        },
        "port": {"size": "none", "why": "The site binds one loopback port. Another program on it would collide."},
    }
    project_free = int(shutil.disk_usage(machine.project).free) if machine.project.exists() else 0
    ordered = shared.check_rows(
        system=machine.system,
        system_ok=system_ok,
        system_detail=f"Detected {machine.system}.",
        python_ok=py_ok,
        python_detail=f"Python {'.'.join(str(x) for x in version)} is running the setup check{(' (simulated)' if machine.simulated else '')}.",
        venv_ok=venv_ok,
        venv_detail=venv_detail,
        packages_ok=packages_ok,
        packages_detail=packages_detail,
        torch_ok=cuda_ok,
        torch_detail=torch_detail or "PyTorch with CUDA is ready.",
        torch_action="Install the CUDA build of PyTorch, or fix the NVIDIA driver.",
        card_ok=card_ok,
        card_detail=f"{card.get('name')}; {human_mib(card.get('free_mib') or 0)} free." if card_ok else str(card.get("detail") or "No NVIDIA card is visible."),
        card_action="Install or update the NVIDIA driver, then run the check again.",
        base_ok=bool(base is not None and base.is_dir()),
        base_detail=(
            f"The base folder is {base}." if base and base.is_dir()
            else f"The base folder is missing: {base}." if base
            else "configs/paths.json does not name a base_model folder."
        ),
        base_action=base_action,
        model_ok=model_ok,
        model_detail=model_detail,
        model_action="Download the public model or set base_model to an existing folder.",
        fit_ok=bool(fit_state.get("ok")),
        fit_detail=str(fit_state.get("detail")),
        fit_action=str(fit_state.get("action") or "Fix the first missing item, then run the check again."),
        project_free=project_free,
        project_label=f"{machine.project.drive or machine.project} has {shared.human_bytes(project_free)} free; {shared.human_bytes(MIN_FREE)} is needed.",
        model_free=model_free,
        model_label=model_label,
        folder_ok=folder_ok,
        folder_detail=folder_detail,
        store_ok=store_ok,
        store_detail=store_detail,
        store_action="Create the empty local store, or repair it before the site starts.",
        port=port,
        port_ok=port_ok,
        port_detail=port_detail,
    )
    return [Check(key=row["key"], label=row["label"], ok=row["ok"], detail=row["detail"], action=row["action"], **metadata.get(row["key"], {})) for row in ordered]


def print_checks(checks_list: list[Check]) -> None:
    print("\nMachine check:")
    for check in checks_list:
        mark = "OK" if check.ok else "MISSING"
        print(f"  [{mark:7}] {check.label}: {check.detail}")
        if not check.ok and check.action:
            print(f"            Next: {check.action}")


# ---------------------------------------------------------------- link/install
def verified_url(url: str, *, timeout: int = 10) -> tuple[bool, str]:
    """Check a vendor URL before it is printed.  HEAD first, GET fallback."""

    request = urllib.request.Request(url, headers={"User-Agent": "BubbaAI-setup/1.0"})
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "BubbaAI-setup/1.0"}, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return True, f"HTTP {response.status}"
        except urllib.error.HTTPError as exc:
            if method == "HEAD" and exc.code in {403, 405}:
                continue
            return False, f"HTTP {exc.code}"
        except (OSError, urllib.error.URLError) as exc:
            if method == "GET":
                return False, str(exc)
    return False, "no answer"


def _install_command(check: Check) -> list[str]:
    if not check.install:
        raise SetupError(f"{check.label} has no install command.")
    return check.install


def _run_install(
    machine: Machine,
    check: Check,
    *,
    input_fn: Callable[[str], str] = input,
) -> None:
    command = _install_command(check)
    print("\nExact command:")
    print("  " + _quote(command))
    print(f"Administrator rights: {'yes' if check.admin else 'no'}.")
    print("This command is not run silently. Read it before you answer.")
    answer = input_fn("Run this command now? [y/N]: ")
    if not _yes(answer):
        raise SetupError("install was not confirmed; nothing was run")
    if machine.simulated:
        print("SIMULATION: this command was not run. It is shown to test the Linux path.", flush=True)
        if check.key == "python":
            machine.sim_python_version = (3, 12, 0)
        machine.sim_state[check.key] = True
        if check.reboot:
            print("SIMULATION: this install would need a restart before the driver is usable.")
            raise SetupError("a restart is required; the simulation stopped and did not claim success")
        return
    print("Running... (output follows)", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        completed = subprocess.run(
            command,
            cwd=str(machine.project),
            env={**machine.env, **(check.env or {})},
            check=False,
        )
    except OSError as exc:
        raise SetupError(f"the install command could not start: {exc}") from None
    if completed.returncode != 0:
        raise SetupError(
            f"the install command exited with code {completed.returncode}. It did not succeed."
        )
    if check.reboot:
        print("The install finished, but Windows or Linux must restart before the driver is usable.")
        raise SetupError("a restart is required; setup stopped and did not claim success")


def _link_flow(check: Check, input_fn: Callable[[str], str], output: Callable[[str], None]) -> None:
    if not check.link:
        output("This requirement has no external vendor link. Use the check-again option after you fix it.")
        return
    ok, status = verified_url(check.link)
    if not ok:
        output(f"I could not verify the vendor link just now ({status}). No link was printed.")
        output("No install was run. Check your network and choose the link again.")
        return
    output(f"Vendor link checked: {status}")
    output(check.link)
    if _yes(input_fn("Open it in your browser? [Y/n]: "), default=True):
        try:
            webbrowser.open(check.link)
        except OSError:
            output("The browser did not open. Use the URL above.")
    input_fn("Press Enter when you are ready to check this one requirement again: ")


# ------------------------------------------------------------------ first run
def _marker_is_ready(machine: Machine) -> bool:
    marker = machine.marker()
    return bool(marker.get("completed_at"))


def _write_marker(machine: Machine, paths: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    quant, context = shared.setup_choice(machine.project)
    machine.write_marker(
        {
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "platform": machine.system,
            "project": str(machine.project),
            "folders": {key: paths.get(key) for key in ("datasets_root", "snapshots_root", "gguf_root")},
            "quant": quant,
            "context": context,
            "model_rows": [
                {"name": row["name"], "size": row.get("size"), "size_source": row.get("size_source")}
                for row in rows
            ],
        }
    )


def _fix_missing(
    machine: Machine,
    paths: dict[str, Any],
    *,
    port: int,
    input_fn: Callable[[str], str],
    output: Callable[[str], None],
) -> list[Check]:
    """Walk the missing checks in order.  Never starts over after a pass."""

    while True:
        current = checks(machine, paths, port=port)
        missing = [item for item in current if not item.ok]
        if not missing:
            return current
        check = missing[0]
        what = {
            "python": "The Python 3.12+ interpreter that runs the local site.",
            "venv": "A private Python environment inside this checkout.",
            "packages": "The web and trainer packages the site imports.",
            "torch": "The CUDA build of PyTorch that uses the NVIDIA card.",
            "card": "The NVIDIA driver and card that run the local model.",
            "model": "The full base model weights the trainer and server read.",
            "store": "The local SQLite file that holds Chat's memory.",
            "disk": "Free space for the site and its first checkpoint.",
            "folder_space": "Free space on the drives that hold the chosen big folders.",
            "port": "The one loopback port the local site binds.",
            "os": "A supported operating system for this installer.",
        }.get(check.key, check.label + ".")
        output(f"\nMissing: {check.label}")
        output(f"What it is: {what}")
        output(f"Why it is needed: {check.why}")
        output(f"Download: {check.size}")
        output(f"Current state: {check.detail}")
        if check.blocked or check.install is None:
            output("This one cannot be installed by setup. Fix it, then choose check again.")
            choice = input_fn("Choose: [c]heck again, [q]uit: ").strip().lower()
            if choice in {"q", "quit", "", "n"}:
                raise SetupError(f"stopped at {check.label}: {check.detail}")
            continue
        answer = input_fn("Choose: [1] install it for me, [2] give me the link, [q]uit: ").strip().lower()
        if answer in {"q", "quit", "3"}:
            raise SetupError(f"stopped at {check.label}: {check.detail}")
        if answer in {"2", "link", "l"}:
            _link_flow(check, input_fn, output)
        elif answer in {"1", "install", "i"}:
            _run_install(machine, check, input_fn=input_fn)
        else:
            output("Type 1 for install, 2 for the link, or q to quit.")
            continue
        output("Checking this requirement again...")
        after = next((item for item in checks(machine, paths, port=port) if item.key == check.key), None)
        if after is None or not after.ok:
            output(f"Still missing: {after.detail if after else check.detail}")
            output("The sequence did not continue and no success was claimed.")
            retry = input_fn("Try this requirement again? [y/N]: ")
            if not _yes(retry):
                raise SetupError(f"stopped at {check.label}: the check still fails")
            continue
        output(f"Now OK: {after.label}. Continuing from the next requirement.")


def first_run(
    machine: Machine,
    *,
    input_fn: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
    port: int = SITE_PORT,
    no_start: bool = False,
    hub_fetch: Callable[[str], dict[str, Any]] = _hub_payload,
) -> int:
    output("\nBubbaAI one-stop setup")
    if machine.simulated:
        output("LINUX SIMULATION ONLY - no Linux command was run and this is not a Linux run.")
    output("No login, no account, no cloud. Everything stays on this PC.")
    paths = machine.read_paths()
    initial = checks(machine, paths, port=port, hub_fetch=hub_fetch)
    print_checks(initial)
    folders = ask_folders(machine, input_fn=input_fn, output=output)
    paths = machine.read_paths()
    card = _card_memory(machine)
    rows = model_rows(machine, paths, hub_fetch=hub_fetch, card=card)
    print_model_table(rows, card, context=shared.setup_choice(machine.project)[1])
    final = _fix_missing(machine, paths, port=port, input_fn=input_fn, output=output)
    print_checks(final)
    _write_marker(machine, paths, rows)
    output("\nSetup is complete. The choice is saved for the next run.")
    if no_start:
        output("The website was not started because --no-start was given.")
        return 0
    return start_site(machine, paths, port=port, output=output)


def start_site(
    machine: Machine,
    paths: dict[str, Any],
    *,
    port: int = SITE_PORT,
    output: Callable[[str], None] = print,
) -> int:
    if machine.simulated:
        output(f"SIMULATION: would start on Linux with {machine.web_python()} -m uvicorn app.main:app --host 127.0.0.1 --port {port}")
        output("SIMULATION: no server was started.")
        return 0
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2):
            output(f"The site is already running at http://127.0.0.1:{port}.")
            return 0
    except (OSError, ValueError, urllib.error.URLError):
        pass
    python = machine.web_python()
    if not python.is_file():
        output(f"I cannot start the site: {python} is missing.")
        return 1
    log = machine.project / "logs" / "setup-site.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as handle:
        process = subprocess.Popen(
            [str(python), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(machine.app.parent),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env={**machine.env, "PYTHONUNBUFFERED": "1"},
        )
    output(f"Started the site with pid {process.pid}; log: {log}")
    output(f"Open http://127.0.0.1:{port}")
    for _ in range(20):
        if process.poll() is not None:
            output(f"The site exited with code {process.returncode}. Read {log}.")
            return 1
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2) as response:
                if int(response.status) == 200:
                    output("The site answered its health check.")
                    return 0
        except (OSError, ValueError, urllib.error.URLError):
            time.sleep(1)
    output(f"The site process is running (pid {process.pid}), but health did not answer in 20 seconds. Read {log}.")
    return 1


# --------------------------------------------------------------- linux simulation
def simulate_linux(*, output: Callable[[str], None] = print) -> int:
    """Exercise the Linux branches without a Linux machine or a real command.

    This is a simulation, not a Linux run.  It builds a temporary project and
    uses the same functions as the real setup.  OS, package manager and device
    results are simulated; no subprocess is started.
    """

    root = Path(tempfile.mkdtemp(prefix="bubba-linux-simulation-"))
    (root / "TrainWebsite" / "data" / "site").mkdir(parents=True, exist_ok=True)
    (root / "configs").mkdir(parents=True, exist_ok=True)
    base = root / "models" / "Bubba1.7b"
    base.mkdir(parents=True)
    (base / "config.json").write_text("{}", encoding="utf-8")
    (base / "tokenizer.json").write_text("{}", encoding="utf-8")
    (base / "model.safetensors").write_bytes(b"simulated weights")
    for key in ("datasets", "snapshots", "gguf"):
        (root / key).mkdir()
    (root / "gguf" / "LFM3-1.7B-Q4_K_M.gguf").write_bytes(b"simulated quant")
    # The store is deliberately absent so the missing-store branch runs.
    paths = {
        "model_roots": [str(root / "models")],
        "datasets_root": str(root / "datasets"),
        "snapshots_root": str(root / "snapshots"),
        "gguf_root": str(root / "gguf"),
        "base_model": str(base),
        "model_source": HUB_MODEL,
    }
    (root / "configs" / "paths.json").write_text(json.dumps(paths, indent=2), encoding="utf-8")
    machine = Machine(
        system="Linux",
        project=root,
        app=root / "TrainWebsite",
        simulated=True,
        sim_python_version=(3, 11, 0),
        sim_state={"venv": False, "packages": False, "torch": False, "card": True, "store": False},
    )
    output("\nLINUX SIMULATION ONLY - no Linux command was run. This is not a Linux run.")
    output("OS, package manager and device checks are simulated; every table row is a temporary test file.")
    output(f"SIMULATION: the temporary test files are on the host at {root}; they are not Linux paths.")

    def simulated_answer(prompt: str) -> str:
        text = prompt.lower()
        if "run this command now" in text:
            return "y"
        if "choose:" in text and ("install" in text or "[1]" in text):
            return "1"
        if "open it in your browser" in text:
            return "n"
        if "try this requirement again" in text:
            return "y"
        if "choose 1, 2 or 3" in text:
            return "3"
        return ""

    def fake_hub(_repo: str) -> dict[str, Any]:
        sizes = {
            "F16": 3_466_626_336,
            "Q8_0": 1_846_238_496,
            "Q6_K": 1_427_638_304,
            "Q5_K_M": 1_258_663_200,
            "Q4_K_M": 1_099_627_808,
        }
        return {
            "siblings": [{"rfilename": "model.safetensors", "size": 3_475_635_817}]
            + [{"rfilename": f"Bubba1.7b-{label}.gguf", "size": size} for label, size in sizes.items()]
        }

    try:
        code = first_run(
            machine,
            input_fn=simulated_answer,
            output=output,
            port=8971,
            hub_fetch=fake_hub,
        )
    except SetupError as exc:
        output(f"\nSimulation stopped: {exc}")
        output("No success was claimed; this was not a Linux run.")
        code = 1
    finally:
        shutil.rmtree(root, ignore_errors=True)
    output("LINUX SIMULATION ONLY - finished. No real install or server was used.\n")
    return code


# -------------------------------------------------------------------- menu
MENU = "Everything looks to be currently setup, Do you want to re-do the setup or start the website?"


def ready_menu(
    machine: Machine,
    paths: dict[str, Any],
    *,
    input_fn: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
    port: int = SITE_PORT,
    no_start: bool = False,
) -> int:
    output("\n" + MENU)
    output("[1] Re-do the setup")
    output("[2] Start the website")
    output("[3] Quit")
    answer = input_fn("Choose 1, 2 or 3: ").strip().lower()
    if answer in {"3", "q", "quit", "n", ""}:
        output("Nothing was changed.")
        return 0
    if answer in {"2", "start", "s"}:
        if no_start:
            output("The website was not started because --no-start was given.")
            return 0
        return start_site(machine, paths, port=port, output=output)
    if answer in {"1", "redo", "r"}:
        output("A re-do keeps your existing model and store.")
        output("No model or store file will be deleted by this setup.")
        return first_run(
            machine, input_fn=input_fn, output=output, port=port, no_start=no_start
        )
    output("Choose 1, 2 or 3.")
    return ready_menu(
        machine, paths, input_fn=input_fn, output=output, port=port, no_start=no_start
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One-stop local setup for Windows and Linux.")
    parser.add_argument("--port", type=int, default=SITE_PORT)
    parser.add_argument("--no-start", action="store_true", help="finish checks but do not start the site")
    parser.add_argument("--check", action="store_true", help="print the checks and exit")
    parser.add_argument("--simulate-linux", action="store_true", help="test the Linux branches without a Linux machine; this is a simulation, not a Linux run")
    parser.add_argument("--project", type=Path, default=PROJECT, help="project folder (tests)")
    args = parser.parse_args(argv)
    if args.simulate_linux:
        return simulate_linux()
    machine = Machine(system=platform.system(), project=args.project.resolve(), app=args.project.resolve() / "TrainWebsite")
    try:
        if args.check:
            paths = machine.read_paths()
            print_checks(checks(machine, paths, port=args.port))
            card = _card_memory(machine)
            rows = model_rows(machine, paths, card=card)
            print_model_table(rows, card, context=shared.setup_choice(machine.project)[1])
            return 0
        if _marker_is_ready(machine):
            current = checks(machine, machine.read_paths(), port=args.port)
            if all(item.ok for item in current):
                return ready_menu(
                    machine, machine.read_paths(), port=args.port, no_start=args.no_start
                )
        return first_run(machine, port=args.port, no_start=args.no_start)
    except SetupError as exc:
        print(f"\nSetup stopped: {exc}")
        print("No success was claimed. Fix the reason above, then run Setup again.")
        return 1
    except KeyboardInterrupt:
        print("\nSetup stopped by the user. No success was claimed.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
