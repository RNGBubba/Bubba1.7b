"""The second engine: llama.cpp's ``llama-server``, beside the PyTorch one.

The PyTorch server in ``bubba/serving`` stays the default and is untouched. This
module only knows how to run the other child: where its binary and GGUF live, the
exact command line, how to read its health, how much of the card it holds, and
whether the GGUF is older than the weights it came from.

A GGUF is a derived file, not a model. The HF folder stays the source of truth
for the model list, the name, snapshots and J-Space; a missing GGUF only turns
this engine off, it never removes a model.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import config

EXE = config.PROJECT / "tools" / "llama-b13132-cuda12" / "llama-server.exe"
QUANTIZE = config.PROJECT / "tools" / "llama-b13132-cuda12" / "llama-quantize.exe"
CONVERTER = config.PROJECT / "tools" / "llama-b13132-cuda12" / "convert_hf_to_gguf.py"
# The converter at b13132 needs the gguf package from its own tag; that copy is
# beside the binary so the project venv keeps the package the exporter expects.
# Both folders come from configs/paths.json, so no drive letter lives here.
CONVERTER_PYTHONPATH = config.CONVERTER_PATH
GGUF_HOME = config.GGUF


def use_paths() -> None:
    """Pick up a GGUF folder the owner changed on the page, with no restart."""

    global GGUF_HOME, CONVERTER_PYTHONPATH
    GGUF_HOME = config.GGUF
    CONVERTER_PYTHONPATH = config.CONVERTER_PATH


LOG_PATH = config.LOGS / "llamacpp.log"
EXPORT_LOG = config.LOGS / "gguf-export.log"
SEED = "42"
DEFAULT_QUANT = "Q6_K"


def default_gguf(folder_name: str) -> Path:
    """Where this engine looks for one model's GGUF: F:, never C:.

    A dated file (`<folder>-Q6_K-2026-12-12.gguf`) wins, so a rebuild is found
    without being renamed over the file it replaces. The plain name stays the
    fallback.
    """

    plain = GGUF_HOME / f"{folder_name}-{DEFAULT_QUANT}.gguf"
    dated = sorted(GGUF_HOME.glob(f"{folder_name}-{DEFAULT_QUANT}-*.gguf"))
    return dated[-1] if dated else plain


def command(gguf: Path, port: int, limit: int) -> list[str]:
    """The exact llama-server command line this engine runs."""

    return [
        str(EXE),
        "-m",
        str(gguf),
        "-ngl",
        "99",
        "-c",
        str(int(limit)),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
        "--seed",
        SEED,
    ]


def probe(port: int, path: str, timeout: float = 0.8) -> dict[str, Any] | None:
    """One GET on the child, or None when it does not answer in time."""

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as reply:
            return json.loads(reply.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _nvidia(query: str) -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except Exception:  # noqa: BLE001 - the card line must never fail a start
        return ""
    return (result.stdout or "").strip()


def vram(pid: int | None) -> dict[str, int | None]:
    """The child's memory on the card, and the card's total, in MiB."""

    used = None
    source = None
    if pid:
        for line in _nvidia("compute-apps=pid,used_memory").splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == int(pid):
                try:
                    used = int(parts[1])
                    source = "process"
                except ValueError:
                    used = None
                break
    if used is None:
        # The Windows driver reports [N/A] per process, so fall back to the
        # card's own used figure and say so; never invent a number.
        taken = _nvidia("gpu=memory.used").splitlines()
        if taken and taken[0].strip().isdigit():
            used = int(taken[0].strip())
            source = "card"
    total = None
    first = _nvidia("gpu=memory.total").splitlines()
    if first and first[0].strip().isdigit():
        total = int(first[0].strip())
    return {"used_mb": used, "total_mb": total, "source": source}


def newest_weights_at(folder: Path) -> float:
    """mtime of the newest file that the weights folder is made of."""

    newest = 0.0
    for name in ("config.json", "model.safetensors", "model.safetensors.index.json"):
        path = folder / name
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    for shard in folder.glob("*.safetensors"):
        try:
            newest = max(newest, shard.stat().st_mtime)
        except OSError:
            continue
    return newest


def gguf_facts(gguf: Path | None, folder: Path | None) -> dict[str, Any]:
    """Whether the GGUF is there, and whether it is older than the weights."""

    if gguf is None:
        return {
            "gguf_exists": False,
            "gguf_stale": False,
            "gguf_stale_line": None,
            "gguf_size_label": None,
        }
    exists = gguf.is_file()
    size_label = None
    if exists:
        try:
            size_label = f"{gguf.stat().st_size / 1e9:.2f} GB"
        except OSError:
            size_label = None
    stale = False
    line = None
    if exists and folder is not None:
        try:
            made = gguf.stat().st_mtime
        except OSError:
            made = 0.0
        weights = newest_weights_at(folder)
        stale = bool(weights and made and weights > made + 1.0)
        if stale:
            line = (
                f"{gguf.name} is older than the weights in {folder.name}. "
                "Export it again before you trust an answer from this engine."
            )
    if not exists:
        line = f"{gguf} is not there. Export it, or pick another GGUF."
    return {
        "gguf_exists": exists,
        "gguf_stale": stale,
        "gguf_stale_line": line,
        "gguf_size_label": size_label,
    }


def engine_label(gguf: Path | None, display: str | None) -> str:
    """The line the page shows for this engine, naming the file it runs."""

    tail = f" from {display}" if display else ""
    if gguf is None:
        return f"llama.cpp{tail}"
    stem = gguf.stem.upper()
    quant = DEFAULT_QUANT if DEFAULT_QUANT in stem else "GGUF"
    return f"llama.cpp, {quant}{tail}"


class Exporter:
    """One background export, started only from the page's own button."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {"state": "idle", "log_tail": [], "started_at": None}
        self._thread: threading.Thread | None = None

    def state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def running(self) -> bool:
        with self._lock:
            return self._state.get("state") == "running"

    def start(self, folder: Path, dest: Path) -> dict[str, Any]:
        with self._lock:
            if self._state.get("state") == "running":
                raise RuntimeError("an export is already running")
            self._state = {
                "state": "running",
                "log_tail": [],
                "started_at": config.now_iso(),
                "dest": str(dest),
                "error": None,
            }
        thread = threading.Thread(
            target=self._run, args=(folder, dest), name="gguf-export", daemon=True
        )
        self._thread = thread
        thread.start()
        return self.state()

    def _log(self, text: str) -> None:
        with self._lock:
            rows = list(self._state.get("log_tail") or [])
            rows.append(text.rstrip())
            self._state["log_tail"] = rows[-20:]

    def _run(self, folder: Path, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        f16 = dest.with_name(f"{dest.stem.rsplit('-', 1)[0]}-f16.gguf")
        env = dict(os.environ)
        env["PYTHONPATH"] = CONVERTER_PYTHONPATH
        steps = [
            [
                sys.executable,
                "-u",
                str(CONVERTER),
                str(folder),
                "--outfile",
                str(f16),
                "--outtype",
                "f16",
            ],
            [str(QUANTIZE), str(f16), str(dest), DEFAULT_QUANT],
        ]
        try:
            for step in steps:
                self._log("run: " + " ".join(step))
                result = subprocess.run(
                    step,
                    cwd=str(config.PROJECT),
                    capture_output=True,
                    text=True,
                    timeout=3600,
                    check=False,
                    env=env,
                )
                tail = (result.stdout or "").strip().splitlines()[-4:]
                for row in tail:
                    self._log(row)
                if result.returncode != 0:
                    raise RuntimeError(
                        f"{Path(step[0]).name} exited {result.returncode}: "
                        f"{(result.stderr or '').strip()[-300:]}"
                    )
        except Exception as exc:  # noqa: BLE001 - the page shows the reason
            self._log(f"failed: {exc}")
            with self._lock:
                self._state["state"] = "failed"
                self._state["error"] = str(exc)
            return
        with self._lock:
            self._state["state"] = "done"
            self._state["finished_at"] = config.now_iso()
        self._log(f"done: {dest}")


exporter = Exporter()


def wait_ready(port: int, deadline: float) -> bool:
    """True once /health answers, or the deadline passes."""

    while time.time() < deadline:
        if probe(port, "/health", timeout=0.5) is not None:
            return True
        time.sleep(0.3)
    return False
