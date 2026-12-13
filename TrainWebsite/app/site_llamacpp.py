"""The site's side of the llama.cpp serving path.

The path itself is ``bubba/serving/llamacpp.py`` and its flags are
``configs/serving-llamacpp.json``.  This module reads that config, builds the
one command the site runs (the backend's own CLI), fetches the backend's
``/health`` unchanged, and says what failed in plain words.  It never builds a
``llama-server`` command line: two flag lists would drift.

The config file belongs to the serving owner.  This module only reads it.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import psutil

from . import config
from .site_store import SiteError, human_bytes, now_iso

PROJECT = config.PROJECT
DEFAULT_CONFIG = PROJECT / "configs" / "serving-llamacpp.json"
LABEL = "llama.cpp"
TOOL_CALLS_PROVED = True
TOOL_CALLS_TEXT = (
    "Tool calls are on in Chat for the llama.cpp engine. The model may read only "
    "the tool folder set on Chat."
)
_PYTHON: str | None = None
_VRAM_KEYS = {"vram_bytes", "vram_used_bytes", "gpu_memory_used_bytes"}
_VRAM_CACHE: tuple[float, tuple[int | None, str | None]] | None = None


def config_path() -> Path:
    """The engine config.  ``BUBBA_SITE_SERVING_CONFIG`` is for tests only."""

    raw = os.environ.get("BUBBA_SITE_SERVING_CONFIG", "").strip()
    return Path(raw) if raw else DEFAULT_CONFIG


def _expand(value: str) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (PROJECT / path).resolve()


def _backend() -> tuple[Any, Any]:
    """The backend's own config class, so bounds and warnings are not copied."""

    root = str(PROJECT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from bubba.serving.llamacpp import ContextRefused, LlamaCppConfig

    return LlamaCppConfig, ContextRefused


def facts() -> dict[str, Any]:
    """What the engine config says, and whether this machine can run it."""

    path = config_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        return {
            "engine": "llamacpp",
            "label": LABEL,
            "release_path": True,
            "tool_calls": TOOL_CALLS_PROVED,
            "ready": False,
            "issues": [f"No llama.cpp engine config at {path}."],
            "config_path": str(path),
            "min_context": 4096,
            "max_context": 262144,
            "warn_above": 32768,
            "context": 8192,
        }
    except ValueError as exc:
        return {
            "engine": "llamacpp",
            "label": LABEL,
            "release_path": True,
            "tool_calls": TOOL_CALLS_PROVED,
            "ready": False,
            "issues": [f"{path} is not valid JSON: {exc}"],
            "config_path": str(path),
            "min_context": 4096,
            "max_context": 262144,
            "warn_above": 32768,
            "context": 8192,
        }
    if not isinstance(raw, dict):
        return {
            "engine": "llamacpp",
            "label": LABEL,
            "release_path": True,
            "tool_calls": TOOL_CALLS_PROVED,
            "ready": False,
            "issues": [f"{path} must hold a JSON object."],
            "config_path": str(path),
            "min_context": 4096,
            "max_context": 262144,
            "warn_above": 32768,
            "context": 8192,
        }

    exe = _expand(raw["exe"]) if raw.get("exe") else None
    gguf = _expand(raw["gguf"]) if raw.get("gguf") else None
    issues: list[str] = []
    try:
        engine, _ = _backend()
        engine.from_dict(raw)
        ready = True
    except (TypeError, ValueError) as exc:
        ready = False
        issues.append(str(exc))
    except Exception as exc:  # noqa: BLE001 - a broken backend import is an issue, not a crash
        ready = False
        issues.append(f"The llama.cpp backend cannot be imported: {type(exc).__name__}: {exc}")

    def number(key: str, default: int) -> int:
        try:
            return int(raw.get(key) or default)
        except (TypeError, ValueError):
            return default

    return {
        "engine": "llamacpp",
        "label": LABEL,
        "release_path": True,
        "tool_calls": TOOL_CALLS_PROVED,
        "ready": ready,
        "issues": issues,
        "config_path": str(path),
        "exe": str(exe) if exe else None,
        "exe_exists": bool(exe and exe.is_file()),
        "gguf": str(gguf) if gguf else None,
        "gguf_exists": bool(gguf and gguf.is_file()),
        "gguf_bytes": _size(gguf),
        "chat_template": str(raw.get("chat_template_file") or "") or None,
        "alias": str(raw.get("alias") or ""),
        "model_name": str(raw.get("model_name") or ""),
        "context": number("context", 8192),
        "min_context": number("min_context", 4096),
        "max_context": number("max_context", 262144),
        "warn_above": number("warn_above", 32768),
        "cache_type_k": str(raw.get("cache_type_k") or ""),
        "cache_type_v": str(raw.get("cache_type_v") or ""),
        "flash_attn": str(raw.get("flash_attn") or ""),
        "slots": number("slots", 1),
        "port": number("port", 8090),
    }


def _size(path: Path | None) -> int | None:
    if path is None:
        return None
    try:
        return path.stat().st_size if path.is_file() else None
    except OSError:
        return None


def context_warnings(context: int) -> list[str]:
    """The backend's own warning for a long context; a refusal outside its range.

    ``ContextRefused`` is a ``ValueError`` and carries the numbers.  The warning
    never blocks: above ``warn_above`` the engine starts and says why it is slow.
    """

    engine_cls, refused = _backend()
    path = config_path()
    try:
        engine = engine_cls.load(path)
    except (OSError, ValueError) as exc:
        raise SiteError(
            503,
            "llama_not_ready",
            f"The llama.cpp engine is not ready: {exc}",
            action=f"Fix {path}, then try again.",
            details={"config_path": str(path)},
        ) from None
    try:
        return list(engine.check_context(int(context)))
    except refused as exc:
        raise SiteError(
            400,
            "invalid_context",
            str(exc),
            field="context",
            action=f"Choose a context from {engine.min_context:,} to {engine.max_context:,} tokens.",
            details={
                "asked": int(context),
                "min": engine.min_context,
                "max": engine.max_context,
            },
        ) from None


def python_exe() -> str:
    """A backend interpreter that also has FastEmbed, so memory is real.

    The project venv is Python 3.15 on this machine and has no FastEmbed.  A
    serving process started from it can run llama.cpp but must not report a
    green memory: the store's BGE embedder cannot open.  The S1 venv is Python
    3.12 with both the backend and FastEmbed; it is the first candidate that
    satisfies both imports.  When no candidate has both, the fallback is the
    current interpreter and serving's own probe reports memory false with the
    real import error.
    """

    global _PYTHON
    if _PYTHON:
        return _PYTHON
    candidates = [
        Path(os.environ["BUBBA_SERVING_PYTHON"]) if os.environ.get("BUBBA_SERVING_PYTHON") else None,
        PROJECT / ".venv" / "Scripts" / "python.exe",
        PROJECT / ".venv" / "bin" / "python",
        PROJECT.parent / f"{PROJECT.name}-s1-venv" / "Scripts" / "python.exe",
        PROJECT.parent / f"{PROJECT.name}-s1-venv" / "bin" / "python",
        Path(sys.executable),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file() and _can_import(candidate):
            _PYTHON = str(candidate)
            return _PYTHON
    _PYTHON = sys.executable
    return _PYTHON


def _can_import(python: Path) -> bool:
    try:
        done = subprocess.run(
            [
                str(python),
                "-c",
                "import bubba.serving.llamacpp; import fastembed",
            ],
            cwd=str(PROJECT),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0


def command(context: int, port: int, *, gguf: str | Path | None = None) -> list[str]:
    """The backend's own CLI, with the config and the context it must serve."""

    command = [
        python_exe(),
        "-m",
        "bubba.serving",
        "--engine",
        "llamacpp",
        "--config",
        str(config_path()),
        "--max-model-len",
        str(int(context)),
        "--port",
        str(int(port)),
    ]
    if gguf:
        command += ["--gguf", str(gguf)]
    return command


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", int(port)))
        except OSError:
            return False
    return True


def health_url(port: int) -> str:
    return f"http://127.0.0.1:{int(port)}/health"


def _number_in(payload: Any, keys: set[str]) -> int | None:
    """A named byte count anywhere in the backend's health body."""

    if isinstance(payload, dict):
        for key, value in payload.items():
            if (
                key in keys
                and isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value >= 0
            ):
                return int(value)
        for value in payload.values():
            found = _number_in(value, keys)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _number_in(value, keys)
            if found is not None:
                return found
    return None


def nvidia_vram() -> tuple[int | None, str | None]:
    """The card's used memory from nvidia-smi, or ``(None, None)``.

    The number covers the whole card and can include another program; the page
    says so. A five-second cache keeps a polling page from starting a process
    on every request; the moment is the real read time.
    """

    global _VRAM_CACHE
    if _VRAM_CACHE is not None and time.monotonic() - _VRAM_CACHE[0] < 5.0:
        return _VRAM_CACHE[1]
    result: tuple[int | None, str | None] = (None, None)
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            done = subprocess.run(
                [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            rows = (done.stdout or "").strip().splitlines()
            if done.returncode == 0 and rows:
                mib = int(rows[0].strip().split()[0])
                result = (mib * 1024 * 1024, now_iso())
        except (OSError, ValueError, subprocess.SubprocessError, IndexError):
            result = (None, None)
    _VRAM_CACHE = (time.monotonic(), result)
    return result


def vram(health: dict[str, Any] | None) -> dict[str, Any]:
    """VRAM with its source and read time; never a bare number and never zero unread."""

    read_at = now_iso()
    value = _number_in(health, _VRAM_KEYS)
    if value is not None:
        return {
            "bytes": value,
            "text": human_bytes(value),
            "source": "the server's /health",
            "read_at": read_at,
            "detail": "",
        }
    used, at = nvidia_vram()
    if used is not None:
        return {
            "bytes": used,
            "text": human_bytes(used),
            "source": "nvidia-smi",
            "read_at": at,
            "detail": "the card's used memory, includes other programs",
        }
    return {
        "bytes": None,
        "text": "not reported",
        "source": None,
        "read_at": None,
        "detail": "",
    }


def proxy_health(port: object) -> tuple[dict[str, Any] | None, int | None, str | None]:
    """The backend's own ``/health`` body, unchanged, and its status code."""

    if not isinstance(port, int) or port <= 0:
        return None, None, "No model server port is recorded."
    url = health_url(port)
    try:
        with urllib.request.urlopen(url, timeout=5.0) as reply:
            body = reply.read().decode("utf-8", "replace")
            code = int(reply.status)
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        try:
            body = exc.read().decode("utf-8", "replace")
        except OSError:
            return None, code, f"The model server answered {code} with no body."
    except urllib.error.URLError:
        return None, None, f"The model server is not answering on port {port}."
    except (OSError, ValueError):
        return None, None, f"The model server is not answering on port {port}."
    try:
        payload = json.loads(body)
    except ValueError:
        return None, code, f"The model server answered {code} with a body that is not JSON."
    if not isinstance(payload, dict):
        return None, code, f"The model server answered {code} with a body that is not an object."
    return payload, code, None


def last_error(job: dict[str, Any] | None) -> str | None:
    """The last plain error the backend printed, or the job's own reason."""

    if not job:
        return None
    log = job.get("log_path")
    if log:
        try:
            rows = Path(str(log)).read_text(encoding="utf-8", errors="replace").splitlines()[-400:]
        except OSError:
            rows = []
        for line in reversed(rows):
            text = line.strip()
            if text.startswith("llama.cpp:"):
                return text[len("llama.cpp:") :].strip() or None
    reason = str((job.get("terminal") or {}).get("reason") or "").strip()
    if reason and reason != "stop requested":
        return reason
    error = job.get("error")
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    return None


def _state_file() -> dict[str, Any]:
    """The backend's own state file, read only, for an orphan check."""

    path = PROJECT / ".cache" / "llamacpp" / "server.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _health_alive(port: object) -> bool:
    if not isinstance(port, int) or port <= 0:
        return False
    try:
        with urllib.request.urlopen(health_url(port), timeout=1.5) as reply:
            body = json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except (OSError, ValueError):
            return False
    except (urllib.error.URLError, OSError, ValueError):
        return False
    return isinstance(body, dict) and str(body.get("status", "")).startswith(("ok", "loading"))


def stop_leftover(expect_gguf: str | None) -> int | None:
    """Stop a model this site started when its proxy died without cleanup.

    Only a process whose own command line names the same GGUF is touched.  A
    llama-server from another owner is left alone and reported by name.
    """

    state = _state_file()
    pid = state.get("pid")
    port = state.get("port")
    gguf = str(state.get("gguf") or "")
    if not pid or not expect_gguf or expect_gguf not in gguf:
        return None
    if not _health_alive(port):
        return None
    try:
        process = psutil.Process(int(pid))
        if expect_gguf not in " ".join(process.cmdline()):
            return None
        process.terminate()
        process.wait(timeout=20)
    except (psutil.Error, OSError, ValueError, TypeError):
        return None
    return int(pid)
