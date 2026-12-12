"""One inference server, started and stopped from the console (piece 3).

The console owns exactly one ``python -m bubba.serving`` child. This module
finds the model folders, checks the port, starts the child, reads its log, asks
``/health`` and ``/v1/models`` what they say, and stops the child when the
console stops. It never loads a model itself and it never serves a second one:
two models at once is not a feature this page pretends to have.

The child is a plain process tree, so a closed browser tab does not kill it, but
a closed console does: the state file records the pid and the console stops the
tree at shutdown.
"""

from __future__ import annotations

import json
import os
import socket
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

from . import config, estimate, llamacpp, modelnames, snapshots

DEFAULT_PORT = 8000
PORT_RANGE = (1024, 65535)
MODEL_FILES = ("config.json", "model.safetensors")
# A sharded folder keeps its weights in shards that the index names.
MODEL_INDEX = "model.safetensors.index.json"


def _has_weights(folder: Path) -> bool:
    """True for one weights file or a shard set named by its index."""

    if not (folder / "config.json").is_file():
        return False
    return (folder / "model.safetensors").is_file() or (folder / MODEL_INDEX).is_file()


# A folder is a model when these two files are there. The manifest check is the
# server's job (it verifies the weight hash before it loads code).
STATE_PATH = config.DATA / "serving.json"
LOG_PATH = config.LOGS / "serving.log"
PROBE_TIMEOUT_S = 0.5
START_GRACE_S = 6.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pid_is_our_server(pid: int | None) -> bool:
    """True only when that pid still runs ``bubba.serving``.

    A pid on its own proves nothing: Windows reuses pids, and the state file can
    outlive a hard kill. Before anything is killed, the command line is checked.
    """

    if not pid:
        return False
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is installed in the venv
        return True
    try:
        process = psutil.Process(int(pid))
        command = " ".join(process.cmdline() or [])
        # Two engines, one state file: either child is ours.
        return "bubba.serving" in command or "llama-server" in command
    except Exception:
        return False


def _size_label(size: int) -> str:
    if size >= 1_000_000_000:
        return f"{size / 1e9:.1f} GB"
    if size >= 1_000_000:
        return f"{size / 1e6:.0f} MB"
    return f"{size / 1000:.0f} KB"


def _compact(value: int | float | None) -> str:
    """A short count: 1.785B, 4.2B, 22T. Used on the model cards."""

    try:
        size = float(value or 0)
    except (TypeError, ValueError):
        return "0"
    # Three digits for billions (1.785B), one for millions (154.2M).
    for unit, scale, places in (("T", 1e12, 2), ("B", 1e9, 3), ("M", 1e6, 1), ("k", 1e3, 0)):
        if size >= scale:
            text = f"{size / scale:.{places}f}".rstrip("0").rstrip(".")
            return f"{text}{unit}"
    return str(int(size))


def _percent(tokens: int, goal: int) -> float | None:
    if goal <= 0:
        return None
    return round(tokens / goal * 100, 2)


def _percent_label(percent: float | None) -> str:
    """A whole percent once it is worth a whole number: 4%, 42%, 0.3%."""

    if percent is None:
        return "goal not set"
    if percent >= 1 or percent == 0:
        return f"{percent:.0f}%"
    return f"{percent:.1f}%"


def _training_facts(folder: Path) -> dict[str, Any]:
    """Params and the carried-forward token total for one model folder.

    The total comes from ``lineage.json``, which the merge writes, so it is the
    same number the Snapshots page shows. A model with no lineage has seen no
    tokens yet.
    """

    manifest = config.read_json(folder / "manifest.json", {}) or {}
    export = config.read_json(folder / "bubba_export.json", {}) or {}
    params = None
    for source, key in ((export, "parameters"), (manifest, "parameter_count")):
        if isinstance(source, dict) and source.get(key):
            params = source.get(key)
            break
    # One owner for the carried-forward totals: the same readers the Snapshots
    # page uses, so the pages cannot disagree. Steps are kept apart from tokens
    # because a batch can carry a different number of tokens per step.
    split = snapshots.token_split(folder.name)
    base = int(split["base_tokens"])
    own = int(split["own_tokens"])
    tokens = int(split["tokens_total"])
    steps = snapshots.base_step(folder.name)
    # One number: what these weights have seen, base training and our runs
    # together. The split stays in the record for the maths, and is never
    # printed beside the number.
    saved_goal = config.target_tokens()
    goal = max(saved_goal, tokens) if saved_goal else 0
    percent = _percent(tokens, goal)
    if goal:
        progress = f"{_compact(tokens)} / {_compact(goal)} tokens"
    else:
        progress = f"{_compact(tokens)} tokens"
    parts: list[str] = []
    if params:
        parts.append(f"{_compact(params)} params")
    parts.append(progress)
    parts.append(f"{_compact(steps)} steps")
    parts.append(_percent_label(percent))
    return {
        "params": params,
        "params_label": _compact(params) if params else None,
        "tokens_total": tokens,
        "base_tokens": base,
        "own_tokens": own,
        "base_model": split.get("base_model"),
        "base_tokens_kind": split.get("base_tokens_kind"),
        "base_tokens_source": split.get("base_tokens_source"),
        "tokens_label": _compact(tokens),
        "steps_total": steps,
        "steps_label": _compact(steps),
        "goal_tokens": goal,
        "goal_label": _compact(goal) if goal else None,
        "percent": percent,
        "percent_label": _percent_label(percent),
        "token_line": ", ".join(parts),
    }


# The New Run form reads the same facts, so its card cannot disagree with the
# Server and Chat cards.
training_facts = _training_facts


def _model_folders() -> list[Path]:
    """Every folder under ``exports/`` or ``TrainWebsite/exports/`` that is a model.

    ``TrainWebsite/exports`` holds one folder per run, each with ``merged``
    folders inside, so the scan goes one level deeper there.
    """

    found: list[Path] = []
    roots = [*config.MODEL_ROOTS, config.OUT_EXPORTS]
    for root in roots:
        if not root.is_dir():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir():
                continue
            if _has_weights(entry):
                found.append(entry)
                continue
            for child in sorted(entry.iterdir()):
                if child.is_dir() and _has_weights(child):
                    found.append(child)
    return found


def _newest_weights_at(folder: Path) -> float:
    """When the weights in this folder last changed, as a timestamp.

    A merge swaps the folder in place, so the file times are the record of the
    newest weights. ``lineage.json`` is written by the same merge.
    """

    newest = 0.0
    for path in list(folder.glob("model.safetensors*")) + [folder / "lineage.json"]:
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return newest


def _weights_size(folder: Path) -> int:
    try:
        return (folder / "model.safetensors").stat().st_size
    except OSError:
        pass
    # A sharded folder: the sum of its shards is the size a reader cares about.
    return sum(path.stat().st_size for path in folder.glob("*.safetensors") if path.is_file())


def _relative(folder: Path) -> str:
    """The id a page sends back: project-relative when it can be, else absolute."""

    try:
        return str(folder.relative_to(config.PROJECT)).replace("\\", "/")
    except ValueError:
        return str(folder).replace("\\", "/")


def _model_id(folder: Path) -> str:
    """The dropdown value: the folder path inside the project, with forward slashes."""

    return _relative(folder)


def _model_name(folder: Path) -> str:
    """The folder name: the identity kept in the state file."""

    return folder.name


def _is_model(folder: Path) -> bool:
    return _has_weights(folder)


def _resolve(key: str) -> Path:
    """Turn a folder name into a path, refusing anything outside the two roots."""

    text = str(key or "").strip()
    if not text or text in {".", ".."} or ".." in text.replace("\\", "/").split("/"):
        raise HTTPException(status_code=400, detail="choose a model from the list")
    folders = _model_folders()
    for folder in folders:
        if _model_id(folder) == text:
            return folder
    # A bare folder name is accepted when it names exactly one model.
    by_name = [folder for folder in folders if modelnames.accepts(text, _model_name(folder))]
    if len(by_name) == 1:
        return by_name[0]
    # A path saved before the model moved still names it: the last part of the
    # path is the folder name. This keeps an old serving.json, a saved chat
    # conversation or a link working after a model changes disk.
    tail = text.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    if tail and tail != text:
        for folder in folders:
            if modelnames.accepts(tail, _model_name(folder)):
                return folder
    if not folders:
        raise HTTPException(
            status_code=400,
            detail=(
                "no model folders found. Put an export under exports/ (it needs "
                "config.json and model.safetensors)."
            ),
        )
    raise HTTPException(
        status_code=400,
        detail=(
            f"{text!r} is not a model folder in this project. A model folder holds "
            "config.json and model.safetensors."
        ),
    )


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _gpu_name() -> str | None:
    """The card's name, for the engine line; None when nvidia-smi is absent."""

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    first = (result.stdout or "").strip().splitlines()
    return first[0].strip() if first else None


def _probe(port: int, path: str) -> dict[str, Any] | None:
    url = f"http://127.0.0.1:{port}{path}"
    try:
        with urllib.request.urlopen(url, timeout=PROBE_TIMEOUT_S) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _uptime_label(seconds: float) -> str:
    total = int(max(0.0, seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _parse_stamp(text: str | None) -> float | None:
    """A stored time as a timestamp. The state file writes ``+00:00``, not ``Z``."""

    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _snippets(port: int, model: str, default_tokens: int | None = None) -> dict[str, str]:
    # The example sends the server's own answer length, so a copied snippet and
    # the page never disagree about the number.
    tokens = int(default_tokens or 1024)
    base = f"http://127.0.0.1:{port}/v1"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello in five words."}],
        "max_tokens": tokens,
        "stream": True,
    }
    body = json.dumps(payload, ensure_ascii=False)
    curl = (
        f"curl -sN {base}/chat/completions \\\n"
        '  -H "Content-Type: application/json" \\\n'
        f"  -d '{body}'"
    )
    python = (
        "import json\n\nimport requests\n\n"
        f'url = "{base}/chat/completions"\n'
        "body = {\n"
        f'    "model": "{model}",\n'
        '    "messages": [{"role": "user", "content": "Say hello in five words."}],\n'
        f'    "max_tokens": {tokens},\n'
        '    "stream": True,\n'
        "}\n\n"
        "with requests.post(url, json=body, stream=True, timeout=None) as response:\n"
        "    response.raise_for_status()\n"
        "    for line in response.iter_lines(decode_unicode=True):\n"
        '        if not line or not line.startswith("data: "):\n'
        "            continue\n"
        '        data = line[len("data: ") :]\n'
        '        if data == "[DONE]":\n'
        "            break\n"
        '        print(json.loads(data)["choices"][0]["delta"].get("content", ""), '
        'end="", flush=True)\n'
    )
    client = (
        f"Base URL: {base}\n"
        f"Model: {model}\n"
        "API key: not needed (local only, nothing leaves this computer)\n"
        "Any OpenAI-compatible client: set the base URL above and put any text "
        "in the API key box.\n"
        "LM Studio runs its own server and cannot connect out to this one.\n"
        "PowerShell: run the curl example as curl.exe on one line, not this one."
    )
    return {"curl": curl, "python": python, "client": client}


class ServingManager:
    """The one child process, its log and the choice the page keeps."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        state = config.read_json(STATE_PATH, {})
        self._state: dict[str, Any] = state if isinstance(state, dict) else {}

    # ---------------------------------------------------------------- facts
    def _save(self, **fields: Any) -> dict[str, Any]:
        self._state.update(fields)
        config.write_json(STATE_PATH, self._state)
        return self._state

    def models(self) -> dict[str, Any]:
        loaded = self._state.get("model") if (self._alive() or self._pid_alive()) else None
        selected = self._state.get("model")
        items: list[dict[str, Any]] = []
        # One entry per model name: the folders directly under exports/. A run's
        # own merged export is not a name, and the merge keeps the name current.
        model_roots = [root.resolve() for root in config.MODEL_ROOTS]
        for folder in _model_folders():
            if not any(folder.resolve().is_relative_to(root) for root in model_roots):
                continue
            size = _weights_size(folder)
            name = _model_name(folder)
            facts = _training_facts(folder)
            items.append(
                {
                    "folder": name,
                    "id": _model_id(folder),
                    "server_id": modelnames.canonical_id(name),
                    "label": modelnames.display_name(name),
                    "path": _relative(folder),
                    "size_bytes": size,
                    "size_label": _size_label(size),
                    "loaded": name == loaded,
                    "selected": name == selected,
                    "untrained": bool(
                        (config.read_json(folder / "config.json", {}) or {}).get("bubba_untrained")
                    ),
                    # Local means the folder sits in this project's exports/.
                    "local": bool(
                        any(folder.is_relative_to(root) for root in config.MODEL_ROOTS)
                        or folder.is_relative_to(config.OUT_EXPORTS)
                    ),
                    "window": estimate.window(folder),
                    "max_limit": estimate.max_limit(folder),
                    "default_limit": estimate.default_limit(folder),
                    **facts,
                }
            )
        items.sort(key=lambda item: (not item["selected"], item["path"]))
        # A limit saved for another model can be past this model's window (a v1
        # session keeps 65,536; v2 is 32,768). Report the usable number, so the
        # page never offers a limit this model cannot serve.
        chosen = selected or (items[0]["folder"] if items else None)
        top = next((int(item["max_limit"] or 0) for item in items if item["folder"] == chosen), 0)
        fallback = next(
            (int(item["default_limit"] or 0) for item in items if item["folder"] == chosen), 0
        )
        saved_limit = int(self._state.get("context_limit") or fallback or estimate.DEFAULT_LIMIT)
        if top and saved_limit > top:
            saved_limit = top
        return {
            "models": items,
            "selected": selected,
            "port": int(self._state.get("port") or DEFAULT_PORT),
            "context_limit": saved_limit,
            "cache_dtype": estimate.cache_mode(self._state.get("cache_dtype")),
            "cache_modes": sorted(estimate.CACHE_MODES),
            "default_limit": fallback or estimate.DEFAULT_LIMIT,
            "target_tokens": config.target_tokens(),
            # The engine never changes the list: a missing GGUF must not remove
            # a model or fail the hash gate.
            "engine": self._engine(),
            "gguf": str(self._gguf_path()) if self._gguf_path() else None,
            **llamacpp.gguf_facts(self._gguf_path(), self._weights_folder()),
        }

    def _alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def _pid_alive(self) -> bool:
        pid = self._state.get("pid")
        return bool(pid) and config.pid_alive(int(pid)) and _pid_is_our_server(pid)

    def _state_for(self, port: int) -> dict[str, Any]:
        alive = self._alive() or self._pid_alive()
        engine = self._engine()
        started = _parse_stamp(self._state.get("started_at"))
        uptime = time.time() - started if (started and alive) else 0.0
        health = _probe(port, "/health") if alive else None
        if engine == "llamacpp" and health is not None:
            health = self._llamacpp_health(port, health)
        # Skip the second probe while the model still loads: it would only wait
        # for its own timeout, and the name already comes from the state file.
        listing = None
        if health is not None and engine != "llamacpp":
            listing = _probe(port, "/v1/models")
        model_name = None
        server_model = None
        if listing:
            data = listing.get("data") or []
            if isinstance(data, list) and data and isinstance(data[0], dict):
                model_name = data[0].get("id")
                server_model = model_name
        if not alive:
            # A recorded pid that is gone means the child died on its own; a
            # stop clears the pid first, so it stays "stopped".
            state = "failed" if self._state.get("pid") else "stopped"
        elif health is not None:
            state = "running"
        else:
            state = "starting"
        if state == "running":
            model_name = model_name or health.get("model") or self._state.get("model")
        # The server reports its id; the page reads the display name.
        display = modelnames.display_for(model_name) or model_name
        default_tokens = None
        if isinstance(health, dict):
            default_tokens = health.get("default_max_tokens")
        # The training numbers of the model that is live, for the Chat page line.
        facts: dict[str, Any] = {}
        live_window = 0
        live_folder = self._state.get("model")
        weights_at = 0.0
        if live_folder:
            for candidate in _model_folders():
                if _model_name(candidate) == live_folder:
                    facts = _training_facts(candidate)
                    weights_at = _newest_weights_at(candidate)
                    live_window = estimate.max_limit(candidate)
                    break
        # A merge writes the model folder in place. A server that started before
        # that write is serving the old weights, and the page must say so.
        stale = bool(alive and weights_at and started and weights_at > started + 1.0)
        stale_line = None
        if stale:
            stale_line = (
                f"The weights of {display or live_folder} changed after this server "
                "started. Restart it to serve the new weights."
            )
        return {
            "running": state == "running",
            "state": state,
            "port": port,
            "model": self._state.get("model"),
            "model_name": display,
            "model_id": server_model or self._state.get("model"),
            "folder": self._state.get("path"),
            "pid": self._state.get("pid") if alive else None,
            "started_at": self._state.get("started_at"),
            "uptime_s": round(uptime, 1),
            "uptime_label": _uptime_label(uptime) if alive else None,
            "kv_cache": (health or {}).get("kv_cache"),
            "context_limit": (
                min(int(self._state.get("context_limit") or 0), live_window)
                if (live_window and int(self._state.get("context_limit") or 0) > live_window)
                else self._state.get("context_limit")
            ),
            "cache_dtype": estimate.cache_mode(self._state.get("cache_dtype")),
            "token_line": facts.get("token_line"),
            "tokens_total": facts.get("tokens_total"),
            "percent": facts.get("percent"),
            "weights_changed_at": (
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(weights_at)) if weights_at else None
            ),
            "stale": stale,
            "stale_line": stale_line,
            "health": health,
            # What the child says is doing the work. A page shows these instead
            # of guessing from the speed of an answer.
            "device": (health or {}).get("device"),
            "device_name": (health or {}).get("device_name"),
            "quantized": (health or {}).get("quantized"),
            "vram_allocated_gb": (health or {}).get("vram_allocated_gb"),
            "cpu_weights_gb": (health or {}).get("cpu_weights_gb"),
            "rope_scaling": (health or {}).get("rope_scaling"),
            "probe_error": None
            if (health is not None or not alive)
            else "the process is alive but /health does not answer yet",
            "exit_code": (
                self._process.poll() if self._process is not None and not self._alive() else None
            ),
            "base_url": f"http://127.0.0.1:{port}/v1",
            "snippets": _snippets(
                port,
                server_model or model_name or self._state.get("model") or "model",
                default_tokens,
            ),
            **self._engine_facts(display, port, alive),
        }

    # --------------------------------------------------------------- engines
    def _engine(self) -> str:
        """The saved engine. Anything unknown reads as the default."""

        value = str(self._state.get("engine") or "pytorch").strip().lower()
        return "llamacpp" if value == "llamacpp" else "pytorch"

    def _gguf_path(self) -> Path | None:
        saved = str(self._state.get("gguf") or "").strip()
        if saved:
            return Path(saved)
        name = str(self._state.get("model") or "").strip()
        return llamacpp.default_gguf(name) if name else None

    def _weights_folder(self) -> Path | None:
        name = str(self._state.get("model") or "").strip()
        if not name:
            return None
        try:
            return _resolve(name)
        except HTTPException:
            return None

    def _llamacpp_health(self, port: int, raw: dict[str, Any]) -> dict[str, Any]:
        """The same health shape the page reads, said by this engine."""

        props = llamacpp.probe(port, "/props", timeout=1.0) or {}
        settings = props.get("default_generation_settings") or {}
        window = int(settings.get("n_ctx") or self._state.get("context_limit") or 0)
        pid = self._state.get("pid")
        memory = llamacpp.vram(int(pid) if pid else None)
        store = config.PROJECT / "store" / "memory.sqlite3"
        return {
            "status": raw.get("status"),
            "model": self._state.get("model"),
            "model_name": modelnames.display_for(self._state.get("model")),
            "max_model_len": window or None,
            "default_max_len": window or None,
            "default_max_tokens": 1024,
            "max_output_tokens": window or None,
            "chat": True,
            # The console builds the pack itself on this engine; the flag says
            # the store is there, not that the child reads it.
            "memory": store.is_file(),
            "jspace": False,
            "max_concurrency": 1,
            "kv_cache": {
                "enabled": True,
                "reason": (
                    "llama.cpp decodes on its own key/value cache inside the C++ "
                    "loop, so every step reads one token."
                ),
                "store": "f16",
            },
            "device": "cuda",
            "device_name": _gpu_name(),
            "quantized": True,
            "vram_allocated_gb": round(memory["used_mb"] / 1024, 2) if memory["used_mb"] else None,
            "cpu_weights_gb": 0.0,
            "rope_scaling": None,
        }

    def _engine_facts(self, display: str | None, port: int, alive: bool) -> dict[str, Any]:
        """The engine line, the GGUF and the card numbers, for the page."""

        engine = self._engine()
        gguf = self._gguf_path()
        folder = self._weights_folder()
        facts = llamacpp.gguf_facts(gguf, folder)
        # nvidia-smi is only asked for the engine that runs outside Python, so a
        # PyTorch status never shells out and never slows the page.
        memory: dict[str, int | None] = {"used_mb": None, "total_mb": None}
        if engine == "llamacpp":
            pid = self._state.get("pid") if alive else None
            memory = llamacpp.vram(int(pid) if pid else None)
        name = modelnames.display_for(self._state.get("model"))
        return {
            "engine": engine,
            "engine_label": (
                llamacpp.engine_label(gguf, name)
                if engine == "llamacpp"
                else (f"PyTorch, 4-bit from {name}" if name else "PyTorch")
            ),
            "gguf": str(gguf) if gguf else None,
            "gguf_exists": bool(facts["gguf_exists"]),
            "gguf_stale": bool(facts["gguf_stale"]),
            "gguf_stale_line": facts["gguf_stale_line"],
            "gguf_size_label": facts.get("gguf_size_label"),
            "vram_used_mb": memory["used_mb"],
            "vram_total_mb": memory["total_mb"],
            "vram_used_source": memory.get("source"),
            "gguf_export": llamacpp.exporter.state(),
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            port = int(self._state.get("port") or DEFAULT_PORT)
        # The probes can wait for a port that never answers, so they run outside
        # the lock and never hold up a start or a stop.
        return self._state_for(port)

    # ---------------------------------------------------------------- start
    def _stop_locked(self) -> bool:
        """Stop the child tree. Returns True when something was running."""

        pid = self._state.get("pid")
        was_alive = self._alive() or self._pid_alive()
        if was_alive and pid:
            config.kill_tree(int(pid))
        process = self._process
        if process is not None:
            try:
                process.wait(timeout=10)
            except (subprocess.TimeoutExpired, OSError):
                pass
        self._process = None
        self._save(stopped_at=_utc_now(), pid=None, owner_pid=None)
        return was_alive

    def estimate_for(
        self,
        folder_key: str,
        limit: int | None = None,
        cache: str | None = None,
    ) -> dict[str, Any]:
        """The memory estimate for one model at one limit, computed here."""

        folder = _resolve(folder_key)
        if limit in (None, ""):
            chosen = int(self._state.get("context_limit") or estimate.DEFAULT_LIMIT)
        else:
            try:
                chosen = int(limit)
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400, detail="the context limit must be a number"
                ) from None
        store = estimate.cache_mode(cache or self._state.get("cache_dtype"))
        try:
            return estimate.estimate(folder, chosen, store)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    def set_engine(self, engine: str) -> dict[str, Any]:
        """Save the default engine. Not while a child is running."""

        value = str(engine or "").strip().lower()
        if value not in {"pytorch", "llamacpp"}:
            raise HTTPException(status_code=400, detail="engine must be pytorch or llamacpp")
        with self._lock:
            if self._alive() or self._pid_alive():
                raise HTTPException(
                    status_code=409,
                    detail="stop the running server before you change the engine",
                )
            self._save(engine=value)
        return self.status()

    def set_gguf(self, path: str) -> dict[str, Any]:
        """Point the engine at an existing GGUF.

        A public release runs on a machine with no second drive, so "E: or F:"
        cannot be the rule. The rule is: the GGUF folder listed on the Folders
        panel, or any folder that is not the system drive.
        """

        text = str(path or "").strip().strip('"')
        target = Path(text)
        if not text or target.suffix.lower() != ".gguf" or not target.is_file():
            raise HTTPException(status_code=400, detail="give an existing .gguf file")
        resolved = target.resolve()
        system = os.environ.get("SYSTEMDRIVE", "")
        try:
            in_home = resolved.is_relative_to(config.GGUF.resolve())
        except OSError:
            in_home = False
        if not in_home and system and resolved.drive.upper() == system.upper():
            raise HTTPException(
                status_code=400,
                detail=(
                    f"keep a GGUF off the system drive ({system}). Use the GGUF folder "
                    f"listed on the Folders panel: {config.GGUF}"
                ),
            )
        self._save(gguf=str(target))
        return self.status()

    def export_gguf(self) -> dict[str, Any]:
        """Start the one export job the page's button asks for."""

        if llamacpp.exporter.running():
            raise HTTPException(status_code=409, detail="an export is already running")
        folder = self._weights_folder()
        if folder is None:
            raise HTTPException(
                status_code=400,
                detail="pick the model on the Server page first, so the export knows what to convert",
            )
        dest = self._gguf_path() or llamacpp.default_gguf(_model_name(folder))
        if str(dest).upper().startswith("C:"):
            raise HTTPException(status_code=400, detail="the GGUF must live on E: or F:, never C:")
        return llamacpp.exporter.start(folder, dest)

    def start(
        self,
        folder_key: str,
        port: int,
        jspace: bool = False,
        context_limit: int | None = None,
        cache: str | None = None,
        engine: str | None = None,
    ) -> dict[str, Any]:
        chosen_engine = str(engine or self._engine()).strip().lower()
        if chosen_engine not in {"pytorch", "llamacpp"}:
            raise HTTPException(status_code=400, detail="engine must be pytorch or llamacpp")
        folder = _resolve(folder_key)
        try:
            port = int(port)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="port must be a number") from None
        # The limit is the page's choice. The ceiling is the model's window or
        # 256k, not what this card holds: a bigger card may serve the setting.
        top = estimate.max_limit(folder)
        if context_limit in (None, ""):
            limit = int(self._state.get("context_limit") or estimate.default_limit(folder))
        else:
            try:
                limit = int(context_limit)
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400, detail="the context limit must be a number"
                ) from None
        if limit < 1:
            raise HTTPException(status_code=400, detail="the context limit must be at least 1")
        if top and limit > top:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"the largest context limit offered for {folder.name} is "
                    f"{top:,} tokens, so {limit:,} is too many."
                ),
            )
        # The cache store, not the memory store below: two different things.
        cache_store = estimate.cache_mode(cache or self._state.get("cache_dtype"))
        if not PORT_RANGE[0] <= port <= PORT_RANGE[1]:
            raise HTTPException(
                status_code=400,
                detail=f"port must be between {PORT_RANGE[0]} and {PORT_RANGE[1]}",
            )
        store = config.PROJECT / "store" / "memory.sqlite3"
        if jspace and chosen_engine == "llamacpp":
            # llama.cpp has no lens to read: the page says so instead of failing.
            jspace = False
        if jspace and not store.is_file():
            # The server refuses this flag on its own; say it before stopping
            # the model that is running.
            raise HTTPException(
                status_code=409,
                detail=(
                    "J-Space needs the memory store, and store/memory.sqlite3 is "
                    "missing. Build the store first, or start without J-Space."
                ),
            )
        name = _model_name(folder)
        with self._lock:
            running = self._alive() or self._pid_alive()
            same = running and self._state.get("model") == name
            if same and int(self._state.get("port") or 0) == port:
                raise HTTPException(
                    status_code=409,
                    detail=f"{name} is already running on port {port}.",
                )
            stopped_previous = False
            if running:
                # The running child holds its own port, so it must go first;
                # check that the port is free only after it is gone.
                stopped_previous = self._stop_locked()
                deadline = time.time() + 10
                while time.time() < deadline and not _port_free(port):
                    time.sleep(0.2)
                if not _port_free(port):
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"the old server did not release port {port}. Stop it, then try again."
                        ),
                    )
            if not _port_free(port):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"port {port} is in use by another program. Pick another port, "
                        "or stop whatever is using it."
                    ),
                )
            if chosen_engine == "llamacpp":
                gguf = self._gguf_path()
                if not llamacpp.EXE.is_file():
                    raise HTTPException(
                        status_code=500,
                        detail=f"llama-server is missing at {llamacpp.EXE}",
                    )
                if gguf is None or not gguf.is_file():
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"no GGUF file for {name} at {gguf}. Export it on this "
                            "page first, or pick another GGUF."
                        ),
                    )
                command = llamacpp.command(gguf, port, limit)
                log_path = llamacpp.LOG_PATH
            else:
                command = [
                    sys.executable,
                    "-u",
                    "-m",
                    "bubba.serving",
                    "--model",
                    str(folder),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--max-model-len",
                    str(limit),
                ]
                command += ["--quantize", "auto"]
                if cache_store == "fp8":
                    command += ["--kv-cache", "fp8"]
                if store.is_file():
                    command += ["--memory-store", str(store.parent)]
                if jspace:
                    command.append("--jspace")
                log_path = LOG_PATH
            config.LOGS.mkdir(parents=True, exist_ok=True)
            handle = log_path.open("wb")
            try:
                log_path.write_bytes(b"")
                self._process = subprocess.Popen(
                    command,
                    cwd=str(config.PROJECT),
                    stdin=subprocess.DEVNULL,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    close_fds=True,
                )
            except OSError as exc:
                raise HTTPException(
                    status_code=500, detail=f"could not start the server: {exc}"
                ) from exc
            finally:
                handle.close()
            self._save(
                model=name,
                path=_relative(folder),
                port=port,
                pid=self._process.pid,
                owner_pid=os.getpid(),
                started_at=_utc_now(),
                stopped_at=None,
                command=" ".join(command),
                jspace=bool(jspace),
                context_limit=limit,
                cache_dtype=cache_store,
                engine=chosen_engine,
                gguf=str(self._gguf_path()) if self._gguf_path() else None,
                log=str(log_path.relative_to(config.ROOT)).replace("\\", "/"),
            )
        return {"status": self._state_for(port), "stopped_previous": stopped_previous}

    def stop(self) -> dict[str, Any]:
        with self._lock:
            stopped = self._stop_locked()
            port = int(self._state.get("port") or DEFAULT_PORT)
        return {"status": self._state_for(port), "stopped": stopped}

    def stop_if_owned(self) -> bool:
        """Stop the child at console shutdown only if this process started it.

        A second console (or the test suite) must not kill the model the first
        console is serving, so the Popen handle, not just the state file, has to
        say the child is ours.
        """

        if self._process is None:
            return False
        return bool(self.stop()["stopped"])

    # ------------------------------------------------------------------ log
    def log(self, lines: int = 60) -> dict[str, Any]:
        limit = max(1, min(int(lines), 400))
        text, _ = config.tail_text(LOG_PATH, limit=32768, tail=True)
        rows = [row for row in text.replace("\r\n", "\n").split("\n") if row.strip()]
        tail = rows[-limit:]
        return {
            "lines": tail,
            "text": "\n".join(tail),
            "path": str(LOG_PATH.relative_to(config.ROOT)).replace("\\", "/"),
            "truncated": len(rows) > len(tail),
            "running": self._alive() or self._pid_alive(),
        }

    # ------------------------------------------------------------- lifetime
    def cleanup_stale(self) -> None:
        """Kill the child a previous console left behind, if the pid is still ours."""

        pid = self._state.get("pid")
        if not pid:
            return
        owner = self._state.get("owner_pid")
        if owner and int(owner) != os.getpid() and config.pid_alive(int(owner)):
            # Another live console started this server; it is not stale. Leave
            # it, or the second console would kill the first one's model.
            return
        try:
            alive = config.pid_alive(int(pid)) and _pid_is_our_server(pid)
        except (TypeError, ValueError):
            alive = False
        if alive:
            config.kill_tree(int(pid))
        self._save(pid=None, owner_pid=None, stopped_at=_utc_now())


manager = ServingManager()


def ensure_state_dir() -> None:
    os.makedirs(config.DATA, exist_ok=True)
