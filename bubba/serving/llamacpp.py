"""The llama.cpp serving path: one ``llama-server`` behind one loopback URL.

The PyTorch engine loads the model into this Python process. This engine starts
``llama-server`` as a child, waits until its health answers, and forwards the
OpenAI calls the site already makes (``/v1/chat/completions`` and
``/v1/completions``) to it. llama-server keeps the chat template (``--jinja``),
the tool calls and the KV cache; this module keeps the flags, the health gate,
the single-instance rule and the exact command.

Why a child and a proxy: the site starts one process and talks to one port. The
flags (all layers on the card, 8-bit K and V, flash attention, one slot, the
prompt cache) are the ones this project measured, and they live in
``configs/serving-llamacpp.json``. Nothing about them is hard-coded here.

Only one llama-server may run: it owns the card. A second start is refused with
the pid and port of the one already running.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlparse

from ..log import get_logger
from .llama_lifecycle import ServerState, _FileLock, _KillOnCloseJob, _health_alive
from .memory import (
    MemoryReader,
    PreparedChat,
    answer_is_refusal,
    memory_is_off,
    memory_off_meta,
    prepare_chat,
    sourced_answer,
    strip_refusal_prefix,
)

LOG = get_logger("serving.llamacpp")

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT / "configs" / "serving-llamacpp.json"
RUNTIME = PROJECT / ".cache" / "llamacpp"
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
# A normal 32,768-token Q4_K_M run peaked at 2,148 MiB total on 2026-12-12;
# the full 54-test group peaked at 2,188 MiB (690 MiB desktop, 1,498 MiB
# model). The 3060 is shared with the desktop, so require the higher measured
# peak plus a 500 MiB margin in free memory; do not refuse a run just because
# the desktop uses a few hundred MiB.
REQUIRED_FREE_MIB = 2688
# Headers that belong to one hop, never to both.
HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


class LlamaCppError(RuntimeError):
    """The llama.cpp path cannot do what was asked."""


class AlreadyRunning(LlamaCppError):
    """A llama-server already owns the card."""


class ContextRefused(ValueError):
    """The context is outside what this build supports."""


class StartupFailed(LlamaCppError):
    """llama-server exited or did not answer /health in time."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _expand(value: str | os.PathLike[str]) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (PROJECT / path).resolve()


def free_port(host: str = "127.0.0.1") -> int:
    """One free loopback port, chosen and released."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


@dataclass(frozen=True)
class LlamaCppConfig:
    """The engine's flags, read from JSON, with the paths it needs.

    Rebuild it with :meth:`load`; the frozen fields are what the command line
    and the health call show.
    """

    exe: Path
    gguf: Path
    alias: str = "bubba"
    model_name: str = "Bubba 1.7B"
    context: int = 8192
    min_context: int = 4096
    max_context: int = 262144
    warn_above: int = 32768
    n_gpu_layers: int = 999
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    flash_attn: str = "on"
    slots: int = 1
    cache_idle_slots: bool = True
    jinja: bool = True
    chat_template_file: Path | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    tool_call_parser: str | None = None
    seed: int = 42
    extra_args: tuple[str, ...] = ()
    host: str = "127.0.0.1"
    port: int = 8090
    startup_timeout_s: float = 900.0
    request_timeout_s: float = 3600.0
    memory_root: Path | None = None
    memory_limit: int = 5
    memory_chars: int = 3000
    memory_project: str = "default"

    def __post_init__(self) -> None:
        if self.host not in LOOPBACK:
            raise ValueError(
                f"llama-server must bind loopback, not {self.host!r}: this server has no login"
            )
        if not self.exe.is_file():
            raise ValueError(f"llama-server is not at {self.exe}")
        if not self.gguf.is_file():
            raise ValueError(f"the GGUF is not at {self.gguf}")
        if self.chat_template_file is not None and not self.chat_template_file.is_file():
            raise ValueError(f"the chat template is not at {self.chat_template_file}")
        if not 0 < self.min_context <= self.max_context:
            raise ValueError("min_context must be positive and no larger than max_context")
        if not self.min_context <= self.context <= self.max_context:
            raise ValueError(
                f"context {self.context} is outside {self.min_context}..{self.max_context}"
            )
        if self.slots < 1:
            raise ValueError("slots must be at least 1")
        if self.flash_attn not in {"on", "off", "auto"}:
            raise ValueError("flash_attn must be on, off or auto")
        if self.memory_limit < 1:
            raise ValueError("memory_limit must be at least 1")
        if self.memory_chars < 500:
            raise ValueError("memory_chars must be at least 500")
        if self.memory_root is not None:
            object.__setattr__(
                self, "memory_root", Path(self.memory_root).expanduser().resolve()
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LlamaCppConfig:
        def path(key: str) -> Path | None:
            value = data.get(key)
            return _expand(value) if value else None

        tool = data.get("tool_call_parser")
        return cls(
            exe=_expand(data.get("exe") or ""),
            gguf=_expand(data.get("gguf") or ""),
            alias=str(data.get("alias") or "bubba"),
            model_name=str(data.get("model_name") or "Bubba 1.7B"),
            context=int(data.get("context") or 8192),
            min_context=int(data.get("min_context") or 4096),
            max_context=int(data.get("max_context") or 262144),
            warn_above=int(data.get("warn_above") or 32768),
            n_gpu_layers=int(data.get("n_gpu_layers") or 999),
            cache_type_k=str(data.get("cache_type_k") or "q8_0"),
            cache_type_v=str(data.get("cache_type_v") or "q8_0"),
            flash_attn=str(data.get("flash_attn") or "on").lower(),
            slots=int(data.get("slots") or 1),
            cache_idle_slots=bool(data.get("cache_idle_slots", True)),
            jinja=bool(data.get("jinja", True)),
            chat_template_file=path("chat_template_file"),
            chat_template_kwargs=dict(data.get("chat_template_kwargs") or {}) or None,
            tool_call_parser=str(tool) if tool else None,
            seed=int(data.get("seed") or 42),
            extra_args=tuple(str(item) for item in data.get("extra_args") or ()),
            host=str(data.get("host") or "127.0.0.1"),
            port=int(data.get("port") or 8090),
            startup_timeout_s=float(data.get("startup_timeout_s") or 900.0),
            request_timeout_s=float(data.get("request_timeout_s") or 3600.0),
            memory_root=path("memory_root"),
            memory_limit=int(data.get("memory_limit") or 5),
            memory_chars=int(data.get("memory_chars") or 3000),
            memory_project=str(data.get("memory_project") or "default"),
        )

    @classmethod
    def load(cls, path: str | Path | None = None, *, gguf: str | Path | None = None):
        """Read the config file; ``gguf`` overrides the file's own path."""

        source = Path(path) if path else DEFAULT_CONFIG
        if not source.is_file():
            raise FileNotFoundError(
                f"no llama.cpp engine config at {source}; copy configs/serving-llamacpp.json "
                "and set exe and gguf"
            )
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            # Config data, not a programming mistake: the CLI catches ValueError.
            raise ValueError(f"{source} must hold a JSON object")  # noqa: TRY004
        if gguf is not None:
            data["gguf"] = str(gguf)
        return cls.from_dict(data)

    def check_context(self, context: int) -> list[str]:
        """Refuse outside the supported range; warn, never block, inside it."""

        context = int(context)
        if context < self.min_context:
            raise ContextRefused(
                f"llama.cpp needs at least {self.min_context:,} tokens of context; "
                f"{context:,} was asked. Use {self.min_context:,} or more."
            )
        if context > self.max_context:
            raise ContextRefused(
                f"llama.cpp supports at most {self.max_context:,} tokens of context; "
                f"{context:,} was asked. Use {self.max_context:,} or less."
            )
        if context > self.warn_above:
            return [
                (
                    f"{context:,} tokens is a long context. The prompt is read slowly and the "
                    "cache takes more than a gigabyte of video memory. It is allowed; watch the speed."
                )
            ]
        return []

    def _supports(self, flag: str) -> bool:
        """True when this llama-server build knows the flag (checked once)."""

        try:
            result = subprocess.run(
                [str(self.exe), "--help"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except OSError:
            return False
        return flag in (result.stdout or "") + (result.stderr or "")

    def command(self, context: int, *, port: int) -> list[str]:
        """The exact argv this engine runs, with no hidden flag."""

        self.check_context(context)
        args = [
            str(self.exe),
            "-m",
            str(self.gguf),
            "--alias",
            self.alias,
            "-ngl",
            str(int(self.n_gpu_layers)),
            "-c",
            str(int(context)),
            "-ctk",
            self.cache_type_k,
            "-ctv",
            self.cache_type_v,
            "-fa",
            self.flash_attn,
            "-np",
            str(int(self.slots)),
            "--host",
            self.host,
            "--port",
            str(int(port)),
            "--seed",
            str(int(self.seed)),
        ]
        if self.cache_idle_slots:
            args.append("--cache-idle-slots")
        if self.jinja:
            args.append("--jinja")
        if self.chat_template_file is not None:
            args += ["--chat-template-file", str(self.chat_template_file)]
        if self.chat_template_kwargs:
            args += [
                "--chat-template-kwargs",
                json.dumps(self.chat_template_kwargs, separators=(",", ":")),
            ]
        if self.tool_call_parser:
            # b13132 parses tool calls from the Jinja template and has no such
            # flag. A build that has it gets the configured parser; a build that
            # does not would exit on an unknown argument, so the flag is skipped
            # and the fact is logged.
            if self._supports("--tool-call-parser"):
                args += ["--tool-call-parser", self.tool_call_parser]
            else:
                LOG.info(
                    "this llama-server has no --tool-call-parser; the Jinja template "
                    "(%s) parses tool calls itself",
                    self.alias,
                )
        args += list(self.extra_args)
        return args


class LlamaServer:
    """One llama-server child, its health gate and its state file."""

    def __init__(self, config: LlamaCppConfig, context: int, *, port: int = 0) -> None:
        self.config = config
        self.context = int(context)
        self.requested_port = int(port)
        self.port = 0
        self.command: list[str] = []
        self.process: subprocess.Popen[bytes] | None = None
        self._job = _KillOnCloseJob()
        self.started_at: str | None = None
        self.load_seconds: float | None = None
        self._lock: _FileLock | None = None
        self._log = None
        self.store = ServerState(RUNTIME)

    # Compatibility for the older measurement harness, which reads these
    # names. The store is the one owner of the paths.
    @property
    def state_path(self) -> Path:
        return self.store.path

    @property
    def lock_path(self) -> Path:
        return self.store.lock_path

    @property
    def log_path(self) -> Path:
        return self.store.log_path

    # -- state --------------------------------------------------------------

    @staticmethod
    def current() -> dict[str, Any] | None:
        """The state file of a running (or crashed) server, if one exists."""

        return ServerState(RUNTIME).current()

    def state(self) -> dict[str, Any]:
        return {
            "engine": "llamacpp",
            "pid": None if self.process is None else self.process.pid,
            "port": self.port,
            "context": self.context,
            "gguf": str(self.config.gguf),
            "alias": self.config.alias,
            "command": list(self.command),
            "command_line": " ".join(self.command),
            "started_at": self.started_at,
            "load_seconds": self.load_seconds,
            "slots": self.config.slots,
            "cache_type_k": self.config.cache_type_k,
            "cache_type_v": self.config.cache_type_v,
            "flash_attn": self.config.flash_attn,
            "log": str(self.store.log_path),
        }

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    # -- start and stop -----------------------------------------------------

    def _write_state(self) -> None:
        self.store.write(self.state())

    def _tail(self, lines: int = 25) -> str:
        return self.store.tail(lines)

    def start(self) -> dict[str, Any]:
        """Start the child and wait for /health. Raises on any refusal."""

        if self.is_running():
            raise AlreadyRunning(
                f"this backend already started llama-server (pid {self.process.pid}); "
                "stop it before a second start"
            )
        RUNTIME.mkdir(parents=True, exist_ok=True)
        self._lock = _FileLock(self.store.lock_path)
        if not self._lock.acquire():
            other = self.current() or {}
            raise AlreadyRunning(
                "llama-server is already running"
                f" (pid {other.get('pid')}, port {other.get('port')}). Only one model fits "
                "the card, so a second start is refused. Stop that server first."
            )
        previous = self.current() or {}
        if previous and _health_alive(self.config.host, previous.get("port")):
            # The parent died without stopping its child. The lock is free, but
            # the model is still on the card: refuse instead of starting a second.
            self._lock.release()
            self._lock = None
            raise AlreadyRunning(
                f"a llama-server from an earlier run is still up (pid {previous.get('pid')}, "
                f"port {previous.get('port')}). Only one model fits the card; stop it with "
                f"`taskkill /PID {previous.get('pid')}` and start again."
            )
        if previous:
            self.store.clear()
        try:
            self.port = self.requested_port or free_port(self.config.host)
            self.command = self.config.command(self.context, port=self.port)
            self.started_at = _now()
            self._log = open(self.store.log_path, "ab")  # noqa: SIM115 - the child writes here
            header = f"\n# {self.started_at} command: {' '.join(self.command)}\n"
            self._log.write(header.encode("utf-8"))
            self._log.flush()
            env = dict(os.environ)
            temp = RUNTIME / "tmp"
            temp.mkdir(parents=True, exist_ok=True)
            # Nothing may land on the C: drive: the child's temp goes to E:.
            env["TMP"] = str(temp)
            env["TEMP"] = str(temp)
            env["TMPDIR"] = str(temp)
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            started = time.perf_counter()
            self.process = subprocess.Popen(
                self.command,
                cwd=str(RUNTIME),
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=flags,
            )
            # A hard-killed parent must not leave this child on the card. The
            # job handle lives in this process; Windows closes it on exit.
            self._job.assign(self.process.pid)
            deadline = time.time() + float(self.config.startup_timeout_s)
            while time.time() < deadline:
                if self.process.poll() is not None:
                    raise StartupFailed(
                        f"llama-server exited with {self.process.returncode} before it was "
                        f"ready. Log tail:\n{self._tail()}"
                    )
                try:
                    with urllib.request.urlopen(
                        f"http://{self.config.host}:{self.port}/health", timeout=2.0
                    ) as reply:
                        body = json.loads(reply.read().decode("utf-8"))
                    if body.get("status") == "ok":
                        self.load_seconds = round(time.perf_counter() - started, 3)
                        self._write_state()
                        LOG.info(
                            "llama-server ready on port %s in %.2fs (context %s): %s",
                            self.port,
                            self.load_seconds,
                            self.context,
                            " ".join(self.command),
                        )
                        return self.state()
                except (urllib.error.URLError, OSError, ValueError):
                    pass
                time.sleep(0.5)
            raise StartupFailed(
                f"llama-server did not answer /health within "
                f"{float(self.config.startup_timeout_s):.0f}s. Log tail:\n{self._tail()}"
            )
        except BaseException:
            self._cleanup()
            raise

    def _cleanup(self) -> None:
        process, self.process = self.process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        self._job.close()
        log, self._log = self._log, None
        if log is not None:
            log.close()
        lock, self._lock = self._lock, None
        if lock is not None:
            lock.release()
        self.store.clear()

    def stop(self) -> None:
        """Stop the child and drop the lock. Safe to call twice."""

        if self.process is None:
            return
        LOG.info("stopping llama-server pid %s", self.process.pid)
        self._cleanup()

    def health(self) -> dict[str, Any]:
        """The child's own /health, or a plain refusal when it is down."""

        if self.port == 0:
            return {"status": "down", "reason": "not started"}
        try:
            with urllib.request.urlopen(
                f"http://{self.config.host}:{self.port}/health", timeout=5.0
            ) as reply:
                return json.loads(reply.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return {"status": "down", "reason": f"{type(exc).__name__}: {exc}"}


def _pid_alive(pid: int) -> bool:
    result = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return str(pid) in result.stdout and "No tasks" not in result.stdout


def card_busy() -> tuple[bool, str]:
    """Whether another model or a training run is using the card.

    A second model must never be stacked, even when its process is not named
    ``llama-server.exe``. The card-wide used figure catches another owner's
    trainer, which has no state file and no serving pid.
    """

    pids: list[int] = []
    state = LlamaServer.current() or {}
    try:
        state_pid = int(state.get("pid") or 0)
    except (TypeError, ValueError):
        state_pid = 0
    if state_pid and _pid_alive(state_pid):
        pids.append(state_pid)
    result = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    for row in result.stdout.splitlines():
        cells = [cell.strip().strip('"') for cell in row.split('","')]
        if cells and cells[0].strip('"') == "llama-server.exe" and len(cells) > 1:
            try:
                pid = int(cells[1])
            except ValueError:
                continue
            if pid not in pids:
                pids.append(pid)
    if pids:
        return True, "llama-server on the card: pid " + ", ".join(str(pid) for pid in pids)
    try:
        memory = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        total_mb, used_mb = (
            int(part.strip())
            for part in memory.stdout.strip().splitlines()[0].split(",")
        )
        free_mb = total_mb - used_mb
    except (OSError, ValueError, IndexError):
        # No readable card figure: let the engine try rather than skip every
        # real test on a driver that cannot report memory here.
        return False, ""
    if free_mb < REQUIRED_FREE_MIB:
        return True, (
            f"GPU has {free_mb} MiB free of {total_mb} MiB; a serving run needs "
            f"{REQUIRED_FREE_MIB} MiB free. Wait for the other run to stop."
        )
    return False, ""


class LlamaCppProxy(ThreadingHTTPServer):
    """The site's one URL: our /health, and llama-server for everything else."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        manager: LlamaServer,
        memory: MemoryReader | None = None,
    ) -> None:
        self.manager = manager
        self.memory = memory
        super().__init__(address, _ProxyHandler)


class _ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> LlamaCppProxy:
        return self.server  # type: ignore[return-value]

    def log_message(self, format: str, *args: Any) -> None:
        LOG.debug("%s", format % args)

    def do_GET(self) -> None:
        self._route()

    def do_POST(self) -> None:
        self._route()

    def do_DELETE(self) -> None:
        self._route()

    def _route(self) -> None:
        path = urlparse(self.path).path
        if path == "/health":
            self._health()
            return
        if path == "/":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "engine": "llamacpp",
                    "chat": f"{self._base()}/v1/chat/completions",
                },
            )
            return
        self._forward()

    def _base(self) -> str:
        host = self.app.manager.config.host
        return f"http://{host}:{self.app.server_address[1]}"

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _health(self) -> None:
        manager = self.app.manager
        upstream = manager.health()
        state = manager.state()
        memory = self.app.memory
        payload = {
            "status": "ok" if upstream.get("status") == "ok" else "down",
            "engine": "llamacpp",
            "model": manager.config.alias,
            "model_name": manager.config.model_name,
            "max_model_len": manager.context,
            "default_max_len": manager.context,
            "default_max_tokens": 1024,
            "chat": True,
            "memory": memory is not None,
            "memory_root": str(memory.root) if memory is not None else None,
            "memory_db": str(memory.db_path) if memory is not None else None,
            "memory_available": memory.check() if memory is not None else False,
            "memory_reason": (
                memory.reason
                if memory is not None
                else "no memory root is configured"
            ),
            "training": False,
            "weights_written": False,
            "device": "cuda",
            "command": " ".join(manager.command),
            "result": state,
            "upstream": upstream,
        }
        self._send_json(200 if payload["status"] == "ok" else 503, payload)

    def _forward(self) -> None:
        manager = self.app.manager
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        body = self.rfile.read(length) if length else None
        memory_meta: PreparedChat | None = None
        memory_off = False
        if (
            self.command == "POST"
            and urlparse(self.path).path == "/v1/chat/completions"
            and body
        ):
            try:
                request_payload = json.loads(body)
            except (UnicodeDecodeError, json.JSONDecodeError):
                request_payload = None
            if isinstance(request_payload, dict) and memory_is_off(request_payload):
                # The turn asked for no memory. Keep the body unchanged and mark
                # the answer unsourced; this path is a diagnostic, not a route.
                memory_off = True
            elif self.app.memory is not None:
                memory_meta, body = self._with_memory(body)
        headers = {
            key: value
            for key, value in self.headers.items()
            if key.lower() not in HOP_HEADERS
        }
        headers["Host"] = f"{manager.config.host}:{manager.port}"
        self.connection.settimeout(float(manager.config.request_timeout_s))
        upstream = http.client.HTTPConnection(
            manager.config.host,
            manager.port,
            timeout=float(manager.config.request_timeout_s),
        )
        try:
            upstream.request(self.command, self.path, body=body, headers=headers)
            reply = upstream.getresponse()
            content_type = reply.getheader("Content-Type") or "application/json"
            if "text/event-stream" not in content_type:
                data = reply.read()
                marker: dict[str, object] | None = None
                if memory_meta is not None:
                    data, computed = self._annotate_with_meta(data, memory_meta)
                    marker = self._response_marker(computed, memory_meta)
                elif memory_off:
                    data = self._annotate_unsourced(data)
                    marker = memory_off_meta()
                self.send_response(reply.status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                if marker is not None:
                    self.send_header(
                        "X-Bubba-Memory",
                        json.dumps(marker, ensure_ascii=True),
                    )
                self.end_headers()
                self.wfile.write(data)
                self.close_connection = True
                return
            stream_data: bytes | None = None
            stream_meta: dict[str, object] | None = None
            if memory_meta is not None:
                stream_data = self._annotate_stream(reply.read(), memory_meta)
                stream_meta = memory_meta.header_meta()
                stream_answer = self._stream_answer(stream_data)
                stream_meta["sourced"] = sourced_answer(
                    stream_answer, memory_meta.block.records
                )
                stream_meta["refused"] = answer_is_refusal(stream_answer)
            elif memory_off:
                stream_meta = memory_off_meta()
            self.send_response(reply.status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("Connection", "close")
            if stream_meta is not None:
                self.send_header(
                    "X-Bubba-Memory",
                    json.dumps(stream_meta, ensure_ascii=True),
                )
            self.end_headers()
            self.close_connection = True
            if stream_data is not None:
                self.wfile.write(stream_data)
                self.wfile.flush()
            else:
                while True:
                    chunk = reply.read(64 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            LOG.info("the client left before the answer finished")
        except (OSError, http.client.HTTPException) as exc:
            LOG.warning("llama-server call failed: %s", exc)
            try:
                self._send_json(
                    503,
                    {
                        "error": {
                            "message": f"llama-server is not answering: {type(exc).__name__}: {exc}",
                            "type": "backend_error",
                        }
                    },
                )
            except OSError:
                pass
        finally:
            upstream.close()

    def _with_memory(self, body: bytes) -> tuple[PreparedChat | None, bytes]:
        """Rewrite a chat body with the memory block; leave any other body alone."""

        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, body
        if not isinstance(payload, dict):
            return None, body
        prepared = prepare_chat(self.app.memory, payload)
        if prepared is None:
            return None, body
        payload["messages"] = prepared.messages
        return prepared, json.dumps(payload, ensure_ascii=False).encode("utf-8")

    @staticmethod
    def _response_marker(
        memory: dict[str, Any] | None, prepared: PreparedChat
    ) -> dict[str, object]:
        """The compact marker for a finished answer, with its computed result."""

        marker: dict[str, object] = dict(prepared.header_meta())
        if isinstance(memory, dict):
            marker["sourced"] = memory.get("sourced")
            marker["refused"] = memory.get("refused")
        return marker

    @staticmethod
    def _annotate_with_meta(
        data: bytes, prepared: PreparedChat
    ) -> tuple[bytes, dict[str, Any] | None]:
        """Add the result object and return the metadata already computed."""

        try:
            payload = json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return data, None
        if not isinstance(payload, dict):
            return data, None
        raw_answer = ""
        choices = payload.get("choices") or []
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            raw_answer = str(message.get("content") or "")
        answer = strip_refusal_prefix(raw_answer, prepared.block.records)
        if answer != raw_answer and choices and isinstance(choices[0], dict):
            choices[0].setdefault("message", {})["content"] = answer
        memory = prepared.meta(answer)
        payload["bubba_memory"] = memory
        return json.dumps(payload, ensure_ascii=False).encode("utf-8"), memory

    @staticmethod
    def _annotate(data: bytes, prepared: PreparedChat) -> bytes:
        """Add the result object to a finished chat answer."""

        return _ProxyHandler._annotate_with_meta(data, prepared)[0]

    @staticmethod
    def _annotate_unsourced(data: bytes) -> bytes:
        """Mark a finished answer as unsourced when memory is off.

        The result object is present with no records, so a client cannot read
        the absence of ``bubba_memory`` as a memory-grounded answer.
        """

        try:
            payload = json.loads(data)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return data
        if not isinstance(payload, dict):
            return data
        payload["bubba_memory"] = memory_off_meta()
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")

    @staticmethod
    def _annotate_stream(data: bytes, prepared: PreparedChat) -> bytes:
        """Strip a leading refusal from a buffered SSE answer.

        The stream is held until the model finishes so the whole answer can be
        checked once. The first content frame carries the stripped answer and
        the later content frames are empty; tool calls, finish frames and the
        end marker keep their shape. A memory stream therefore loses live
        token display, but it cannot show the refusal prefix.
        """

        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return data
        lines = text.splitlines(keepends=True)
        content_lines: list[int] = []
        pieces: list[str] = []
        for index, line in enumerate(lines):
            if not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw in ("", "[DONE]"):
                continue
            try:
                chunk = json.loads(raw)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue
            delta = choices[0].get("delta") or {}
            content = delta.get("content")
            if isinstance(content, str) and content:
                content_lines.append(index)
                pieces.append(content)
        raw_answer = "".join(pieces)
        answer = strip_refusal_prefix(raw_answer, prepared.block.records)
        if answer == raw_answer or not content_lines:
            return data
        first = True
        for index in content_lines:
            line = lines[index]
            ending = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            chunk = json.loads(line[6:].strip())
            delta = chunk["choices"][0].setdefault("delta", {})
            delta["content"] = answer if first else ""
            first = False
            lines[index] = "data: " + json.dumps(chunk, ensure_ascii=False) + ending
        return "".join(lines).encode("utf-8")

    @staticmethod
    def _stream_answer(data: bytes) -> str:
        """The content text in a buffered SSE answer."""

        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return ""
        pieces: list[str] = []
        for line in text.splitlines():
            if not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw in ("", "[DONE]"):
                continue
            try:
                chunk = json.loads(raw)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                continue
            content = (choices[0].get("delta") or {}).get("content")
            if isinstance(content, str) and content:
                pieces.append(content)
        return "".join(pieces)


class LlamaCppApp:
    """The manager plus its proxy: what ``python -m bubba.serving`` runs."""

    def __init__(self, config: LlamaCppConfig, context: int, *, port: int | None = None) -> None:
        self.config = config
        self.context = int(context)
        self.manager = LlamaServer(config, self.context)
        self.port = int(config.port if port is None else port)
        self.memory = (
            MemoryReader(
                config.memory_root,
                limit=config.memory_limit,
                max_chars=config.memory_chars,
                project_id=config.memory_project,
            )
            if config.memory_root is not None
            else None
        )
        self.proxy: LlamaCppProxy | None = None
        self._serving = False

    @property
    def base_url(self) -> str:
        return f"http://{self.config.host}:{self.port}"

    def start(self) -> dict[str, Any]:
        state = self.manager.start()
        try:
            self.proxy = LlamaCppProxy(
                (self.config.host, self.port), self.manager, memory=self.memory
            )
        except OSError as exc:
            # The model is already on the card. Stop it before the port error
            # leaves, or a busy proxy port keeps the only card busy.
            self.manager.stop()
            raise StartupFailed(
                f"the proxy port {self.port} is not free ({exc}). The model was stopped; "
                "pick another --port."
            ) from exc
        self.port = int(self.proxy.server_address[1])
        state["public_port"] = self.port
        state["base_url"] = self.base_url
        return state

    def serve_forever(self) -> None:
        if self.proxy is None:
            raise LlamaCppError("start the app before serve_forever")
        self._serving = True
        try:
            self.proxy.serve_forever()
        finally:
            self._serving = False

    def stop(self) -> None:
        proxy, self.proxy = self.proxy, None
        if proxy is not None:
            # shutdown() waits for a serve loop; with no loop it would wait forever.
            if self._serving:
                proxy.shutdown()
            proxy.server_close()
        self._serving = False
        self.manager.stop()
        if self.memory is not None:
            self.memory.close()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


def wait_for_proxy(url: str, timeout: float = 30.0) -> dict[str, Any]:
    """Poll a running app's /health; used by the tests and the measurement."""

    deadline = time.time() + timeout
    last: Exception | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2.0) as reply:
                return json.loads(reply.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last = exc
            time.sleep(0.2)
    raise StartupFailed(f"the proxy at {url} did not answer /health: {last}")
