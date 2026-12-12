"""A small stdlib HTTP server around an inference backend.

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/completions
  POST /v1/chat/completions

The request is rejected with a structured 413 when it exceeds the configured
model window. No path silently truncates a prompt, trains, updates weights or
writes to the checkpoint directory.

Chat is rendered by one renderer, ``bubba.tokenizer.render_chat``: a Bubba
export gets our deterministic string, and a vendor export (Qwen) gets its own
chat template and its own end token.
Memory is opt-in: with ``--memory-store`` the server builds a ``MemoryFabric``
and a ``CognitionRuntime`` once, and a chat request with ``use_memory: true``
inserts the rendered evidence pack into the prompt. ``remember: true`` writes
the turn back to memory after generation. Without the flag the server behaves
exactly as a plain completion server.
"""

from __future__ import annotations

import json
import os
import queue
import select
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from ..log import get_logger, new_request_id, set_request_id
from ..tokenizer import ChatTemplateError, chat_stop_strings_for, render_chat
from ..tool_calls import openai_tool_calls, parse_tool_calls
from . import names
from .backend import ServingBackend
from .safe_gen import RepeatLoop
from .stream import SSE_DONE, CancelToken, StreamEvent, sse_frame

LOG = get_logger("serving")

# The inference server has no authentication (AI-12 / FS-12, accepted by the
# owner for local single-user use). Binding anywhere but loopback would expose
# generation, the memory store and the evidence packs to the network, so a
# non-loopback bind is refused unless the owner opts in explicitly.
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
ALLOW_REMOTE_ENV = "BUBBA_SERVING_ALLOW_REMOTE"

# OpenAI accepts at most four stop strings, and each one is scanned on every
# token. More than this is a client mistake, not a cheaper answer.
MAX_STOP_STRINGS = 4

# A client that stops reading for this long is gone; the slot must come back.
STREAM_WRITE_TIMEOUT_S = 10.0

# The evidence a chat answer reports back: enough to audit the answer, small
# enough that the last streamed frame stays small.
MAX_EVIDENCE_ITEMS = 24


class RemoteBindRefused(ValueError):
    """A non-loopback bind was requested without the explicit unsafe opt-in."""


def allow_remote_bind() -> bool:
    return os.environ.get(ALLOW_REMOTE_ENV) == "1"


def assert_loopback(host: str) -> None:
    """Refuse a non-loopback bind unless ``BUBBA_SERVING_ALLOW_REMOTE=1``."""

    value = str(host).strip().lower()
    if value in LOOPBACK_HOSTS or allow_remote_bind():
        return
    raise RemoteBindRefused(
        f"refusing to bind {host!r}: the inference server has no authentication and "
        "runs on loopback only. Set "
        f"{ALLOW_REMOTE_ENV}=1 only if you accept that anyone who can reach the "
        "port can use the model and read the memory store."
    )


class QueueTimeout(RuntimeError):
    """No generation slot became free within the configured wait."""


@dataclass(frozen=True)
class ServingConfig:
    model_id: str
    model_path: str
    max_model_len: int = 262144
    default_max_len: int = 32768
    default_max_tokens: int = names.DEFAULT_MAX_TOKENS
    model_folder: str = ""
    model_name: str = ""
    host: str = "127.0.0.1"
    port: int = 8000
    max_concurrency: int = 1
    queue_timeout_s: float = 30.0
    jspace: bool = False

    def __post_init__(self) -> None:
        # The page shows the display name; a caller that passes none still gets one.
        if not self.model_name:
            object.__setattr__(
                self, "model_name", names.display_name(self.model_folder) or self.model_id
            )
        if self.max_model_len < 1:
            raise ValueError("max_model_len must be positive")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if self.queue_timeout_s <= 0:
            raise ValueError("queue_timeout_s must be positive")
        if not 0 < self.default_max_len <= self.max_model_len:
            raise ValueError("default_max_len must be within max_model_len")
        if self.default_max_tokens < 1:
            raise ValueError("default_max_tokens must be positive")


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _evidence_items(pack: Any) -> list[dict[str, Any]]:
    """The retrieved items, in a size a console can show. Never raises."""

    items: list[dict[str, Any]] = []
    for item in list(getattr(pack, "items", []))[:MAX_EVIDENCE_ITEMS]:
        to_dict = getattr(item, "to_dict", None)
        if callable(to_dict):
            try:
                items.append(to_dict())
            except Exception:  # noqa: BLE001 - a report field must not fail the answer
                continue
    return items


def kv_cache_status(backend: Any) -> dict[str, Any]:
    """What ``/health`` says about the cache: on or off, and why."""

    support = getattr(backend, "cache_support", None)
    reason = getattr(backend, "cache_note", None) or getattr(support, "reason", None)
    if not reason:
        reason = "this backend does not report a KV cache."
    store = getattr(backend, "kv_cache", "bf16")
    if store == "fp8" and reason:
        # The method is exact; the store is not. Say both.
        reason = (
            reason.rstrip(".")
            + ". The fp8 store rounds K and V to 8 bits, so the cache is not exact."
        )
    return {
        "enabled": bool(getattr(backend, "kv_cache_enabled", False)),
        "reason": reason,
        # bf16 (full width) or fp8 (half the bytes, lossy): the page shows it.
        "store": store,
    }


class _Handler(BaseHTTPRequestHandler):
    server_version = "BubbaServing/1.0"
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> BubbaHTTPServer:
        return self.server  # type: ignore[return-value]

    def _start_request(self) -> None:
        """Adopt or generate a request id and start the duration clock."""

        self.request_id = set_request_id(self.headers.get("X-Request-Id") or new_request_id())
        self._started = time.perf_counter()
        self._status = 200

    def _send(self, status: int, payload: Any) -> None:
        body = _json_bytes(payload)
        self._status = status
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.send_header("X-Request-Id", self.request_id)
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            # The client left before the answer: nothing to report to it.
            LOG.info(
                "request client gone method=%s path=%s status=%d",
                self.command,
                urlparse(self.path).path,
                status,
            )
            return
        LOG.info(
            "request method=%s path=%s status=%d duration_ms=%.1f",
            self.command,
            urlparse(self.path).path,
            status,
            (time.perf_counter() - self._started) * 1000.0,
        )

    def _error(
        self,
        status: int,
        error_type: str,
        message: str,
        *,
        code: str | None = None,
        **extra: Any,
    ) -> None:
        error = {"message": message, "type": error_type}
        if code is not None:
            error["code"] = code
        error.update(extra)
        self._send(status, {"error": error})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        LOG.debug("%s", format % args)

    # -- request helpers ----------------------------------------------------

    def _read_json(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            self._error(400, "invalid_request_error", "request body is required")
            return None
        if length > 8 * 1024 * 1024:
            self._error(
                413, "invalid_request_error", "request body is too large", code="body_too_large"
            )
            return None
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._error(400, "invalid_request_error", f"invalid JSON: {exc}")
            return None
        if not isinstance(payload, dict):
            self._error(400, "invalid_request_error", "request body must be a JSON object")
            return None
        return payload

    def _check_model(self, payload: dict[str, Any]) -> bool:
        config = self.app.config
        model = payload.get("model")
        folder = config.model_folder or config.model_id
        if not names.accepts(model, folder) and str(model) not in {
            config.model_id,
            config.model_name,
        }:
            self._error(404, "not_found_error", f"model {model!r} is not served")
            return False
        return True

    def _read_sampling(self, payload: dict[str, Any]) -> tuple[int, float, float] | None:
        config = self.app.config
        try:
            max_tokens = int(payload.get("max_tokens", config.default_max_tokens))
        except (TypeError, ValueError):
            self._error(
                400, "invalid_request_error", "max_tokens must be an integer", param="max_tokens"
            )
            return None
        if max_tokens < 1:
            self._error(
                400, "invalid_request_error", "max_tokens must be at least 1", param="max_tokens"
            )
            return None
        # The ceiling is the model's real window, not a made-up "default window".
        # A request that asks for more answer than the window holds is a clean 400.
        if max_tokens > config.max_model_len:
            self._error(
                400,
                "invalid_request_error",
                f"max_tokens ({max_tokens}) is larger than the model window "
                f"({config.max_model_len} tokens of prompt plus answer)",
                code="max_tokens_exceeded",
                param="max_tokens",
                limit=config.max_model_len,
            )
            return None
        try:
            temperature = float(payload.get("temperature", 0.0))
            top_p = float(payload.get("top_p", 1.0))
        except (TypeError, ValueError):
            self._error(400, "invalid_request_error", "temperature/top_p must be numeric")
            return None
        if temperature < 0 or not 0 < top_p <= 1:
            self._error(400, "invalid_request_error", "temperature must be >= 0 and top_p in (0,1]")
            return None
        return max_tokens, temperature, top_p

    def _check_window(self, prompt_tokens: int, max_tokens: int) -> bool:
        config = self.app.config
        if prompt_tokens > config.max_model_len:
            self._error(
                413,
                "context_length_exceeded",
                f"prompt has {prompt_tokens} tokens; the exact limit is {config.max_model_len}",
                code="context_length_exceeded",
                limit=config.max_model_len,
                prompt_tokens=prompt_tokens,
            )
            return False
        if prompt_tokens + max_tokens > config.max_model_len:
            self._error(
                413,
                "context_length_exceeded",
                (
                    f"prompt ({prompt_tokens}) plus max_tokens ({max_tokens}) exceeds "
                    f"the exact limit of {config.max_model_len}"
                ),
                code="context_length_exceeded",
                limit=config.max_model_len,
                prompt_tokens=prompt_tokens,
                requested_max_tokens=max_tokens,
            )
            return False
        return True

    def _count(self, text: str) -> int | None:
        try:
            return int(self.app.backend.count_tokens(text))
        except Exception as exc:  # noqa: BLE001
            LOG.exception("token counting failed")
            self._error(500, "backend_error", f"token counting failed: {exc}")
            return None

    def _stream_requested(self, payload: dict[str, Any]) -> bool | None:
        """``stream`` must be a real boolean; anything else is a 400."""

        stream = payload.get("stream", False)
        if stream is None:
            return False
        if not isinstance(stream, bool):
            self._error(
                400, "invalid_request_error", "stream must be true or false", param="stream"
            )
            return None
        return stream

    def _read_stop(self, payload: dict[str, Any]) -> list[str] | None:
        """OpenAI ``stop``: one string or a list of strings.

        Both routes pass the result to the backend, so the streamed answer and
        the blocking answer stop at the same place.
        """

        stop = payload.get("stop")
        if stop is None:
            return []
        if isinstance(stop, str):
            return [stop] if stop else []
        if isinstance(stop, list) and all(isinstance(item, str) for item in stop):
            cleaned = [item for item in stop if item]
            if len(cleaned) > MAX_STOP_STRINGS:
                self._error(
                    400,
                    "invalid_request_error",
                    f"stop holds at most {MAX_STOP_STRINGS} strings",
                    param="stop",
                )
                return None
            return cleaned
        self._error(
            400,
            "invalid_request_error",
            "stop must be a string or a list of strings",
            param="stop",
        )
        return None

    def _read_include_usage(self, payload: dict[str, Any]) -> bool | None:
        """OpenAI ``stream_options.include_usage``."""

        options = payload.get("stream_options")
        if options is None:
            return False
        if not isinstance(options, dict):
            self._error(
                400,
                "invalid_request_error",
                "stream_options must be an object",
                param="stream_options",
            )
            return None
        return bool(options.get("include_usage", False))

    # -- routes -------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        self._start_request()
        path = urlparse(self.path).path
        config = self.app.config
        if path == "/health":
            self._send(
                200,
                {
                    "status": "ok",
                    "model": config.model_id,
                    "model_name": config.model_name,
                    "max_model_len": config.max_model_len,
                    "default_max_len": config.default_max_len,
                    "default_max_tokens": config.default_max_tokens,
                    "max_output_tokens": config.max_model_len,
                    "chat": True,
                    "memory": self.app.runtime is not None,
                    "jspace": config.jspace,
                    "max_concurrency": config.max_concurrency,
                    "kv_cache": kv_cache_status(self.app.backend),
                    # What is doing the work, and how much of it is on the card.
                    # A page must never have to guess this from the speed.
                    "device": getattr(getattr(self.app.backend, "device", None), "type", None),
                    "device_name": getattr(self.app.backend, "device_name", None),
                    "quantized": bool(getattr(self.app.backend, "quantized", False)),
                    "vram_allocated_gb": round(
                        int(getattr(self.app.backend, "vram_allocated_bytes", 0) or 0) / 1e9, 2
                    ),
                    "cpu_weights_gb": round(
                        int(getattr(self.app.backend, "cpu_bytes", 0) or 0) / 1e9, 2
                    ),
                    "rope_scaling": getattr(self.app.backend, "rope_scaling", None),
                    "trained_window": getattr(self.app.backend, "trained_window", None),
                    "training": False,
                    "weights_written": False,
                },
            )
            return
        if path == "/v1/models":
            self._send(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": config.model_id,
                            "object": "model",
                            "owned_by": "bubba",
                            "name": config.model_name,
                            "display_name": config.model_name,
                            "aliases": names.aliases_for(config.model_folder or config.model_id)
                            or [config.model_id],
                            "max_model_len": config.max_model_len,
                            "context_length": config.max_model_len,
                            "default_max_tokens": config.default_max_tokens,
                            "max_output_tokens": config.max_model_len,
                        }
                    ],
                },
            )
            return
        self._error(404, "not_found_error", f"unknown route {path}", code="route_not_found")

    def do_POST(self) -> None:  # noqa: N802
        self._start_request()
        path = urlparse(self.path).path
        if path == "/v1/completions":
            self._completion()
            return
        if path == "/v1/chat/completions":
            self._chat()
            return
        self._error(404, "not_found_error", f"unknown route {path}", code="route_not_found")

    def _completion(self) -> None:
        payload = self._read_json()
        if payload is None:
            return
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt:
            self._error(
                400, "invalid_request_error", "prompt must be a non-empty string", param="prompt"
            )
            return
        if not self._check_model(payload):
            return
        sampling = self._read_sampling(payload)
        if sampling is None:
            return
        max_tokens, temperature, top_p = sampling
        prompt_tokens = self._count(prompt)
        if prompt_tokens is None:
            return
        if not self._check_window(prompt_tokens, max_tokens):
            return
        stream = self._stream_requested(payload)
        if stream is None:
            return
        stop = self._read_stop(payload)
        if stop is None:
            return
        include_usage = self._read_include_usage(payload)
        if include_usage is None:
            return
        if stream:
            self._stream(
                prompt=prompt,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop or None,
                chat=False,
                include_usage=include_usage,
            )
            return
        started = time.perf_counter()
        try:
            result, queued_ms = self.app.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop or None,
            )
        except QueueTimeout as exc:
            self._error(503, "overloaded_error", str(exc), code="queue_timeout")
            return
        except ValueError as exc:
            self._error(400, "invalid_request_error", str(exc))
            return
        except RepeatLoop as exc:
            # One repeated token is the base's cache defect, not a short
            # answer: it must not leave this server looking like a success.
            LOG.error("degenerate answer: %s", exc)
            self._error(500, "backend_error", str(exc), code="degenerate_answer")
            return
        except Exception as exc:  # noqa: BLE001
            LOG.exception("generation failed")
            self._error(500, "backend_error", f"{type(exc).__name__}: {exc}")
            return
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._send(
            200,
            {
                "id": f"cmpl_{int(time.time() * 1000)}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": self.app.config.model_id,
                "choices": [
                    {
                        "text": result.text,
                        "index": 0,
                        "finish_reason": result.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "total_tokens": result.prompt_tokens + result.completion_tokens,
                },
                "timings": {
                    "prefill_ms": result.prefill_ms,
                    "decode_ms": result.decode_ms,
                    "total_ms": round(elapsed_ms, 3),
                    "peak_memory_bytes": result.peak_memory_bytes,
                },
                "serving": {
                    "max_model_len": self.app.config.max_model_len,
                    "use_cache": False,
                    "training": False,
                    "weights_written": False,
                    "request_id": self.request_id,
                    "max_concurrency": self.app.config.max_concurrency,
                    "queued_ms": round(queued_ms, 3),
                },
            },
        )

    def _chat_evidence(
        self, query: str, session_id: str | None, capacity: int
    ) -> tuple[str | None, dict[str, Any]]:
        """The evidence block for one capacity, and the counters the console reads.

        The caller holds the runtime lock: the memory layer is one SQLite
        connection and this server answers requests on several threads.
        """

        pack = self.app.runtime.evidence_pack(
            query, session_id=session_id, max_evidence_tokens=int(capacity)
        )
        # XL-05: the workspace is the second half of the context. Its render is
        # appended only when it cannot break the evidence fence (its quotes come
        # from the pack, which is defused).
        workspace = getattr(self.app.runtime, "last_workspace", None)
        rendered_workspace = ""
        if workspace is not None:
            try:
                rendered_workspace = workspace.render() or ""
            except Exception:  # noqa: BLE001 - the pack is enough
                LOG.exception("workspace render failed")
        if pack is None:
            return None, {"used": False, "pack_id": None, "items": 0, "tokens": 0, "evidence": []}
        evidence = pack.prompt_block()
        if rendered_workspace and "<end_evidence>" not in rendered_workspace:
            # The workspace goes inside the one fence, not after it: the chat
            # template accepts a block that ends with the closing fence only.
            closing = "<end_evidence>"
            if evidence.endswith(closing):
                evidence = f"{evidence[: -len(closing)]}\n{rendered_workspace}\n{closing}"
            else:
                evidence = f"{evidence}\n\n{rendered_workspace}"
        memory_meta = {
            "used": True,
            "pack_id": pack.id,
            "items": len(pack.items),
            "tokens": pack.tokens,
            "budget": pack.budget,
            # Non-standard extras, next to the counters: a console can show what
            # was retrieved instead of only counting it. OpenAI fields untouched.
            "confidence": round(float(getattr(pack, "confidence", 0.0) or 0.0), 6),
            "evidence": _evidence_items(pack),
        }
        return evidence, memory_meta

    def _chat(self) -> None:
        payload = self._read_json()
        if payload is None:
            return
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            self._error(
                400, "invalid_request_error", "messages must be a non-empty list", param="messages"
            )
            return
        for message in messages:
            if not isinstance(message, dict):
                self._error(
                    400,
                    "invalid_request_error",
                    "every message must be an object",
                    param="messages",
                )
                return
            content = message.get("content")
            if isinstance(content, str):
                continue
            # An assistant turn that only asks for a tool has no text of its own.
            if content is None and message.get("role") == "assistant" and message.get("tool_calls"):
                continue
            self._error(
                400,
                "invalid_request_error",
                "every message needs a string 'content'",
                param="messages",
            )
            return
        tools = payload.get("tools")
        if tools is not None and not isinstance(tools, list):
            self._error(400, "invalid_request_error", "tools must be a list", param="tools")
            return
        if not self._check_model(payload):
            return
        sampling = self._read_sampling(payload)
        if sampling is None:
            return
        max_tokens, temperature, top_p = sampling
        use_memory = bool(payload.get("use_memory", False))
        remember = bool(payload.get("remember", False))
        session_id = payload.get("session_id")
        if session_id is not None and not isinstance(session_id, str):
            self._error(
                400, "invalid_request_error", "session_id must be a string", param="session_id"
            )
            return
        query = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                query = str(message["content"])
                break
        if not query:
            self._error(400, "invalid_request_error", "messages need a user turn", param="messages")
            return

        evidence: str | None = None
        memory_meta: dict[str, Any] | None = None
        # One renderer per tokenizer: a vendor model uses its own chat template
        # and its own end token; a Bubba export keeps our deterministic string.
        tokenizer = getattr(self.app.backend, "tokenizer", None)
        limit = int(self.app.config.max_model_len)
        if use_memory:
            if self.app.runtime is None:
                self._error(
                    400,
                    "invalid_request_error",
                    "memory is not configured; start the server with --memory-store",
                    code="memory_unavailable",
                    param="use_memory",
                )
                return
            # The pack has to fit the model's own window beside the answer, and
            # the pack's own token count is an estimate. So: build it, count the
            # rendered prompt with the model's tokenizer, and build it smaller
            # while it does not fit. A 4096-token model gets a smaller pack, not
            # a refused prompt.
            capacity = max(512, limit - int(max_tokens) - 512)
            while True:
                try:
                    # One store connection, one thread at a time: the memory
                    # layer opens SQLite once, requests arrive on other threads.
                    with self.app.runtime_lock:
                        evidence, memory_meta = self._chat_evidence(query, session_id, capacity)
                except Exception as exc:  # noqa: BLE001
                    self._error(500, "memory_error", f"{type(exc).__name__}: {exc}")
                    return
                try:
                    rendered = render_chat(
                        tokenizer,
                        messages,
                        add_generation_prompt=True,
                        evidence=evidence,
                        tools=tools,
                    )
                except ChatTemplateError as exc:
                    self._error(400, "invalid_request_error", str(exc), param="messages")
                    return
                prompt_tokens = self._count(rendered)
                if prompt_tokens is None:
                    return
                if prompt_tokens + int(max_tokens) <= limit or capacity <= 256:
                    break
                if evidence is None:
                    break
                capacity = max(256, int(capacity * 0.45))
        else:
            try:
                rendered = render_chat(
                    tokenizer, messages, add_generation_prompt=True, evidence=None, tools=tools
                )
            except ChatTemplateError as exc:
                self._error(400, "invalid_request_error", str(exc), param="messages")
                return
            prompt_tokens = self._count(rendered)
            if prompt_tokens is None:
                return
        if not self._check_window(prompt_tokens, max_tokens):
            return
        stream = self._stream_requested(payload)
        if stream is None:
            return
        stop = self._read_stop(payload)
        if stop is None:
            return
        include_usage = self._read_include_usage(payload)
        if include_usage is None:
            return
        stops = chat_stop_strings_for(tokenizer) + stop
        if stream:
            self._stream(
                prompt=rendered,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stops,
                chat=True,
                include_usage=include_usage,
                on_finished=lambda text: self._after_turn(
                    text,
                    rendered=rendered,
                    query=query,
                    session_id=session_id,
                    remember=remember,
                    memory_meta=memory_meta,
                    jspace=self.app.config.jspace and self.app.runtime is not None,
                ),
            )
            return
        started = time.perf_counter()
        try:
            result, queued_ms = self.app.generate(
                rendered,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stops,
            )
        except QueueTimeout as exc:
            self._error(503, "overloaded_error", str(exc), code="queue_timeout")
            return
        except ValueError as exc:
            self._error(400, "invalid_request_error", str(exc))
            return
        except RepeatLoop as exc:
            # One repeated token is the base's cache defect, not a short
            # answer: it must not leave this server looking like a success.
            LOG.error("degenerate answer: %s", exc)
            self._error(500, "backend_error", str(exc), code="degenerate_answer")
            return
        except Exception as exc:  # noqa: BLE001
            LOG.exception("generation failed")
            self._error(500, "backend_error", f"{type(exc).__name__}: {exc}")
            return
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        # A tool call is text in the answer. The parser turns it into the
        # OpenAI shape, so a client that asked with ``tools`` gets calls back.
        parsed = parse_tool_calls(result.text)
        message: dict[str, Any] = {"role": "assistant", "content": result.text}
        finish_reason = result.finish_reason
        if parsed.called:
            message["tool_calls"] = openai_tool_calls(parsed.calls)
            message["content"] = parsed.text or None
            finish_reason = "tool_calls"
        response: dict[str, Any] = {
            "id": f"chatcmpl_{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.app.config.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.prompt_tokens + result.completion_tokens,
            },
            "timings": {
                "prefill_ms": result.prefill_ms,
                "decode_ms": result.decode_ms,
                "total_ms": round(elapsed_ms, 3),
                "peak_memory_bytes": result.peak_memory_bytes,
            },
            "serving": {
                "max_model_len": self.app.config.max_model_len,
                "use_cache": False,
                "training": False,
                "weights_written": False,
                "memory": self.app.runtime is not None,
                "request_id": self.request_id,
                "max_concurrency": self.app.config.max_concurrency,
                "queued_ms": round(queued_ms, 3),
            },
        }
        # Remember and J-space run after the answer in both paths, so the
        # blocking JSON and the last streamed chunk report the same facts.
        response.update(
            self._after_turn(
                result.text,
                rendered=rendered,
                query=query,
                session_id=session_id,
                remember=remember,
                memory_meta=memory_meta,
                jspace=self.app.config.jspace and self.app.runtime is not None,
            )
        )
        self._send(200, response)

    # -- after the answer ---------------------------------------------------

    def _after_turn(
        self,
        text: str,
        *,
        rendered: str,
        query: str,
        session_id: str | None,
        remember: bool,
        memory_meta: dict[str, Any] | None,
        jspace: bool,
    ) -> dict[str, Any]:
        """Write the turn back and capture J-space, exactly as the JSON path does."""

        extra: dict[str, Any] = {}
        if remember:
            if self.app.runtime is None or getattr(self.app.runtime, "fabric", None) is None:
                if memory_meta is None:
                    memory_meta = {"used": False, "pack_id": None, "items": 0, "tokens": 0}
                memory_meta["remembered"] = False
                memory_meta["remember_error"] = "memory is not configured"
            else:
                try:
                    with self.app.runtime_lock:
                        outcome = self.app.runtime.remember_turn(
                            f"User: {query}\nAssistant: {text}",
                            session_id=session_id,
                        )
                    if memory_meta is None:
                        memory_meta = {"used": False, "pack_id": None, "items": 0, "tokens": 0}
                    memory_meta["remembered"] = True
                    memory_meta["record_id"] = (outcome or {}).get("record_id")
                except Exception as exc:  # noqa: BLE001
                    if memory_meta is None:
                        memory_meta = {"used": False, "pack_id": None, "items": 0, "tokens": 0}
                    memory_meta["remembered"] = False
                    memory_meta["remember_error"] = f"{type(exc).__name__}: {exc}"
        if memory_meta is not None:
            extra["memory"] = memory_meta
        if jspace:
            capture = getattr(self.app.runtime, "capture_jspace", None)
            if capture is not None:
                try:
                    with self.app.runtime_lock:
                        extra["jspace"] = capture(
                            rendered,
                            model=getattr(self.app.backend, "model", None),
                            tokenizer=getattr(self.app.backend, "tokenizer", None),
                        )
                except Exception as exc:  # noqa: BLE001
                    LOG.exception("jspace capture failed")
                    extra["jspace"] = {"error": f"{type(exc).__name__}: {exc}"}
        return extra

    # -- streaming ----------------------------------------------------------

    def _write_stream(self, payload: dict[str, Any]) -> None:
        self.wfile.write(sse_frame(payload))
        self.wfile.flush()

    def _client_gone(self) -> bool:
        """True when the client closed the socket while the model was decoding.

        The request body is already read and the response says ``Connection:
        close``, so a readable socket here is an end-of-file, not a new request.
        """

        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if not readable:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True

    def _stream(
        self,
        *,
        prompt: str,
        prompt_tokens: int,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop: list[str] | None,
        chat: bool,
        include_usage: bool,
        on_finished: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        """Send the answer as Server-Sent Events in the OpenAI shape.

        Generation runs in a worker thread that holds the one model slot and
        pushes :class:`StreamEvent` values into a queue; this loop only writes
        frames. A client that disconnects sets the cancel token, so the worker
        stops at the next decode step and returns the slot.
        """

        config = self.app.config
        waited = time.perf_counter()
        # One model, one slot: a second stream waits for its turn. When the wait
        # is over the answer is a JSON 429, not a half-open event stream.
        if not self.app.acquire_slot(timeout=config.queue_timeout_s):
            self._error(
                429,
                "rate_limit_error",
                (
                    "the model is busy and no generation slot was free within "
                    f"{config.queue_timeout_s:.0f}s; try again"
                ),
                code="queue_timeout",
                param=None,
                max_concurrency=config.max_concurrency,
            )
            return
        queued_ms = (time.perf_counter() - waited) * 1000.0

        events: queue.Queue[StreamEvent | None] = queue.Queue()
        cancel = CancelToken()
        failure: list[BaseException] = []
        finished: dict[str, Any] = {}
        started = time.perf_counter()

        identifier = f"{'chatcmpl' if chat else 'cmpl'}_{int(time.time() * 1000)}"
        created = int(time.time())
        chunk_object = "chat.completion.chunk" if chat else "text_completion"

        def work() -> None:
            pieces: list[str] = []
            try:
                stream_fn = getattr(self.app.backend, "generate_stream", None)
                if stream_fn is None:
                    # A backend without streaming still answers: one piece.
                    result = self.app.backend.generate(
                        prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        stop=stop,
                    )
                    pieces.append(result.text)
                    if result.text:
                        events.put(StreamEvent(kind="text", text=result.text))
                    if on_finished is not None:
                        finished.update(on_finished(result.text))
                    events.put(
                        StreamEvent(
                            kind="end",
                            finish_reason=result.finish_reason,
                            prompt_tokens=result.prompt_tokens,
                            completion_tokens=result.completion_tokens,
                            prefill_ms=result.prefill_ms,
                            decode_ms=result.decode_ms,
                            peak_memory_bytes=result.peak_memory_bytes,
                        )
                    )
                else:
                    for event in stream_fn(
                        prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        stop=stop,
                        cancel=cancel,
                    ):
                        if event.kind == "text":
                            pieces.append(event.text)
                        elif event.kind == "end" and on_finished is not None:
                            # Runs before the last frame, so the stream can say
                            # whether the turn reached the memory store.
                            finished.update(on_finished("".join(pieces)))
                        events.put(event)
            except BaseException as exc:  # noqa: BLE001 - reported in-stream
                failure.append(exc)
            finally:
                events.put(None)
                self.app.release_slot()

        try:
            # A reader that stops draining the socket must not hold the slot.
            self.connection.settimeout(STREAM_WRITE_TIMEOUT_S)
            self._status = 200
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Request-Id", self.request_id)
            self.end_headers()
            self.close_connection = True
        except OSError:
            # Nobody is listening: do not start work, do not keep the slot.
            self.app.release_slot()
            LOG.info("stream client left before the first frame")
            return

        worker = threading.Thread(target=work, name=f"stream-{self.request_id}", daemon=True)
        try:
            worker.start()
        except RuntimeError as exc:  # no thread to run the model
            self.app.release_slot()
            LOG.exception("could not start the stream worker")
            try:
                self._write_stream(
                    {"error": {"message": f"{type(exc).__name__}: {exc}", "type": "backend_error"}}
                )
                self.wfile.write(SSE_DONE)
                self.wfile.flush()
            except OSError:
                pass
            return

        seen_prompt_tokens = prompt_tokens
        seen_prefill_ms = 0.0
        end_event: StreamEvent | None = None
        disconnected = False
        try:
            if chat:
                self._write_stream(
                    {
                        "id": identifier,
                        "object": chunk_object,
                        "created": created,
                        "model": config.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": ""},
                                "logprobs": None,
                                "finish_reason": None,
                            }
                        ],
                    }
                )
            while True:
                try:
                    event = events.get(timeout=0.5)
                except queue.Empty:
                    if self._client_gone():
                        cancel.cancel()
                        disconnected = True
                        break
                    continue
                # Checked on every token, not only when the queue is empty: a
                # steady decode never leaves a gap, and a client that already
                # left must not keep the model busy for the whole answer.
                if self._client_gone():
                    cancel.cancel()
                    disconnected = True
                    break
                if event is None:
                    break
                if event.kind == "start":
                    seen_prompt_tokens = event.prompt_tokens or prompt_tokens
                    seen_prefill_ms = event.prefill_ms
                    continue
                if event.kind == "text":
                    choice: dict[str, Any] = {"index": 0}
                    if chat:
                        choice["delta"] = {"content": event.text}
                    else:
                        choice["text"] = event.text
                    choice["logprobs"] = None
                    choice["finish_reason"] = None
                    self._write_stream(
                        {
                            "id": identifier,
                            "object": chunk_object,
                            "created": created,
                            "model": config.model_id,
                            "choices": [choice],
                        }
                    )
                    continue
                if event.kind == "end":
                    end_event = event
                    break
        except (BrokenPipeError, ConnectionResetError):
            cancel.cancel()
            disconnected = True
        except OSError:
            cancel.cancel()
            disconnected = True
        finally:
            if end_event is None:
                # Leaving early must not leave a decode running: the worker
                # checks the token before its next step and frees the slot.
                cancel.cancel()
            worker.join(timeout=30.0)
            while True:
                try:
                    leftover = events.get_nowait()
                except queue.Empty:
                    break
                if isinstance(leftover, StreamEvent) and leftover.kind == "end":
                    end_event = leftover

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        total_ms = round(elapsed_ms, 3)
        if disconnected:
            LOG.info(
                "stream client disconnected request_id=%s generated=%s",
                self.request_id,
                None if end_event is None else end_event.completion_tokens,
            )
            return
        if failure:
            exc = failure[0]
            LOG.exception("generation failed", exc_info=exc)
            try:
                self._write_stream(
                    {
                        "error": {
                            "message": f"{type(exc).__name__}: {exc}",
                            "type": "backend_error",
                            **({"code": "degenerate_answer"} if isinstance(exc, RepeatLoop) else {}),
                        }
                    }
                )
                self.wfile.write(SSE_DONE)
                self.wfile.flush()
            except OSError:
                pass
            self._log_stream(400 if isinstance(exc, ValueError) else 500, total_ms)
            return

        finish_reason = "stop" if end_event is None else end_event.finish_reason
        if finish_reason == "cancelled":
            # OpenAI has no "cancelled": the turn ended, it just did not finish.
            finish_reason = "stop"
        completion_tokens = 0 if end_event is None else end_event.completion_tokens
        used_prompt_tokens = seen_prompt_tokens
        final_choice: dict[str, Any] = {"index": 0}
        if chat:
            final_choice["delta"] = {}
        else:
            # Legacy completions keep the same shape streaming or not.
            final_choice["text"] = ""
        final_choice["logprobs"] = None
        final_choice["finish_reason"] = finish_reason
        final: dict[str, Any] = {
            "id": identifier,
            "object": chunk_object,
            "created": created,
            "model": config.model_id,
            "choices": [final_choice],
            "timings": {
                "prefill_ms": seen_prefill_ms,
                "decode_ms": 0.0 if end_event is None else end_event.decode_ms,
                "total_ms": total_ms,
                "peak_memory_bytes": None if end_event is None else end_event.peak_memory_bytes,
            },
            "serving": {
                "max_model_len": config.max_model_len,
                "use_cache": False,
                "training": False,
                "weights_written": False,
                "request_id": self.request_id,
                "max_concurrency": config.max_concurrency,
                "queued_ms": round(queued_ms, 3),
                "stream": True,
            },
        }
        if chat:
            final["serving"]["memory"] = self.app.runtime is not None
        final.update(finished)
        usage = {
            "prompt_tokens": used_prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": used_prompt_tokens + completion_tokens,
        }
        try:
            self._write_stream(final)
            if include_usage:
                self._write_stream(
                    {
                        "id": identifier,
                        "object": chunk_object,
                        "created": created,
                        "model": config.model_id,
                        "choices": [],
                        "usage": usage,
                    }
                )
            self.wfile.write(SSE_DONE)
            self.wfile.flush()
        except OSError:
            self._log_stream(499, total_ms)
            return
        self._log_stream(200, total_ms)

    def _log_stream(self, status: int, total_ms: float) -> None:
        LOG.info(
            "request method=%s path=%s status=%d duration_ms=%.1f stream=true",
            self.command,
            urlparse(self.path).path,
            status,
            total_ms,
        )

    def do_HEAD(self) -> None:  # noqa: N802
        self._start_request()
        self._send(
            405, {"error": {"message": "HEAD is not supported", "type": "method_not_allowed"}}
        )


class BubbaHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        config: ServingConfig,
        backend: ServingBackend,
        runtime: Any | None = None,
    ) -> None:
        self.config = config
        self.backend = backend
        self.runtime = runtime
        # One model, one set of weights: concurrent requests queue on these
        # slots instead of entering the model at the same time. The default of
        # one slot is honest for a single-GPU checkpoint with no KV cache.
        self._slots = threading.BoundedSemaphore(config.max_concurrency)
        # The memory layer holds one SQLite connection; every runtime call
        # takes this lock, so two request threads never share it at once.
        self.runtime_lock = threading.Lock()
        super().__init__(address, _Handler)

    def acquire_slot(self, *, timeout: float | None = None) -> bool:
        """Take one generation slot; False when the wait is over."""

        wait = self.config.queue_timeout_s if timeout is None else timeout
        return bool(self._slots.acquire(timeout=wait))

    def release_slot(self) -> None:
        """Return one generation slot to the pool."""

        self._slots.release()

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> tuple[Any, float]:
        """Run one generation inside a slot; return the result and the queue wait."""

        waited = time.perf_counter()
        if not self._slots.acquire(timeout=self.config.queue_timeout_s):
            raise QueueTimeout(f"no generation slot free within {self.config.queue_timeout_s:.0f}s")
        try:
            queued_ms = (time.perf_counter() - waited) * 1000.0
            result = self.backend.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=stop,
            )
        finally:
            self._slots.release()
        return result, queued_ms


def create_server(
    config: ServingConfig,
    backend: ServingBackend,
    *,
    address: tuple[str, int] | None = None,
    runtime: Any | None = None,
) -> BubbaHTTPServer:
    if config.max_model_len != getattr(backend, "max_model_len", config.max_model_len):
        raise ValueError(
            f"backend max_model_len {backend.max_model_len} != config {config.max_model_len}"
        )
    assert_loopback(config.host)
    if address is not None:
        assert_loopback(address[0])
    return BubbaHTTPServer(address or (config.host, config.port), config, backend, runtime)


def serve_forever(server: BubbaHTTPServer) -> None:
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
