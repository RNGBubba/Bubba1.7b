"""The site's one link to the serving owner's tool loop.

The loop itself is ``bubba.serving.tool_loop``.  This module only chooses the
folder, runs that loop, and turns its trail into page events.  It never repeats
the request, run and append steps.

The folder is the one place the tools may read.  It is a setting, so the page
shows it and can change it.  A missing folder refuses with its own path in the
message, never a silent empty result.
"""

from __future__ import annotations

import json
import queue
import socket
import sys
import threading
from pathlib import Path
from typing import Any, Iterator

from . import config
from .site_store import SiteError, settings, update_settings

PROJECT = config.PROJECT
DEFAULT_FOLDER = "toolbox"
TOOL_NAMES = ("list_files", "read_file")
_MAX_ROUNDS = 4
_IMPORT_LOCK = threading.Lock()
_IMPORTED: dict[str, Any] | None = None


def _loop_module() -> dict[str, Any]:
    """Import the serving owner's loop, once, from the project root."""

    global _IMPORTED
    if _IMPORTED is not None:
        return _IMPORTED
    with _IMPORT_LOCK:
        if _IMPORTED is not None:
            return _IMPORTED
        root = str(PROJECT)
        if root not in sys.path:
            sys.path.insert(0, root)
        from bubba.serving.tool_loop import (
            ToolBox,
            ToolLoop,
            ToolLoopError,
            ToolLoopExhausted,
        )

        _IMPORTED = {
            "ToolBox": ToolBox,
            "ToolLoop": ToolLoop,
            "ToolLoopError": ToolLoopError,
            "ToolLoopExhausted": ToolLoopExhausted,
        }
        return _IMPORTED


class _Stopped(Exception):
    """The page asked this stream to end before the loop finished."""


class _Upstream:
    """The open response, so a stop can close the model connection from outside."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._connection: Any = None
        self._reply: Any = None
        self._closed = False

    def set(self, connection: Any, reply: Any) -> None:
        with self._lock:
            self._connection = connection
            self._reply = reply
            if self._closed:
                self._close_locked()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._close_locked()

    def _close_locked(self) -> None:
        reply, connection = self._reply, self._connection
        self._reply = None
        self._connection = None
        # shutdown wakes a read blocked in the loop; close alone can leave the
        # model generating until the read returns on Windows.  http.client puts
        # the socket on the connection; a response may keep its own file view.
        socks = []
        sock = getattr(connection, "sock", None)
        if sock is not None:
            socks.append(sock)
        raw = getattr(getattr(reply, "fp", None), "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None and sock not in socks:
            socks.append(sock)
        for sock in socks:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        for item in (reply, connection):
            if item is None:
                continue
            try:
                item.close()
            except Exception:  # noqa: BLE001 - a close that fails is already closed
                pass


class _TeeReply:
    """A reply that yields the same bytes, copies text deltas, and can stop."""

    def __init__(
        self,
        reply: Any,
        emit: Any,
        stop: threading.Event | None = None,
        upstream: _Upstream | None = None,
        on_memory: Any = None,
    ) -> None:
        self._reply = reply
        self._emit = emit
        self._stop = stop
        self._upstream = upstream
        self._on_memory = on_memory
        self._memory_sent = False

    def _announce_memory(self) -> None:
        """Give the caller serving's marker before the first token is read."""

        if self._memory_sent:
            return
        self._memory_sent = True
        if self._on_memory is None:
            return
        try:
            raw = self._reply.getheader("X-Bubba-Memory")
        except Exception:  # noqa: BLE001 - a missing header is not a stream failure
            return
        if not raw:
            return
        try:
            value = json.loads(raw)
        except ValueError:
            return
        if isinstance(value, dict):
            self._on_memory(value)

    @property
    def status(self) -> int:
        return int(self._reply.status)

    def getheader(self, *args: Any, **kwargs: Any) -> Any:
        return self._reply.getheader(*args, **kwargs)

    def read(self, *args: Any, **kwargs: Any) -> bytes:
        self._announce_memory()
        return bytes(self._reply.read(*args, **kwargs))

    def getheaders(self) -> Any:
        return self._reply.getheaders()

    def close(self) -> None:
        if self._upstream is not None:
            self._upstream.close()
        else:
            try:
                self._reply.close()
            except Exception:  # noqa: BLE001 - already closed
                pass

    def _check_stop(self) -> None:
        if self._stop is not None and self._stop.is_set():
            self.close()
            raise _Stopped()

    def __iter__(self) -> Iterator[bytes]:
        self._announce_memory()
        self._check_stop()
        for raw in self._reply:
            self._check_stop()
            try:
                self._scan(raw)
            except (UnicodeDecodeError, ValueError, TypeError, KeyError, IndexError):
                pass
            yield raw

    def _scan(self, raw: bytes) -> None:
        self._check_stop()
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data: "):
            return
        data = line[6:]
        if data == "[DONE]":
            return
        chunk = json.loads(data)
        choice = (chunk.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}
        piece = delta.get("content")
        if piece:
            self._emit(str(piece))


def _tee_loop(
    base_url: str,
    folder: Path,
    *,
    max_tokens: int,
    temperature: float,
    emit: Any,
    stop: threading.Event | None = None,
    upstream: _Upstream | None = None,
    on_memory: Any = None,
    project_id: str = "default",
) -> Any:
    """The serving owner's loop with a passive tee on the answer stream."""

    module = _loop_module()
    loop_class = module["ToolLoop"]
    box_class = module["ToolBox"]
    stop = stop or threading.Event()
    upstream = upstream or _Upstream()

    class TeeLoop(loop_class):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:
            super().__init__(
                base_url,
                box_class(folder),
                max_rounds=_MAX_ROUNDS,
                max_tokens=int(max_tokens),
                temperature=float(temperature),
            )

        def _open(self, payload: dict[str, Any]) -> tuple[Any, Any]:
            payload["project_id"] = project_id
            connection, reply = super()._open(payload)
            upstream.set(connection, reply)
            return connection, _TeeReply(reply, emit, stop, upstream, on_memory)

    return TeeLoop()


def _refuse_c_drive(path: Path) -> None:
    """The one folder rule that also guards the generic settings route."""

    if path.drive.upper().startswith("C:"):
        raise SiteError(
            400,
            "c_drive",
            "The site keeps its tool folder off the C: drive. Choose a folder on E: or F:.",
            field="folder",
            action="Type a folder on E: or F: and save it again.",
        )


def folder() -> Path:
    """The tool folder, resolved from the persisted setting."""

    chat = settings().get("chat") or {}
    raw = str(chat.get("tool_folder") or DEFAULT_FOLDER).strip()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (PROJECT / path).resolve()
    _refuse_c_drive(path)
    return path


def _enabled() -> bool:
    return bool((settings().get("chat") or {}).get("tools"))


def steps(run: Any) -> list[dict[str, Any]]:
    """The loop's trail as plain JSON for the page and the chat record."""

    return [
        {
            "round": int(step.round),
            "call_id": str(step.call_id),
            "name": str(step.name),
            "arguments": dict(step.arguments),
            "output": str(step.output),
        }
        for step in run.steps
    ]


def state(server: dict[str, Any] | None = None) -> dict[str, Any]:
    """What the page shows and what the switch may do."""

    engine = str((server or {}).get("engine") or "") or None
    running = bool((server or {}).get("running"))
    path = folder()
    exists = path.is_dir()
    requested = _enabled()
    if engine == "pytorch":
        note = "Tools are off for the PyTorch engine. Switch to llama.cpp to use them."
        enabled = False
    elif not exists:
        note = f"The tool folder {path} is missing. Tools stay off until it exists."
        enabled = False
    elif not requested:
        note = "Tools are off. Turn them on to let the model read this folder."
        enabled = False
    elif not running:
        note = "Tools are ready. Start a llama.cpp server on Serve to use them."
        enabled = True
    else:
        note = "Tools are on. The model may read only this folder."
        enabled = True
    return {
        "enabled": enabled,
        "requested": requested,
        "engine": engine,
        "proved": True,
        "folder": str(path),
        "folder_exists": exists,
        "tools": list(TOOL_NAMES),
        "note": note,
    }


def save(payload: dict[str, Any], server: dict[str, Any] | None = None) -> dict[str, Any]:
    """Save the switch or the folder, and refuse a bad value with its reason."""

    engine = str((server or {}).get("engine") or "")
    update: dict[str, Any] = {}
    if "enabled" in payload and bool(payload.get("enabled")):
        if engine == "pytorch":
            raise SiteError(
                409,
                "tools_off",
                "Tools are off for the PyTorch engine. Switch to llama.cpp to use them.",
                field="enabled",
                action="Start the llama.cpp engine on Serve.",
            )
    if "folder" in payload:
        raw = str(payload.get("folder") or "").strip()
        if not raw:
            raise SiteError(
                400, "invalid_folder", "Give the tool folder path.", field="folder"
            )
        candidate = Path(raw).expanduser()
        candidate = candidate if candidate.is_absolute() else (PROJECT / candidate).resolve()
        _refuse_c_drive(candidate)
        if not candidate.is_dir():
            raise SiteError(
                409,
                "tool_folder_missing",
                f"The tool folder {candidate} does not exist. Create it or choose another folder.",
                field="folder",
                action="Create the folder, then save the path again.",
                details={"path": str(candidate)},
            )
        update["tool_folder"] = raw
    if "enabled" in payload:
        want = bool(payload.get("enabled"))
        if want and not folder().is_dir():
            raise SiteError(
                409,
                "tool_folder_missing",
                f"The tool folder {folder()} is missing. Tools stay off until it exists.",
                field="enabled",
                action="Create the folder, or save a folder that exists.",
                details={"path": str(folder())},
            )
        update["tools"] = want
    if update:
        update_settings({"chat": update})
    return state(server)


def question(messages: list[dict[str, Any]], content: str) -> str:
    """The loop sees the recent turns as one prompt, because it takes one question."""

    prior = [
        message
        for message in messages[-8:]
        if message.get("role") in {"user", "assistant"} and str(message.get("content") or "").strip()
    ]
    if not prior:
        return content
    lines = [f"{message['role']}: {message['content']}" for message in prior]
    return "The conversation so far:\n" + "\n".join(lines) + f"\n\nUser: {content}"


def _check_ready(server: dict[str, Any]) -> None:
    if str(server.get("engine") or "") != "llamacpp":
        raise SiteError(
            409,
            "tools_off",
            "Tools are off for the PyTorch engine. Switch to llama.cpp to use them.",
            action="Start the llama.cpp engine on Serve.",
        )
    if not _enabled():
        raise SiteError(
            409, "tools_off", "Tools are off. Turn them on in Chat.", field="tools"
        )
    path = folder()
    if not path.is_dir():
        raise SiteError(
            409,
            "tool_folder_missing",
            f"The tool folder {path} is missing. Tools stay off until it exists.",
            action="Create the folder, or save a folder that exists.",
            details={"path": str(path)},
        )


def ready(server: dict[str, Any]) -> None:
    """Refuse a stream before it starts, with the loop's own checks."""

    _check_ready(server)


def answer(
    question: str,
    *,
    server: dict[str, Any],
    max_tokens: int,
    temperature: float,
) -> tuple[str, list[dict[str, Any]], list[str], dict[str, Any]]:
    """Run the loop without streaming; return the answer, trail, finishes and marker."""

    _check_ready(server)
    module = _loop_module()
    base_url = str(server.get("proxy_url") or f"http://127.0.0.1:{server.get('port')}")
    try:
        loop = module["ToolLoop"](
            base_url,
            module["ToolBox"](folder()),
            max_rounds=_MAX_ROUNDS,
            max_tokens=int(max_tokens),
            temperature=float(temperature),
        )
        run = loop.run(question, stream=False)
    except (module["ToolLoopError"], module["ToolLoopExhausted"]) as exc:
        raise SiteError(502, "tool_loop_failed", str(exc)) from None
    return (
        str(run.answer),
        steps(run),
        list(run.finish_reasons),
        dict(getattr(run, "memory", None) or {}),
    )


def stream_events(
    question: str,
    *,
    server: dict[str, Any],
    max_tokens: int,
    temperature: float,
    stop: threading.Event | None = None,
    project_id: str = "default",
) -> Iterator[tuple[str, Any]]:
    """Yield ``token``, ``tools``, ``done``, ``stopped`` or ``error``.

    ``stop`` is the page's cancel switch: when it is set, the open model
    connection is closed from outside the loop and the generator ends with a
    ``stopped`` event.  The partial text already yielded is kept by the caller.
    """

    _check_ready(server)
    module = _loop_module()
    errors = (module["ToolLoopError"], module["ToolLoopExhausted"])
    base_url = str(server.get("proxy_url") or f"http://127.0.0.1:{server.get('port')}")
    events: queue.Queue[tuple[str, Any]] = queue.Queue()
    stop = stop or threading.Event()
    upstream = _Upstream()
    marker: dict[str, Any] = {}

    def on_memory(value: dict[str, Any]) -> None:
        marker.update(value)
        events.put(("memory", dict(value)))

    def cancel() -> None:
        stop.wait()
        upstream.close()

    watcher = threading.Thread(target=cancel, daemon=True, name="site-tool-stop")
    watcher.start()

    def work() -> None:
        try:
            loop = _tee_loop(
                base_url,
                folder(),
                max_tokens=max_tokens,
                temperature=temperature,
                emit=lambda piece: events.put(("token", piece)),
                stop=stop,
                upstream=upstream,
                on_memory=on_memory,
                project_id=project_id,
            )
            run = loop.run(question, stream=True)
            events.put(("run", run))
        except _Stopped:
            events.put(("stopped", None))
        except errors as exc:
            events.put(("stopped" if stop.is_set() else "error", None if stop.is_set() else str(exc)))
        except Exception as exc:  # noqa: BLE001 - the loop's other errors are plain text
            if stop.is_set():
                events.put(("stopped", None))
            else:
                events.put(("error", f"{type(exc).__name__}: {exc}"))
        finally:
            events.put(("end", None))

    worker = threading.Thread(target=work, daemon=True, name="site-tool-loop")
    worker.start()
    try:
        while True:
            if stop.is_set():
                yield "stopped", {"memory": dict(marker)}
                return
            try:
                kind, value = events.get(timeout=0.2)
            except queue.Empty:
                continue
            if kind == "end":
                break
            if kind == "token":
                yield "token", value
            elif kind == "memory":
                yield "memory", value
            elif kind == "stopped":
                yield "stopped", {"memory": dict(marker)}
                return
            elif kind == "error":
                yield "error", value
                return
            elif kind == "run":
                run = value
                trail = steps(run)
                if trail:
                    yield "tools", trail
                yield "done", {
                    "answer": str(run.answer),
                    "steps": trail,
                    "finish_reasons": list(run.finish_reasons),
                    # Serving's own compact marker from X-Bubba-Memory.  The
                    # site only reads it; it never searches the store again.
                    "memory": dict(getattr(run, "memory", None) or {}),
                }
    finally:
        stop.set()
        upstream.close()
        worker.join(timeout=5)
        watcher.join(timeout=1)

