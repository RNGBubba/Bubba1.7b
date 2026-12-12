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


class _TeeReply:
    """A reply that yields the same bytes and copies text deltas to a callback."""

    def __init__(self, reply: Any, emit: Any) -> None:
        self._reply = reply
        self._emit = emit

    @property
    def status(self) -> int:
        return int(self._reply.status)

    def read(self, *args: Any, **kwargs: Any) -> bytes:
        return bytes(self._reply.read(*args, **kwargs))

    def __iter__(self) -> Iterator[bytes]:
        for raw in self._reply:
            try:
                self._scan(raw)
            except (UnicodeDecodeError, ValueError, TypeError, KeyError, IndexError):
                pass
            yield raw

    def _scan(self, raw: bytes) -> None:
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


def _tee_loop(base_url: str, folder: Path, *, max_tokens: int, temperature: float, emit: Any) -> Any:
    """The serving owner's loop with a passive tee on the answer stream."""

    module = _loop_module()
    loop_class = module["ToolLoop"]
    box_class = module["ToolBox"]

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
            connection, reply = super()._open(payload)
            return connection, _TeeReply(reply, emit)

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
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Run the loop without streaming; return the answer, the trail and finishes."""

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
    return str(run.answer), steps(run), list(run.finish_reasons)


def stream_events(
    question: str,
    *,
    server: dict[str, Any],
    max_tokens: int,
    temperature: float,
) -> Iterator[tuple[str, Any]]:
    """Yield ``token``, ``tools``, ``done`` or ``error`` while the loop runs."""

    _check_ready(server)
    module = _loop_module()
    errors = (module["ToolLoopError"], module["ToolLoopExhausted"])
    base_url = str(server.get("proxy_url") or f"http://127.0.0.1:{server.get('port')}")
    events: queue.Queue[tuple[str, Any]] = queue.Queue()

    def work() -> None:
        try:
            loop = _tee_loop(
                base_url,
                folder(),
                max_tokens=max_tokens,
                temperature=temperature,
                emit=lambda piece: events.put(("token", piece)),
            )
            run = loop.run(question, stream=True)
            events.put(("run", run))
        except errors as exc:
            events.put(("error", str(exc)))
        except Exception as exc:  # noqa: BLE001 - the loop's other errors are plain text
            events.put(("error", f"{type(exc).__name__}: {exc}"))
        finally:
            events.put(("end", None))

    worker = threading.Thread(target=work, daemon=True, name="site-tool-loop")
    worker.start()
    try:
        while True:
            kind, value = events.get(timeout=3600)
            if kind == "end":
                break
            if kind == "token":
                yield "token", value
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
                }
    finally:
        worker.join(timeout=30)

