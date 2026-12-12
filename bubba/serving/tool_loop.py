"""Run tools for the llama.cpp server and hand the results back.

The server parses a tool call; this module runs the named tool from one folder,
appends the result as a ``role: tool`` message, and asks again until the model
answers in text. A refused path or a broken tool becomes text in the result, so
the model sees the failure as data and the caller never gets a crash.

The loop is small on purpose: one model, one card, a few rounds. It stops after
``max_rounds`` and raises ``ToolLoopExhausted`` with the last calls named.
"""

from __future__ import annotations

import http.client
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MAX_ROUNDS = 4
MAX_ENTRIES = 200
MAX_FILE_BYTES = 64 * 1024
MAX_TOOL_OUTPUT = 16 * 1024

LIST_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "List the files and folders in a folder under the tool folder.",
        "parameters": {
            "type": "object",
            "properties": {
                "folder": {
                    "type": "string",
                    "description": "Folder relative to the tool folder; use . for the top",
                }
            },
            "required": ["folder"],
            "additionalProperties": False,
        },
    },
}

READ_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a small text file under the tool folder.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to the tool folder",
                }
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}


class ToolLoopError(RuntimeError):
    """The loop could not finish."""


class ToolLoopExhausted(ToolLoopError):
    """The model kept calling tools instead of answering."""

    def __init__(self, rounds: int, last_calls: list[str]) -> None:
        self.rounds = rounds
        self.last_calls = tuple(last_calls)
        super().__init__(
            f"the model called tools in all {rounds} rounds and never answered; "
            f"last calls: {', '.join(last_calls) or 'none'}"
        )


@dataclass(frozen=True)
class ToolStep:
    """One tool call and the text the model got back."""

    round: int
    call_id: str
    name: str
    arguments: dict[str, Any]
    output: str


@dataclass(frozen=True)
class ToolRun:
    """The whole trail: messages sent, calls run, and the final text."""

    question: str
    messages: tuple[dict[str, Any], ...]
    steps: tuple[ToolStep, ...]
    answer: str
    finish_reasons: tuple[str, ...]
    streamed: bool


class ToolBox:
    """The two file tools and any extra tool, confined to one folder."""

    def __init__(
        self,
        root: Path,
        extra: Mapping[str, tuple[dict[str, Any], Callable[[dict[str, Any]], str]]] | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self._extra = dict(extra or {})
        self._specs = [LIST_SPEC, READ_SPEC] + [schema for schema, _ in self._extra.values()]

    def specs(self) -> list[dict[str, Any]]:
        return list(self._specs)

    def run(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            if name == "list_files":
                output = self._list_files(arguments)
            elif name == "read_file":
                output = self._read_file(arguments)
            elif name in self._extra:
                output = str(self._extra[name][1](arguments))
            else:
                return f"error: no tool named {name!r}"
        except PermissionError as exc:
            return str(exc)
        except Exception as exc:  # noqa: BLE001 - a broken tool is data, not a crash
            return f"error: {type(exc).__name__}: {exc}"
        if len(output) > MAX_TOOL_OUTPUT:
            return output[:MAX_TOOL_OUTPUT] + "\n[cut]"
        return output

    def _resolve(self, relative: str) -> Path:
        raw = str(relative or ".")
        probe = Path(raw)
        # Refuse an absolute, drive-relative or UNC path before resolve(), which
        # could touch a network share. Only a relative path is resolved.
        if probe.is_absolute() or probe.drive or raw.startswith(("\\\\", "//")):
            raise PermissionError(f"refused: {raw!r} is outside the tool folder")
        candidate = (self.root / probe).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise PermissionError(f"refused: {raw!r} is outside the tool folder")
        return candidate

    def _list_files(self, arguments: dict[str, Any]) -> str:
        label = str(arguments.get("folder", "."))
        folder = self._resolve(label)
        if not folder.is_dir():
            return f"error: no such folder: {label!r}"
        prefix = "" if label.strip() in ("", ".", "./") else label.strip().rstrip("/\\") + "/"
        rows: list[str] = []
        for entry in sorted(folder.iterdir(), key=lambda path: (path.is_file(), path.name)):
            rows.append(prefix + entry.name + ("/" if entry.is_dir() else ""))
            if len(rows) >= MAX_ENTRIES:
                rows.append("[cut]")
                break
        return "\n".join(rows) if rows else "(empty folder)"

    def _read_file(self, arguments: dict[str, Any]) -> str:
        label = str(arguments.get("path", ""))
        path = self._resolve(label)
        if not path.exists():
            return f"error: no such file: {label!r}"
        if not path.is_file():
            return f"error: not a file: {label!r}"
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            return f"error: {label!r} is {size} bytes; the limit is {MAX_FILE_BYTES}"
        text = path.read_bytes().decode("utf-8", "replace")
        return f"{label}:\n{text}"


class ToolLoop:
    """Ask, run the calls, hand the results back, and stop on plain text."""

    def __init__(
        self,
        base_url: str,
        toolbox: ToolBox,
        *,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        max_tokens: int = 256,
        temperature: float = 0.0,
        timeout: float = 300.0,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        self.base_url = base_url
        self.toolbox = toolbox
        self.max_rounds = int(max_rounds)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.timeout = float(timeout)

    def run(self, question: str, *, stream: bool = False, tool_choice: Any = "auto") -> ToolRun:
        """Run the loop. ``tool_choice`` forces the first round only."""

        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        steps: list[ToolStep] = []
        finish_reasons: list[str] = []
        choice = tool_choice
        for round_index in range(1, self.max_rounds + 1):
            result = self._ask(messages, stream=stream, tool_choice=choice)
            choice = "auto"
            finish_reasons.append(str(result["finish_reason"]))
            calls = result["tool_calls"]
            if not calls:
                if result["finish_reason"] == "length":
                    raise ToolLoopError(
                        f"the model hit max_tokens ({self.max_tokens}) before it answered"
                    )
                answer = str(result["content"]).strip()
                if not answer:
                    raise ToolLoopError("the model returned no text and no tool call")
                messages.append({"role": "assistant", "content": result["content"]})
                return ToolRun(
                    question=question,
                    messages=tuple(messages),
                    steps=tuple(steps),
                    answer=answer,
                    finish_reasons=tuple(finish_reasons),
                    streamed=stream,
                )
            messages.append(
                {"role": "assistant", "content": result["content"], "tool_calls": calls}
            )
            for call in calls:
                function = call.get("function") or {}
                name = str(function.get("name") or "")
                arguments = self._arguments(function.get("arguments"))
                output = self.toolbox.run(name, arguments)
                steps.append(
                    ToolStep(
                        round=round_index,
                        call_id=str(call.get("id") or ""),
                        name=name,
                        arguments=arguments,
                        output=output,
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(call.get("id") or ""),
                        "content": output,
                    }
                )
        raise ToolLoopExhausted(
            self.max_rounds,
            [step.name for step in steps if step.round == self.max_rounds],
        )

    @staticmethod
    def _arguments(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        if not isinstance(raw, str) or not raw.strip():
            return {}
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}

    def _ask(self, messages: list[dict[str, Any]], *, stream: bool, tool_choice: Any) -> dict[str, Any]:
        payload = {
            "messages": messages,
            "tools": self.toolbox.specs(),
            "tool_choice": tool_choice,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": stream,
        }
        return self._stream(payload) if stream else self._complete(payload)

    def _complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        status, body = self._post(payload)
        if status != 200:
            raise ToolLoopError(f"the server answered {status}: {body[:400]!r}")
        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ToolLoopError(f"the server sent invalid JSON: {exc}") from exc
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return {
            "content": message.get("content") or "",
            "tool_calls": list(message.get("tool_calls") or []),
            "finish_reason": choice.get("finish_reason") or "",
        }

    def _stream(self, payload: dict[str, Any]) -> dict[str, Any]:
        connection = self._connection()
        try:
            connection.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            reply = connection.getresponse()
            if reply.status != 200:
                raise ToolLoopError(f"the server answered {reply.status}: {reply.read()[:400]!r}")
            content: list[str] = []
            calls: dict[int, dict[str, Any]] = {}
            finish = ""
            for raw in reply:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                choice = (chunk.get("choices") or [{}])[0]
                if choice.get("finish_reason"):
                    finish = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    content.append(str(delta["content"]))
                for part in delta.get("tool_calls") or []:
                    slot = calls.setdefault(
                        int(part.get("index", 0)),
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if part.get("id"):
                        slot["id"] = str(part["id"])
                    function = part.get("function") or {}
                    if function.get("name"):
                        slot["function"]["name"] += str(function["name"])
                    if function.get("arguments"):
                        slot["function"]["arguments"] += str(function["arguments"])
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
            raise ToolLoopError(f"the stream failed: {type(exc).__name__}: {exc}") from exc
        finally:
            connection.close()
        return {
            "content": "".join(content),
            "tool_calls": [calls[key] for key in sorted(calls)],
            "finish_reason": finish,
        }

    def _post(self, payload: dict[str, Any]) -> tuple[int, str]:
        connection = self._connection()
        try:
            connection.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            reply = connection.getresponse()
            return reply.status, reply.read().decode("utf-8", "replace")
        except (OSError, http.client.HTTPException) as exc:
            raise ToolLoopError(f"the server call failed: {type(exc).__name__}: {exc}") from exc
        finally:
            connection.close()

    def _connection(self) -> http.client.HTTPConnection:
        host, port = self.base_url.rsplit(":", 1)[0].split("//")[-1], self.base_url.rsplit(":", 1)[1]
        return http.client.HTTPConnection(host, int(port), timeout=self.timeout)
