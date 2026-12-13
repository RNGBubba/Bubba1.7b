"""Run tools for the llama.cpp server and hand the results back.

The server parses a tool call; this module runs the named tool from one folder,
appends the result as a ``role: tool`` message, and asks again until the model
answers in text. A refused path or a broken tool becomes text in the result, so
the model sees the failure as data and the caller never gets a crash.

The loop is small on purpose: one model, one card, a few rounds. It stops after
``max_rounds`` and raises ``ToolLoopExhausted`` with the last calls named.
"""

from __future__ import annotations

import copy
import http.client
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .memory import MemoryReader, MemoryUnavailable, safe_text

DEFAULT_MAX_ROUNDS = 4
MEMORY_TOOL_SYSTEM = "You may search memory when you need something you do not know."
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

SEARCH_MEMORY_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_memory",
        "description": (
            "Search this machine's memory store. Use it when the answer may be in memory; "
            "the result names each record's id and source."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What to look for in memory",
                },
                "limit": {
                    "type": "integer",
                    "description": "How many records to return, 1 to 10; default 5",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def _matches(value: Any, expected: str) -> bool:
    """Whether a JSON value has the type a schema property names."""

    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "object":
        return isinstance(value, Mapping)
    if expected == "array":
        return isinstance(value, list)
    return True


def _article(expected: str) -> str:
    return "an" if expected and expected[0] in "aeiou" else "a"


def validate_arguments(arguments: Mapping[str, Any], schema: Mapping[str, Any]) -> str | None:
    """Why ``arguments`` do not fit ``schema``, or ``None`` when they do.

    The subset the tools use: an object at the top, ``properties`` with a type
    and an optional enum, ``required``, and ``additionalProperties: false``.
    A nested object or array is accepted as a value when its top-level type is
    right; its inside is not checked, because no tool here takes one.
    """

    if schema.get("type", "object") != "object":
        return "the schema is not for an object"
    properties = schema.get("properties") or {}
    for key in schema.get("required") or []:
        if key not in arguments:
            return f"{key} is required"
    if schema.get("additionalProperties") is False:
        for key in arguments:
            if key not in properties:
                return f"{key} is not a known argument"
    for key, spec in properties.items():
        if key not in arguments:
            continue
        expected = str((spec or {}).get("type") or "")
        if not _matches(arguments[key], expected):
            return f"{key} must be {_article(expected)} {expected}"
        options = (spec or {}).get("enum")
        if options is not None and arguments[key] not in options:
            return f"{key} must be one of {', '.join(str(option) for option in options)}"
    return None


class ToolLoopError(RuntimeError):
    """The loop could not finish; ``partial`` keeps the calls and usage it made.

    ``round_state`` is the round that failed inside ``_stream``: the calls and
    usage it had already read. ``run`` folds that state into ``partial`` so a
    cut stream keeps the current round as well as the rounds before it.
    """

    def __init__(
        self,
        message: str,
        *,
        partial: dict[str, Any] | None = None,
        round_state: dict[str, Any] | None = None,
    ) -> None:
        self.partial: dict[str, Any] = dict(partial or {})
        self.round_state: dict[str, Any] | None = (
            dict(round_state) if round_state else None
        )
        super().__init__(message)


class ToolLoopExhausted(ToolLoopError):
    """The model kept calling tools instead of answering."""

    def __init__(
        self,
        rounds: int,
        last_calls: list[str],
        *,
        partial: dict[str, Any] | None = None,
    ) -> None:
        self.rounds = rounds
        self.last_calls = tuple(last_calls)
        super().__init__(
            f"the model called tools in all {rounds} rounds and never answered; "
            f"last calls: {', '.join(last_calls) or 'none'}",
            partial=partial,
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
    timings: tuple[dict[str, Any], ...] = ()
    usage: tuple[dict[str, Any], ...] = ()
    memory: dict[str, Any] = field(default_factory=dict)


class ToolBox:
    """The two file tools, search_memory, and any extra tool, in one folder."""

    def __init__(
        self,
        root: Path,
        extra: Mapping[str, tuple[dict[str, Any], Callable[[dict[str, Any]], str]]] | None = None,
        memory: MemoryReader | None = None,
        search_memory_description: str | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self._extra = dict(extra or {})
        self.memory = memory
        specs = [LIST_SPEC, READ_SPEC]
        if memory is not None:
            search_spec = copy.deepcopy(SEARCH_MEMORY_SPEC)
            if search_memory_description is not None:
                search_spec["function"]["description"] = str(search_memory_description)
            specs.append(search_spec)
        self._specs = specs + [schema for schema, _ in self._extra.values()]

    def specs(self) -> list[dict[str, Any]]:
        return list(self._specs)

    def schema_for(self, name: str) -> dict[str, Any] | None:
        """The parameter schema of the named tool, or ``None`` for no such tool."""

        for spec in self._specs:
            function = spec.get("function") or {}
            if function.get("name") == name:
                return dict(function.get("parameters") or {})
        return None

    def run(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            if name == "list_files":
                output = self._list_files(arguments)
            elif name == "read_file":
                output = self._read_file(arguments)
            elif name == "search_memory" and self.memory is not None:
                output = self._search_memory(arguments)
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

    def _search_memory(self, arguments: dict[str, Any]) -> str:
        if self.memory is None:
            return "error: no memory store is configured"
        query = str(arguments.get("query") or "").strip()
        if not query:
            return "error: query is required"
        try:
            limit = int(arguments.get("limit") or 5)
        except (TypeError, ValueError):
            return "error: limit must be an integer"
        limit = max(1, min(10, limit))
        try:
            records = self.memory.search(query, limit=limit)
        except MemoryUnavailable as exc:
            return f"error: {exc}"
        if not records:
            return "no memory records found"
        return "\n".join(
            [
                "<evidence>",
                *[
                    f"[{record.id}] source={record.source} kind={record.kind} "
                    f"score={record.score:.4f}\n{safe_text(record.text)}"
                    for record in records
                ],
                "</evidence>",
            ]
        )


StreamOpenHook = Callable[
    [http.client.HTTPConnection, http.client.HTTPResponse],
    tuple[http.client.HTTPConnection, http.client.HTTPResponse],
]


class ToolLoop:
    """Ask, run the calls, hand the results back, and stop on plain text.

    ``stream_open_hook`` is the public stream seam: it is called once for each
    streamed round, after the request is sent and its response is open, with
    the connection and response. It returns the connection and the response
    the loop must read. A caller can wrap the response to tee it without
    subclassing the loop or overriding ``_open``. Non-stream calls never call
    the hook. The hook must not read the response before it returns.
    """

    def __init__(
        self,
        base_url: str,
        toolbox: ToolBox,
        *,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        max_tokens: int = 256,
        temperature: float = 0.0,
        timeout: float = 300.0,
        stream_open_hook: StreamOpenHook | None = None,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1")
        self.base_url = base_url
        self.toolbox = toolbox
        self.max_rounds = int(max_rounds)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        self.stream_open_hook = stream_open_hook

    def run(
        self,
        question: str,
        *,
        stream: bool = False,
        tool_choice: Any = "auto",
        system: str | None = None,
    ) -> ToolRun:
        """Run the loop. ``tool_choice`` forces the first round only."""

        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": str(system)})
        messages.append({"role": "user", "content": question})
        steps: list[ToolStep] = []
        finish_reasons: list[str] = []
        timings: list[dict[str, Any]] = []
        usages: list[dict[str, Any]] = []
        memory: dict[str, Any] = {}
        choice = tool_choice
        for round_index in range(1, self.max_rounds + 1):
            try:
                result = self._ask(messages, stream=stream, tool_choice=choice)
            except ToolLoopError as exc:
                if exc.round_state:
                    # The stream was cut mid-round: keep what it had already
                    # read, and record the call it was still emitting as a
                    # refused step so the report does not lose the call.
                    finish_reasons.append(
                        str(exc.round_state.get("finish_reason") or "truncated")
                    )
                    if exc.round_state.get("timings"):
                        timings.append(dict(exc.round_state["timings"]))
                    if exc.round_state.get("usage"):
                        usages.append(dict(exc.round_state["usage"]))
                    if exc.round_state.get("memory"):
                        memory = dict(exc.round_state["memory"])
                    for call in exc.round_state.get("tool_calls") or ():
                        function = call.get("function") or {}
                        steps.append(
                            ToolStep(
                                round=round_index,
                                call_id=str(call.get("id") or ""),
                                name=str(function.get("name") or ""),
                                arguments=self._arguments(function.get("arguments")) or {},
                                output=(
                                    "refused: the stream was cut before the tool "
                                    "call completed"
                                ),
                            )
                        )
                if not exc.partial:
                    exc.partial = self._partial(
                        steps=steps,
                        finish_reasons=finish_reasons,
                        timings=timings,
                        usages=usages,
                        memory=memory,
                        rounds=round_index,
                    )
                raise
            choice = "auto"
            finish_reasons.append(str(result["finish_reason"]))
            timings.append(dict(result.get("timings") or {}))
            usages.append(dict(result.get("usage") or {}))
            if result.get("memory"):
                memory = dict(result["memory"])
            calls = result["tool_calls"]
            if not calls:
                if result["finish_reason"] == "length":
                    raise ToolLoopError(
                        f"the model hit max_tokens ({self.max_tokens}) before it answered",
                        partial=self._partial(
                            steps=steps,
                            finish_reasons=finish_reasons,
                            timings=timings,
                            usages=usages,
                            memory=memory,
                            rounds=round_index,
                        ),
                    )
                answer = str(result["content"]).strip()
                if not answer:
                    raise ToolLoopError(
                        "the model returned no text and no tool call",
                        partial=self._partial(
                            steps=steps,
                            finish_reasons=finish_reasons,
                            timings=timings,
                            usages=usages,
                            memory=memory,
                            rounds=round_index,
                        ),
                    )
                messages.append({"role": "assistant", "content": result["content"]})
                return ToolRun(
                    question=question,
                    messages=tuple(messages),
                    steps=tuple(steps),
                    answer=answer,
                    finish_reasons=tuple(finish_reasons),
                    streamed=stream,
                    timings=tuple(timings),
                    usage=tuple(usages),
                    memory=memory,
                )
            messages.append(
                {"role": "assistant", "content": result["content"], "tool_calls": calls}
            )
            for call in calls:
                function = call.get("function") or {}
                name = str(function.get("name") or "")
                arguments = self._arguments(function.get("arguments"))
                if arguments is None:
                    # A missing, invalid or non-object value is a bad call, not
                    # an empty object: a tool with no required keys must not run.
                    output = (
                        "refused: arguments do not match the schema: "
                        "arguments must be a JSON object"
                    )
                    step_arguments: dict[str, Any] = {}
                else:
                    schema = self.toolbox.schema_for(name)
                    problem = (
                        validate_arguments(arguments, schema) if schema is not None else None
                    )
                    if problem:
                        # The tool is not called: the model gets the field and
                        # the reason as data, and may correct the call within the cap.
                        output = f"refused: arguments do not match the schema: {problem}"
                    else:
                        output = self.toolbox.run(name, arguments)
                    step_arguments = arguments
                steps.append(
                    ToolStep(
                        round=round_index,
                        call_id=str(call.get("id") or ""),
                        name=name,
                        arguments=step_arguments,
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
            partial=self._partial(
                steps=steps,
                finish_reasons=finish_reasons,
                timings=timings,
                usages=usages,
                memory=memory,
                rounds=self.max_rounds,
            ),
        )

    def _partial(
        self,
        *,
        steps: list[ToolStep],
        finish_reasons: list[str],
        timings: list[dict[str, Any]],
        usages: list[dict[str, Any]],
        memory: dict[str, Any],
        rounds: int,
    ) -> dict[str, Any]:
        """The calls and usage spent before the loop stopped.

        A cap before the first tool call is distinguished from a cap after a
        tool call; the caller needs both counts. The current round's usage is
        missing when ``_ask`` itself failed (a 500 has no usage body).
        """

        finish = tuple(finish_reasons)
        first = finish[0] if finish else ""
        return {
            "steps": tuple(steps),
            "finish_reasons": finish,
            "timings": tuple(timings),
            "usage": tuple(usages),
            "memory": dict(memory),
            "rounds": int(rounds),
            "max_tokens": self.max_tokens,
            "cap_reached": "length" in finish,
            "cap_before_tool": bool(first == "length" and not steps),
            "rounds_with_usage": len(usages),
        }

    @staticmethod
    def _arguments(raw: Any) -> dict[str, Any] | None:
        """The decoded object, or ``None`` when the value is not a JSON object."""

        if isinstance(raw, dict):
            return raw
        if not isinstance(raw, str) or not raw.strip():
            return None
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None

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
            "timings": dict(data.get("timings") or {}),
            "usage": dict(data.get("usage") or {}),
            "memory": dict(data.get("bubba_memory") or {}),
        }

    def _stream(self, payload: dict[str, Any]) -> dict[str, Any]:
        connection, reply = self._open(payload)
        try:
            if self.stream_open_hook is not None:
                connection, reply = self.stream_open_hook(connection, reply)
            if reply.status != 200:
                raise ToolLoopError(f"the server answered {reply.status}: {reply.read()[:400]!r}")
            content: list[str] = []
            calls: dict[int, dict[str, Any]] = {}
            finish = ""
            timings: dict[str, Any] = {}
            usage: dict[str, Any] = {}
            memory: dict[str, Any] = {}
            marker = reply.getheader("X-Bubba-Memory")
            if marker:
                try:
                    decoded = json.loads(marker)
                except json.JSONDecodeError:
                    decoded = None
                if isinstance(decoded, dict):
                    memory = decoded
            for raw in reply:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError as exc:
                    # A cut tool-call chunk must be a loop error, not a bare
                    # JSON error: the caller needs the partial state.
                    raise ToolLoopError(
                        f"the server sent a truncated stream chunk: {exc}",
                        round_state={
                            "content": "".join(content),
                            "tool_calls": [calls[key] for key in sorted(calls)],
                            "finish_reason": finish,
                            "timings": dict(timings),
                            "usage": dict(usage),
                            "memory": dict(memory),
                        },
                    ) from exc
                if chunk.get("timings"):
                    timings = dict(chunk["timings"])
                if chunk.get("usage"):
                    usage = dict(chunk["usage"])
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
            "timings": timings,
            "usage": usage,
            "memory": memory,
        }

    def _open(self, payload: dict[str, Any]) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        """Send one request and return its open connection and reply.

        The caller owns both and closes the connection. One request body, one
        place to send it: the buffered and the streaming answers differ only in
        how they read the reply.
        """

        connection = self._connection()
        try:
            connection.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            return connection, connection.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            connection.close()
            raise ToolLoopError(f"the server call failed: {type(exc).__name__}: {exc}") from exc

    def _post(self, payload: dict[str, Any]) -> tuple[int, str]:
        connection, reply = self._open(payload)
        try:
            return reply.status, reply.read().decode("utf-8", "replace")
        finally:
            connection.close()

    def _connection(self) -> http.client.HTTPConnection:
        host, port = self.base_url.rsplit(":", 1)[0].split("//")[-1], self.base_url.rsplit(":", 1)[1]
        return http.client.HTTPConnection(host, int(port), timeout=self.timeout)
