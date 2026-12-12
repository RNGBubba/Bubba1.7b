"""Turn the tool sources into rows the new chat template can render.

The template in ``bubba/tool_calls.py`` writes the schema into the system turn
and writes an assistant call as ``<|tool_call|>{"name": ..., "arguments": ...}``
and nothing else. Every source here encodes a call its own way, so each one is
read and rewritten into that shape: a ``tool_calls`` list on the assistant turn,
a ``tool`` turn for the result, and the real schema in the ``tools`` column.
No prompt text is written by hand.

    from tool_rows import convert_tool_row
    row = convert_tool_row(item, {"format": "toucan_native"})
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

TYPE_NAMES = {
    "dict": "object",
    "str": "string",
    "int": "integer",
    "float": "number",
    "bool": "boolean",
    "list": "array",
    "NoneType": "null",
    "tuple": "array",
}

CALC_TOOL = {
    "type": "function",
    "function": {
        "name": "run_calculation",
        "description": "Evaluate one arithmetic expression and return its exact value.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A plain arithmetic expression, for example 24*3+7.",
                }
            },
            "required": ["expression"],
        },
    },
}


def as_list(value: Any) -> list[Any]:
    """A list from a list, a JSON string, or nothing."""

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    return value if isinstance(value, list) else []


def as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _fix_types(node: Any) -> Any:
    """Map Python type words (``dict``, ``str``) to JSON Schema ones."""

    if isinstance(node, dict):
        out = {key: _fix_types(value) for key, value in node.items()}
        kind = out.get("type")
        if isinstance(kind, str):
            out["type"] = TYPE_NAMES.get(kind, kind)
        properties = out.get("properties")
        if isinstance(properties, dict):
            out["properties"] = {str(k): _fix_types(v) for k, v in properties.items()}
        if isinstance(out.get("items"), dict):
            out["items"] = _fix_types(out["items"])
        return out
    if isinstance(node, list):
        return [_fix_types(item) for item in node]
    return node


def normalise_tool(tool: Any) -> dict[str, Any] | None:
    """One tool in the OpenAI shape the template dumps, or None."""

    tool = as_dict(tool)
    function = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = str(function.get("name") or "").strip()
    if not name:
        return None
    parameters = (
        function.get("parameters")
        or function.get("input_schema")
        or function.get("arguments")
        or {"type": "object", "properties": {}}
    )
    parameters = _fix_types(as_dict(parameters) or {"type": "object", "properties": {}})
    parameters.setdefault("type", "object")
    parameters.setdefault("properties", {})
    out: dict[str, Any] = {
        "name": name,
        "description": str(function.get("description") or "").strip(),
        "parameters": parameters,
    }
    return {"type": "function", "function": out}


def normalise_tools(value: Any) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in as_list(value):
        tool = normalise_tool(item)
        if tool is None:
            continue
        name = tool["function"]["name"]
        if name in seen:
            continue
        seen.add(name)
        tools.append(tool)
    return tools


def normalise_call(call: Any) -> dict[str, Any] | None:
    """One call as ``{"function": {"name": ..., "arguments": {...}}}``."""

    call = as_dict(call)
    function = call.get("function") if isinstance(call.get("function"), dict) else call
    name = str(function.get("name") or "").strip()
    if not name:
        return None
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    return {"function": {"name": name, "arguments": arguments}}


def trim_tools(
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    schema_chars: int = 2500,
    max_tools: int = 5,
) -> list[dict[str, Any]]:
    """The tools a row calls, then as many others as fit in the schema budget.

    Some sources ship five servers with long schemas, which alone fill a 1,800
    token row and leave no room for the call and its result. The called tools
    always stay; unused ones are added in order until the schema is about
    ``schema_chars``. The leftovers are still a distractor set, just a smaller
    one.
    """

    called = {
        call["function"]["name"]
        for message in messages
        for call in as_list(message.get("tool_calls"))
        if isinstance(call, dict) and isinstance(call.get("function"), dict)
    }
    kept = [tool for tool in tools if tool["function"]["name"] in called]
    for tool in tools:
        if tool["function"]["name"] in called:
            continue
        if len(kept) >= max_tools:
            break
        if len(json.dumps(kept + [tool], ensure_ascii=False)) > schema_chars:
            break
        kept.append(tool)
    return kept or tools[:1]


def finalise(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any] | None:
    """A row as the shard stores it, or None when it has no call and no answer."""

    clean: list[dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role") or "")
        if role not in {"system", "user", "assistant", "tool"}:
            continue
        item: dict[str, Any] = {"role": role, "content": str(message.get("content") or "")}
        calls = [call for call in (normalise_call(c) for c in as_list(message.get("tool_calls")))]
        calls = [call for call in calls if call is not None]
        if calls:
            item["content"] = ""
            item["tool_calls"] = calls
        if message.get("name"):
            item["name"] = str(message["name"])
        clean.append(item)
    if not tools or not any(m["role"] == "assistant" for m in clean):
        return None
    if not any(m["role"] == "user" for m in clean):
        return None
    tools = trim_tools(tools, clean)
    return {"text": None, "messages": json.dumps(clean), "tools": json.dumps(tools)}


def _pair(value: Any) -> list[Any]:
    return as_list(value)


def toucan_row(item: dict[str, Any], spec: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Toucan SFT: user, assistant prose, tool_call*, tool_response*, answer.

    The prose turn before a call is a plan ("I'll look that up"), and the
    template puts nothing but the call in an assistant turn, so that turn is
    dropped when calls follow it. Calls that sit in one block become one
    assistant turn with several calls.
    """

    tools = normalise_tools(item.get("tools"))
    messages = as_list(item.get("messages"))
    if not tools or not messages:
        return None
    out: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    names: list[str] = []
    used = 0
    prose: str | None = None

    def flush_calls() -> None:
        nonlocal calls, names, used
        if calls:
            out.append({"role": "assistant", "content": "", "tool_calls": calls})
            names = [call["function"]["name"] for call in calls]
            calls = []
            used = 0

    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        content = str(message.get("content") or "").strip()
        if role == "user":
            flush_calls()
            prose = None
            calls = []
            out.append({"role": "user", "content": content})
        elif role == "assistant":
            if prose is not None:
                out.append({"role": "assistant", "content": prose})
            prose = content if content else None
        elif role == "tool_call":
            if prose is not None:
                prose = None  # a plan turn; the call turn holds the call only
            # The call is a Python dict inside ``content``, not its own fields.
            payload = message if message.get("name") else _literal(content)
            call = normalise_call(payload)
            if call is not None:
                calls.append(call)
        elif role == "tool_response":
            if prose is not None:
                prose = None
            flush_calls()
            name = names[min(used, len(names) - 1)] if names else ""
            used += 1
            out.append({"role": "tool", "name": name, "content": content})
    if prose is not None:
        out.append({"role": "assistant", "content": prose})
    if not any(m.get("tool_calls") for m in out) and not (spec or {}).get("no_call"):
        return None
    return finalise(out, tools)


CALL_OPEN = re.compile(r"[\(\[]")


def _split_top(text: str, sep: str = ",") -> list[str]:
    """Split on a separator that is not inside brackets or quotes."""

    parts: list[str] = []
    depth = 0
    quote = ""
    escaped = False
    start = 0
    for index, char in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == sep and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return [part.strip() for part in parts if part.strip()]


def _literal(text: str) -> Any:
    text = text.strip()
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(text)
        except (json.JSONDecodeError, ValueError, SyntaxError):
            continue
    return text.strip().strip("\"'")


def _arguments(body: str) -> dict[str, Any]:
    arguments: dict[str, Any] = {}
    for part in _split_top(body):
        key, sep, value = part.partition("=")
        if not sep:
            arguments.setdefault("_positional", []).append(_literal(part))
            continue
        arguments[key.strip().strip("\"'")] = _literal(value)
    return arguments


def parse_toolace_calls(text: str) -> list[dict[str, Any]]:
    """Read ``[Name(a=1), Other(b=[2])]`` into native calls."""

    raw = str(text or "").strip()
    if not raw.startswith("["):
        return []
    inner = raw[1:-1] if raw.endswith("]") else raw[1:]
    calls: list[dict[str, Any]] = []
    index = 0
    while index < len(inner):
        while index < len(inner) and inner[index] in ", \t\r\n":
            index += 1
        open_at = -1
        for position in range(index, len(inner)):
            if inner[position] == "(":
                open_at = position
                break
        if open_at < 0:
            break
        name = inner[index:open_at].strip().strip("\"',")
        if not name:
            break
        depth = 0
        quote = ""
        close_at = -1
        for position in range(open_at, len(inner)):
            char = inner[position]
            if quote:
                if char == quote and inner[position - 1] != "\\":
                    quote = ""
                continue
            if char in "\"'":
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    close_at = position
                    break
        if close_at < 0:
            break
        calls.append({"name": name, "arguments": _arguments(inner[open_at + 1 : close_at])})
        index = close_at + 1
    return calls


def _json_array(text: str) -> list[Any]:
    """The first complete JSON array in a string."""

    start = text.find("[")
    if start < 0:
        return []
    depth = 0
    quote = ""
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = ""
            continue
        if char == '"':
            quote = char
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                try:
                    return as_list(text[start : index + 1])
                except (json.JSONDecodeError, ValueError):
                    return []
    return []


def toolace_row(item: dict[str, Any], spec: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """ToolACE: the function list sits in the system turn, calls are prose.

    The old system turn is dropped: the template writes the tool list and its
    one-line instruction itself, and keeping both would show the schema twice.
    """

    tools = normalise_tools(_json_array(str(item.get("system") or "")))
    turns = as_list(item.get("conversations"))
    if not tools or not turns:
        return None
    out: list[dict[str, Any]] = []
    last_name = ""
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("from") or "")
        value = str(turn.get("value") or "").strip()
        if role == "user":
            out.append({"role": "user", "content": value})
        elif role == "assistant":
            parsed = parse_toolace_calls(value)
            if parsed:
                last_name = str(parsed[-1].get("name") or last_name)
                out.append(
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": call} for call in parsed],
                    }
                )
            elif value:
                out.append({"role": "assistant", "content": value})
        elif role == "tool":
            name = ""
            payload = _json_array(value)
            if payload and isinstance(payload[0], dict):
                name = str(payload[0].get("name") or "")
            out.append({"role": "tool", "name": name or last_name, "content": value})
    if not any(m.get("tool_calls") for m in out):
        return None
    return finalise(out, tools)


MASK_RE = re.compile(r"\|\|\|[A-Z_]{3,}\|\|\|")


def _clean(text: str) -> str:
    """Drop the anonymiser's markers (``|||IP_ADDRESS|||``) from a sentence."""

    return " ".join(MASK_RE.sub(" ", text).split())


CHAIN_RE = re.compile(r"<gadget(?:\s[^>]*)?>(.*?)</gadget>\s*<output>(.*?)</output>", re.DOTALL)
RESULT_RE = re.compile(r"<result>(.*?)</result>", re.DOTALL)


def calc_row(item: dict[str, Any], spec: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Calc-X: each ``<gadget>`` is a call, its ``<output>`` is the result."""

    question = _clean(str(item.get("question") or "")).strip()
    chain = str(item.get("chain") or "")
    pairs = CHAIN_RE.findall(chain)
    result = RESULT_RE.search(chain)
    if not question or not pairs or result is None:
        return None
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    for expression, output in pairs[:6]:
        expression, output = expression.strip(), output.strip()
        if not expression or not output:
            continue
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "run_calculation", "arguments": {"expression": expression}}}
                ],
            }
        )
        messages.append({"role": "tool", "name": "run_calculation", "content": output})
    if len(messages) < 3:
        return None
    answer = f"The answer is {_clean(result.group(1)).strip()}."
    messages.append({"role": "assistant", "content": answer})
    return finalise(messages, [CALC_TOOL])


def w2c_row(item: dict[str, Any], spec: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """When2Call SFT: a schema beside each question, with and without a call."""

    tools = normalise_tools(item.get("tools"))
    messages = as_list(item.get("messages"))
    if not tools or not messages:
        return None
    out: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role not in {"system", "user", "assistant", "tool"}:
            continue
        item_out: dict[str, Any] = {
            "role": role,
            "content": str(message.get("content") or "").strip(),
        }
        calls = [normalise_call(c) for c in as_list(message.get("tool_calls"))]
        calls = [call for call in calls if call is not None]
        if calls:
            item_out["content"] = ""
            item_out["tool_calls"] = calls
        if message.get("name"):
            item_out["name"] = str(message["name"])
        out.append(item_out)
    if not out:
        return None
    return finalise(out, tools)


def nemotron_row(item: dict[str, Any], spec: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Nemotron SFT agentic: OpenAI-shaped messages, with a reasoning field."""

    tools = normalise_tools(item.get("tools"))
    messages = as_list(item.get("messages"))
    if not tools or not messages:
        return None
    out: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        if role == "system" and not str(message.get("content") or "").strip():
            continue  # the template writes the tool system turn itself
        out.append(message)
    if not any(m.get("tool_calls") for m in out if isinstance(m, dict)):
        return None
    return finalise(out, tools)


CONVERTERS = {
    "toucan_native": toucan_row,
    "toolace_native": toolace_row,
    "calc_native": calc_row,
    "w2c_native": w2c_row,
    "nemotron_native": nemotron_row,
}


def convert_tool_row(item: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any] | None:
    converter = CONVERTERS.get(str(spec.get("format")))
    if converter is None:
        raise ValueError(f"unknown tool format {spec.get('format')!r}")
    return converter(item, spec)
