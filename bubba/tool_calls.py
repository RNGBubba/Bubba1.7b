"""Tool schema in the chat template, and the parser that reads a call back.

The tokenizer has no tool tokens: ``<|tools|>``, ``<|tool_call|>`` and
``<|tool|>`` are plain text, exactly like ``<|system|>`` and ``<|user|>``,
which this vocabulary also spells as ordinary pieces. Nothing is added to the
vocabulary, so the weights, the GGUF and every old number stay valid.

The template below is the one written into ``tokenizer_config.json``. With no
``tools`` argument and no ``tool_calls`` it renders the same bytes as the
template it replaces; ``tests/test_tool_calls.py`` proves that.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TOOLS_MARK = "<|tools|>"
TOOL_CALL_MARK = "<|tool_call|>"
TOOL_RESULT_MARK = "<|tool|>"

TOOL_INSTRUCTION = (
    "You can call these tools. To call one, write "
    f"{TOOL_CALL_MARK} then JSON with the function name and its arguments."
)

# The old template's line structure, kept line for line. A tag on its own line
# leaves no text behind, so a conversation with no tools in it renders the same
# bytes as before: every newline below is one the old template also wrote.
CHAT_TEMPLATE_WITH_TOOLS = (
    "{{ bos_token }}"
    "{% set tool_block %}{% if tools %}"
    "{{ '\\n" + TOOLS_MARK + "' + (tools | tojson) }}"
    "{% endif %}{% endset %}"
    "{% if tool_block and (not messages or messages[0]['role'] != 'system') %}"
    "{{ '<|system|>\\n' + '" + TOOL_INSTRUCTION + "' + tool_block }}"
    "{% endif %}"
    "{% for message in messages %}\n"
    "{% if message['role'] == 'system' %}\n"
    "{{ '<|system|>\\n' + message['content']"
    " + (tool_block if tool_block and loop.first else '') }}\n"
    "{% elif message['role'] == 'user' %}\n"
    "{{ '<|user|>\\n' + message['content'] }}\n"
    "{% elif message['role'] == 'assistant' %}\n"
    "{% set call_block %}{% if message['tool_calls'] %}"
    "{% for call in message['tool_calls'] %}"
    "{{ '\\n" + TOOL_CALL_MARK + "' + (call['function'] | tojson) }}"
    "{% endfor %}{% endif %}{% endset %}\n"
    "{{ '<|assistant|>\\n'  + (message['content'] or '') + call_block + eos_token }}\n"
    "{% elif message['role'] == 'tool' %}\n"
    "{{ '" + TOOL_RESULT_MARK + "\\n'"
    " + (('[' + message['name'] + '] ') if message['name'] else '')"
    " + (message['content'] or '') }}\n"
    "{% endif %}\n"
    "{% if loop.last and add_generation_prompt %}\n"
    "{{ '<|assistant|>' }}\n"
    "{% endif %}\n"
    "{% endfor %}\n"
)

# The template this one replaces, kept for the equality test and for a reader
# who wants to see what changed.
CHAT_TEMPLATE_BEFORE_TOOLS = (
    "{{ bos_token }}{% for message in messages %}\n"
    "{% if message['role'] == 'system' %}\n"
    "{{ '<|system|>\n' + message['content'] }}\n"
    "{% elif message['role'] == 'user' %}\n"
    "{{ '<|user|>\n' + message['content'] }}\n"
    "{% elif message['role'] == 'assistant' %}\n"
    "{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n"
    "{% endif %}\n"
    "{% if loop.last and add_generation_prompt %}\n"
    "{{ '<|assistant|>' }}\n"
    "{% endif %}\n"
    "{% endfor %}\n"
)


@dataclass
class ParsedTurn:
    """What the model wrote: the calls it asked for, and the text around them."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    text: str = ""

    @property
    def called(self) -> bool:
        return bool(self.calls)


def render_tool_call(name: str, arguments: dict[str, Any] | str) -> str:
    """One call in the shape the template writes and the parser reads."""

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"_unparsed": arguments}
    body = json.dumps(
        {"name": str(name), "arguments": arguments}, ensure_ascii=False, sort_keys=False
    )
    return f"{TOOL_CALL_MARK}{body}"


def _balanced(text: str, start: int) -> str | None:
    """The JSON object that starts at ``start``, or None when it never closes."""

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _as_call(payload: Any) -> dict[str, Any] | None:
    """One parsed object as ``{"name": ..., "arguments": {...}}``, or None."""

    if not isinstance(payload, dict):
        return None
    function = payload.get("function") if isinstance(payload.get("function"), dict) else payload
    name = function.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {"_unparsed": arguments}
    if not isinstance(arguments, dict):
        arguments = {}
    return {"name": name.strip(), "arguments": arguments}


FENCE_RE = re.compile(r"```(?:json|tool_call)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_tool_calls(text: str) -> ParsedTurn:
    """Read the calls out of a raw answer, and keep the plain text.

    The marker is what the template teaches. A fenced JSON object with a
    ``name`` is accepted too, because a model that has seen the shape in
    training often copies the shape without the marker.
    """

    raw = str(text or "")
    calls: list[dict[str, Any]] = []
    plain_parts: list[str] = []
    cursor = 0
    while True:
        index = raw.find(TOOL_CALL_MARK, cursor)
        if index < 0:
            plain_parts.append(raw[cursor:])
            break
        plain_parts.append(raw[cursor:index])
        start = raw.find("{", index + len(TOOL_CALL_MARK))
        if start < 0:
            break
        blob = _balanced(raw, start)
        if blob is None:
            break
        try:
            call = _as_call(json.loads(blob))
        except json.JSONDecodeError:
            call = None
        if call is not None:
            calls.append(call)
        cursor = start + len(blob)
    plain = "".join(plain_parts)
    if not calls:
        for match in FENCE_RE.finditer(raw):
            try:
                call = _as_call(json.loads(match.group(1)))
            except json.JSONDecodeError:
                continue
            if call is not None:
                calls.append(call)
        if calls:
            plain = FENCE_RE.sub("", raw)
    return ParsedTurn(calls=calls, text=" ".join(plain.split()))


def apply_to_folder(folder: str | Path) -> bool:
    """Write the tool-aware template into a model folder's tokenizer config.

    Returns True when the file changed. The export path calls this after it
    copies a vendor tokenizer, so a new export carries the template that the
    GGUF converter reads into its metadata.
    """

    from .util import atomic_write_text

    path = Path(folder) / "tokenizer_config.json"
    if not path.is_file():
        return False
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("chat_template") == CHAT_TEMPLATE_WITH_TOOLS:
        return False
    config["chat_template"] = CHAT_TEMPLATE_WITH_TOOLS
    atomic_write_text(path, json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    return True


def openai_tool_calls(calls: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The same calls in the OpenAI response shape, for a client that expects it."""

    return [
        {
            "id": f"call_{index}",
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(call.get("arguments") or {}, ensure_ascii=False),
            },
        }
        for index, call in enumerate(calls)
    ]
