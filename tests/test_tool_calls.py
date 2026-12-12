"""The tool template: plain chats unchanged, tool chats readable and parseable."""

from __future__ import annotations

import json

import jinja2
import pytest

from bubba.tool_calls import (
    CHAT_TEMPLATE_BEFORE_TOOLS,
    CHAT_TEMPLATE_WITH_TOOLS,
    TOOL_CALL_MARK,
    TOOL_RESULT_MARK,
    TOOLS_MARK,
    parse_tool_calls,
    render_tool_call,
)

# transformers compiles a chat template with these two flags; a test that used
# the defaults would compare whitespace the model never sees.
ENV = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
ENV.filters["tojson"] = lambda value, **kwargs: json.dumps(value, ensure_ascii=False, **kwargs)


def render(template: str, messages, **kwargs) -> str:
    return ENV.from_string(template).render(
        messages=messages, bos_token="<s>", eos_token="</s>", **kwargs
    )


PLAIN_CONVERSATIONS = [
    [{"role": "user", "content": "hello"}],
    [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello"}],
    [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "again"},
    ],
    [
        {"role": "user", "content": "line one\nline two"},
        {"role": "assistant", "content": "ok"},
    ],
    [{"role": "assistant", "content": "I started"}],
    [{"role": "user", "content": "Привет, как дела? The system is ready."}],
]


@pytest.mark.parametrize("messages", PLAIN_CONVERSATIONS)
@pytest.mark.parametrize("add_generation_prompt", [True, False])
def test_plain_chat_is_byte_identical_to_the_old_template(messages, add_generation_prompt):
    """Every old number was measured through the old template; it must not move."""

    before = render(CHAT_TEMPLATE_BEFORE_TOOLS, messages, add_generation_prompt=add_generation_prompt)
    after = render(CHAT_TEMPLATE_WITH_TOOLS, messages, add_generation_prompt=add_generation_prompt)
    assert after == before


def test_no_tools_renders_nothing_extra():
    messages = [{"role": "user", "content": "hello"}]
    assert TOOLS_MARK not in render(CHAT_TEMPLATE_WITH_TOOLS, messages)
    assert TOOLS_MARK not in render(CHAT_TEMPLATE_WITH_TOOLS, messages, tools=[])


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


def test_tools_go_into_the_system_turn():
    messages = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "weather?"}]
    text = render(CHAT_TEMPLATE_WITH_TOOLS, messages, tools=TOOLS)
    assert text.count("<|system|>") == 1
    assert TOOLS_MARK in text
    assert "get_weather" in text and "Weather for a city" in text
    assert "be brief" in text
    # The schema sits in the system turn, before the question.
    assert text.index(TOOLS_MARK) < text.index("<|user|>")


def test_tools_make_a_system_turn_when_there_is_none():
    messages = [{"role": "user", "content": "weather?"}]
    text = render(CHAT_TEMPLATE_WITH_TOOLS, messages, tools=TOOLS)
    assert text.startswith("<s><|system|>")
    assert TOOLS_MARK in text
    assert text.index(TOOLS_MARK) < text.index("<|user|>")


def test_assistant_tool_calls_render_in_a_stable_shape():
    messages = [
        {"role": "user", "content": "weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                }
            ],
        },
    ]
    text = render(CHAT_TEMPLATE_WITH_TOOLS, messages, tools=TOOLS, add_generation_prompt=True)
    assert TOOL_CALL_MARK + '{"name": "get_weather", "arguments": {"city": "Paris"}}' in text
    assert text.endswith("<|assistant|>\n")


def test_tool_result_links_to_its_call():
    messages = [
        {"role": "user", "content": "weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
            ],
        },
        {"role": "tool", "name": "get_weather", "content": '{"temp_c": 21}'},
    ]
    text = render(CHAT_TEMPLATE_WITH_TOOLS, messages, tools=TOOLS, add_generation_prompt=True)
    assert f"{TOOL_RESULT_MARK}\n[get_weather] " + '{"temp_c": 21}' in text


def test_parser_reads_a_call_and_keeps_the_text():
    answer = (
        "Let me check.\n"
        + render_tool_call("get_weather", {"city": "Paris"})
        + "\nOne moment."
    )
    parsed = parse_tool_calls(answer)
    assert parsed.called
    assert parsed.calls == [{"name": "get_weather", "arguments": {"city": "Paris"}}]
    assert parsed.text == "Let me check. One moment."


def test_parser_reads_two_calls():
    answer = render_tool_call("a", {"x": 1}) + render_tool_call("b", {"y": [1, 2]})
    parsed = parse_tool_calls(answer)
    assert [call["name"] for call in parsed.calls] == ["a", "b"]
    assert parsed.calls[1]["arguments"] == {"y": [1, 2]}


def test_parser_reads_a_fenced_call_without_the_marker():
    answer = 'I will call it.\n```json\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n```'
    parsed = parse_tool_calls(answer)
    assert parsed.calls == [{"name": "get_weather", "arguments": {"city": "Oslo"}}]
    assert parsed.text == "I will call it."


def test_parser_leaves_a_plain_answer_alone():
    parsed = parse_tool_calls("Paris is warm today.")
    assert not parsed.called
    assert parsed.text == "Paris is warm today."


def test_parser_survives_a_broken_call():
    parsed = parse_tool_calls(TOOL_CALL_MARK + '{"name": "x", "arguments": {')
    assert not parsed.called


def test_template_round_trip_through_the_parser():
    """What the template writes is what the parser reads."""

    call = {"name": "get_weather", "arguments": {"city": "Paris", "unit": "c"}}
    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": call}]},
    ]
    text = render(CHAT_TEMPLATE_WITH_TOOLS, messages, tools=TOOLS)
    tail = text.split("<|assistant|>\n", 1)[1]
    assert parse_tool_calls(tail).calls == [call]
