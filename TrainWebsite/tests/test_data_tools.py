"""The tool schema reaches the chat template; a row without one stays unchanged."""

import json
import sys
from pathlib import Path

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from trainer import data  # noqa: E402


class RecordingTokenizer:
    eos_token_id = 9

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        self.calls.append(kwargs)
        return "<chat>"

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [1, 2, 3]}


def test_encode_row_passes_the_tool_schema():
    tokenizer = RecordingTokenizer()
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    ids, kind = data.encode_row(
        {
            "messages": json.dumps(
                [
                    {"role": "user", "content": "weather?"},
                    {"role": "assistant", "content": "{}"},
                ]
            ),
            "tools": json.dumps(tools),
        },
        tokenizer,
    )
    assert kind == "chat"
    assert tokenizer.calls[0]["tools"] == tools
    assert ids[-1] == tokenizer.eos_token_id


def test_encode_row_without_tools_passes_no_schema():
    tokenizer = RecordingTokenizer()
    ids, kind = data.encode_row(
        {"messages": json.dumps([{"role": "user", "content": "hi"}])}, tokenizer
    )
    assert kind == "chat"
    assert "tools" not in tokenizer.calls[0]
    assert ids[-1] == tokenizer.eos_token_id
