"""Streaming from the real backend, with a scripted model and tokenizer.

The decode loop, the stop-string hold-back, the cancel token and the SSE frame
builder are exercised here without loading a checkpoint: a fake model returns
the token the test scripted, so the expected pieces are exact.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from bubba.serving.backend import TransformersBackend  # noqa: E402
from bubba.serving.stream import (  # noqa: E402
    SSE_DONE,
    CancelToken,
    StreamEvent,
    sse_frame,
    visible_holdback,
)

EOS = 2
SPECIAL = {EOS}


class FakeTokenizer:
    """Ids map to fixed pieces; ``EOS`` is the only special token."""

    eos_token_id = EOS

    def __init__(self, table: dict[int, str] | None = None) -> None:
        self.table = {EOS: "<eos>", **(table or {})}

    def __call__(self, prompt: str, return_tensors: str = "pt", add_special_tokens: bool = False):
        return {"input_ids": torch.tensor([[1, 1, 1]])}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        pieces = []
        for value in ids:
            token = int(value)
            if skip_special_tokens and token in SPECIAL:
                continue
            pieces.append(self.table.get(token, ""))
        return "".join(pieces)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1] * len(text.split())


class FakeModel:
    """Returns the scripted tokens in order, one per call."""

    def __init__(self, tokens: list[int], vocab: int = 16, on_call=None) -> None:
        self.tokens = tokens
        self.vocab = vocab
        self.calls = 0
        self.on_call = on_call

    def __call__(self, input_ids=None, num_logits_to_keep=None, **kwargs):
        # One position is returned anyway, so the last-token request changes nothing.
        index = min(self.calls, len(self.tokens) - 1)
        self.calls += 1
        if self.on_call is not None:
            self.on_call(self.calls)
        logits = torch.full((1, 1, self.vocab), -100.0)
        logits[0, 0, self.tokens[index]] = 100.0
        return type("Output", (), {"logits": logits})()


def _backend(tokens: list[int], *, max_model_len: int = 64, on_call=None, table=None):
    model = FakeModel(tokens, on_call=on_call)
    backend = TransformersBackend.__new__(TransformersBackend)
    backend._torch = torch
    backend.tokenizer = FakeTokenizer(table)
    backend.model = model
    backend.device = torch.device("cpu")
    backend.max_model_len = max_model_len
    backend.model_id = "fake-stream"
    return backend, model


def _collect(backend, *, max_tokens: int, stop=None, cancel=None) -> tuple[list[StreamEvent], str]:
    events = list(
        backend.generate_stream(
            "hello there", max_tokens=max_tokens, temperature=0.0, stop=stop, cancel=cancel
        )
    )
    text = "".join(event.text for event in events if event.kind == "text")
    return events, text


def test_stream_is_one_start_then_text_then_one_end() -> None:
    backend, _ = _backend([5, 6, 7], table={5: "he", 6: "llo", 7: "!"})
    events, text = _collect(backend, max_tokens=3)
    assert [event.kind for event in events] == ["start", "text", "text", "text", "end"]
    assert text == "hello!"
    assert events[0].prompt_tokens == 3
    assert events[-1].completion_tokens == 3
    assert events[-1].finish_reason == "length"


def test_stream_text_equals_the_non_stream_text() -> None:
    table = {5: "he", 6: "llo", 7: " ", 8: "world"}
    streamed_backend, _ = _backend([5, 6, 7, 8], table=table)
    plain_backend, _ = _backend([5, 6, 7, 8], table=table)
    _events, streamed = _collect(streamed_backend, max_tokens=4)
    plain = plain_backend.generate("hello there", max_tokens=4, temperature=0.0)
    assert streamed == plain.text
    assert plain.finish_reason == "length"


def test_a_stop_string_split_across_tokens_never_reaches_the_client() -> None:
    table = {5: "he", 6: "llo", 7: " ", 8: "<", 9: "us", 10: "er", 11: ">"}
    backend, model = _backend([5, 6, 7, 8, 9, 10, 11], table=table)
    events, text = _collect(backend, max_tokens=7, stop=["<user>"])
    assert text == "hello "
    assert events[-1].finish_reason == "stop"
    assert events[-1].completion_tokens == 7
    # Seven forwards for seven tokens: one per token, no extra step.
    assert model.calls == 7


def test_a_stop_string_that_is_text_is_trimmed_not_emitted() -> None:
    table = {5: "answer", 6: "###", 7: " more"}
    backend, _ = _backend([5, 6, 7], table=table)
    events, text = _collect(backend, max_tokens=3, stop=["###"])
    assert text == "answer"
    assert events[-1].finish_reason == "stop"


def test_eos_ends_the_stream_as_stop() -> None:
    table = {5: "done"}
    backend, model = _backend([5, EOS, 7], table=table)
    events, text = _collect(backend, max_tokens=3)
    assert text == "done"
    assert events[-1].finish_reason == "stop"
    assert events[-1].completion_tokens == 2
    assert model.calls == 2


def test_cancel_mid_stream_stops_the_decode_loop() -> None:
    table = {5: "a", 6: "b", 7: "c", 8: "d"}
    cancel = CancelToken()

    def cancel_on_second_forward(calls: int) -> None:
        # Call 1 is the prefill; the forward after the first token is call 2.
        if calls >= 3:
            cancel.cancel()

    backend, model = _backend([5, 6, 7, 8], table=table, on_call=cancel_on_second_forward)
    events, text = _collect(backend, max_tokens=4, cancel=cancel)
    assert events[-1].finish_reason == "cancelled"
    assert model.calls == 3
    assert text == "ab"
    assert events[-1].completion_tokens == 2


def test_cancel_before_the_first_token_emits_nothing() -> None:
    backend, _model = _backend([5], table={5: "a"})
    cancel = CancelToken()
    cancel.cancel()
    events, text = _collect(backend, max_tokens=1, cancel=cancel)
    assert text == ""
    assert [event.kind for event in events] == ["start", "end"]
    assert events[-1].finish_reason == "cancelled"
    assert events[-1].completion_tokens == 0


def test_max_tokens_limits_the_stream() -> None:
    backend, _ = _backend([5, 6, 7, 8], table={5: "a", 6: "b", 7: "c", 8: "d"})
    events, text = _collect(backend, max_tokens=2)
    assert text == "ab"
    assert events[-1].completion_tokens == 2
    assert events[-1].finish_reason == "length"


def test_stream_refuses_a_prompt_over_the_limit() -> None:
    backend, _ = _backend([5], max_model_len=2, table={5: "a"})
    with pytest.raises(ValueError, match="limit"):
        list(backend.generate_stream("hello there", max_tokens=1, temperature=0.0))


def test_stream_refuses_zero_max_tokens() -> None:
    backend, _ = _backend([5], table={5: "a"})
    with pytest.raises(ValueError, match="at least 1"):
        list(backend.generate_stream("hello", max_tokens=0, temperature=0.0))


@pytest.mark.parametrize(
    ("pending", "stops", "expected"),
    [
        ("", ["<user>"], 0),
        ("hello", None, 0),
        ("hello", ["<user>"], 0),
        ("hello <", ["<user>"], 1),
        ("hello <us", ["<user>"], 3),
        ("hello <user", ["<user>"], 5),
        ("hello <user>", ["<user>"], 6),
        ("answer ###", ["###"], 3),
        ("abc ##", ["###"], 2),
        ("x" + chr(0xFFFD), ["<user>"], 1),
        ("tail <u", ["<user>", "<tool>"], 2),
    ],
)
def test_visible_holdback(pending: str, stops: list[str] | None, expected: int) -> None:
    assert visible_holdback(pending, stops) == expected


def test_sse_frame_is_one_data_line_then_a_blank_line() -> None:
    assert sse_frame({"a": 1}) == b'data: {"a": 1}\n\n'
    assert sse_frame({"t": "\u00e9"}) == 'data: {"t": "\u00e9"}\n\n'.encode()
    assert SSE_DONE == b"data: [DONE]\n\n"
