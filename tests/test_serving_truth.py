"""One real answer through the serving path, and the guard that protects it.

The real test starts the server the way the site does: ``TransformersBackend``
over the LFM3 folder, then ``create_server`` on an ephemeral loopback port, then
one chat question over HTTP. It fails when the answer turns into one repeated
token. It needs the model folder and CUDA; without them it skips.

The guard tests use a scripted model, so the rule is checked on every machine,
including the one with no card.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import os
import sys
import threading
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from bubba.serving import safe_gen
from bubba.serving.backend import TransformersBackend
from bubba.serving.kv import CacheSupport

MODEL = Path(os.environ.get("BUBBA_LFM3_MODEL") or r"F:/bubba-cache/lfm3")
QUESTION = "What is the capital of France?"
EOS = 99
BROKEN = 11  # the token the base repeats with its cache on


def _longest_run(token_ids: list[int]) -> int:
    """The longest run of one identical token id."""

    longest = run = 0
    previous: int | None = None
    for token in token_ids:
        run = run + 1 if token == previous else 1
        previous = int(token)
        longest = max(longest, run)
    return longest


class ScriptedTokenizer:
    """Three prompt tokens, and a readable piece for every generated id."""

    eos_token_id = EOS
    pad_token_id = EOS

    def __call__(self, prompt: str, return_tensors: str = "pt", add_special_tokens: bool = False):
        return {"input_ids": torch.tensor([[1, 2, 3]])}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1] * len(text.split())

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        pieces = []
        for value in ids:
            token = int(value)
            if skip_special_tokens and token == EOS:
                continue
            if token == 5:
                pieces.append(" Paris")
            elif token == BROKEN:
                pieces.append("#")
            else:
                pieces.append(f" w{token}")
        return "".join(pieces)


class ScriptedModel:
    """Returns the scripted token ids in order, one per forward."""

    def __init__(self, tokens: list[int], vocab: int = 128) -> None:
        self.tokens = tokens
        self.vocab = vocab
        self.calls = 0

    def __call__(self, input_ids=None, num_logits_to_keep=None, **kwargs):
        index = min(self.calls, len(self.tokens) - 1)
        self.calls += 1
        logits = torch.full((1, 1, self.vocab), -100.0)
        logits[0, 0, self.tokens[index]] = 100.0
        return type("Output", (), {"logits": logits})()


def _backend(tokens: list[int]) -> TransformersBackend:
    backend = object.__new__(TransformersBackend)
    backend._torch = torch
    backend.device = torch.device("cpu")
    backend.model = ScriptedModel(tokens)
    backend.tokenizer = ScriptedTokenizer()
    backend.max_model_len = 64
    backend.model_max_len = 64
    backend.allow_cache = False
    backend.cache_support = CacheSupport(False, "a scripted model has no cache")
    backend._cache_verified = None
    return backend


# -- the guard ---------------------------------------------------------------


def test_a_collapsed_answer_cannot_pass_generate() -> None:
    backend = _backend([5] + [BROKEN] * 10)
    with pytest.raises(safe_gen.RepeatLoop, match="collapsed"):
        backend.generate("hello", max_tokens=11, temperature=0.0)


def test_a_collapsed_answer_cannot_pass_stream() -> None:
    backend = _backend([5] + [BROKEN] * 10)
    with pytest.raises(safe_gen.RepeatLoop, match="collapsed"):
        list(backend.generate_stream("hello", max_tokens=11, temperature=0.0))


def test_a_short_real_answer_is_not_flagged() -> None:
    backend = _backend([5, 6, 7])
    result = backend.generate("hello", max_tokens=3, temperature=0.0)
    assert result.text == " Paris w6 w7"
    assert result.completion_tokens == 3


class CollapsingBackend:
    """Answers at the protocol level, then refuses like the real backend does."""

    model_id = "collapsing"
    max_model_len = 64

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(self, prompt: str, *, max_tokens: int, temperature: float = 0.0, **kwargs):
        raise safe_gen.RepeatLoop("the answer collapsed into a loop (15 identical tokens)")


def test_the_server_reports_a_collapsed_answer_as_an_error() -> None:
    """The HTTP layer must not turn the guard's exception into a 200."""

    from bubba.serving.server import ServingConfig, create_server

    backend = CollapsingBackend()
    config = ServingConfig(
        model_id=backend.model_id,
        model_path="/tmp/collapsing",
        max_model_len=backend.max_model_len,
        default_max_len=backend.max_model_len,
        default_max_tokens=16,
        host="127.0.0.1",
        port=0,
    )
    server = create_server(config, backend, address=("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(server.server_address[1])
        status, body = _post(
            port,
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            timeout=30,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)

    assert status == 500, body
    assert body["error"]["code"] == "degenerate_answer"
    assert "collapsed" in body["error"]["message"]


def test_the_guard_is_the_trainers_single_rule() -> None:
    """One rule, not a copy: assert against the module the guard itself holds.

    Looking up ``sys.modules["kvgen"]`` at test time is wrong: another test may
    have imported a second module of that name, and the assertion then compares
    the guard to that copy. ``safe_gen._KVGEN`` is the object its functions were
    bound to, so the identity is the guard's own.
    """

    assert safe_gen.TRAINER_KVGEN.is_file()
    module = safe_gen._KVGEN
    assert Path(module.__file__).resolve() == safe_gen.TRAINER_KVGEN
    assert safe_gen.collapse_reason is module.collapse_reason


def test_a_second_kvgen_module_does_not_change_the_guard(monkeypatch) -> None:
    """The full suite's two module objects cannot change which rule is used."""

    spec = importlib.util.spec_from_file_location("kvgen", safe_gen.TRAINER_KVGEN)
    assert spec is not None and spec.loader is not None
    other = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(other)
    monkeypatch.setitem(sys.modules, "kvgen", other)
    assert other is not safe_gen._KVGEN
    assert safe_gen.collapse_reason is safe_gen._KVGEN.collapse_reason
    assert Path(safe_gen._KVGEN.__file__).resolve() == safe_gen.TRAINER_KVGEN


# -- the real server ---------------------------------------------------------


def _post(port: int, path: str, payload: dict, timeout: float = 180.0) -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    body = json.dumps(payload).encode("utf-8")
    connection.request(
        "POST", path, body=body, headers={"Content-Type": "application/json"}
    )
    response = connection.getresponse()
    data = json.loads(response.read().decode("utf-8"))
    status = response.status
    connection.close()
    return status, data


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(not (MODEL / "config.json").is_file(), reason="no LFM3 model folder")
def test_a_real_question_through_the_server_is_a_real_answer() -> None:
    """The site's path: one question, one real sentence, no repeated token."""

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")

    from bubba.serving import names
    from bubba.serving.server import ServingConfig, create_server

    backend = TransformersBackend(
        MODEL,
        device="cuda",
        dtype="bfloat16",
        max_model_len=2048,
        verify_weights=False,
    )
    config = ServingConfig(
        model_id=names.canonical_id(MODEL.name),
        model_path=str(MODEL),
        max_model_len=backend.max_model_len,
        default_max_len=min(2048, backend.max_model_len),
        default_max_tokens=256,
        model_folder=MODEL.name,
        model_name=names.display_name(MODEL.name),
        host="127.0.0.1",
        port=0,
    )
    server = create_server(config, backend, address=("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    answer = ""
    ids: list[int] = []
    try:
        port = int(server.server_address[1])
        status, body = _post(
            port,
            "/v1/chat/completions",
            {
                "model": config.model_id,
                "messages": [{"role": "user", "content": QUESTION}],
                "max_tokens": 64,
                "temperature": 0,
            },
        )
        if status == 200:
            answer = body["choices"][0]["message"]["content"]
            ids = backend.tokenizer.encode(answer, add_special_tokens=False)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
        del backend
        torch.cuda.empty_cache()

    assert status == 200, body
    assert answer.strip(), body
    assert body["usage"]["completion_tokens"] >= 12, body
    # Two checks on the answer the user sees: the trainer's rule, and the
    # plain no-token-repeats rule that catches a shorter collapse.
    assert safe_gen.answer_collapsed(ids) is None, answer
    assert _longest_run(ids) <= 3, answer
    assert len(set(ids)) >= 4, answer
    assert "Paris" in answer, answer
