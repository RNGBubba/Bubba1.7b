"""What the HTTP layer says and does about the KV cache.

The cache itself is tested in ``tests/test_serving_kv_unit.py``. Here the check
is the contract a client sees: ``/health`` reports the cache and its reason, and
two answers in a row never share state.
"""

from __future__ import annotations

import http.client
import json
import threading

import pytest

from bubba.serving.backend import GenerationResult
from bubba.serving.kv import CacheSupport
from bubba.serving.server import ServingConfig, create_server
from bubba.serving.stream import StreamEvent

CHAT = {"messages": [{"role": "user", "content": "hi"}]}


class CacheBackend:
    """A backend that reports a cache and records every prompt it sees."""

    model_id = "cache-bubba"
    max_model_len = 262144

    def __init__(self, supported: bool = True, reason: str = "the cache is exact.") -> None:
        self.cache_support = CacheSupport(supported, reason)
        self.prompts: list[str] = []

    @property
    def kv_cache_enabled(self) -> bool:
        return self.cache_support.supported

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def generate(self, prompt, *, max_tokens, temperature=0.0, top_p=1.0, stop=None):
        self.prompts.append(prompt)
        return GenerationResult(
            text=" ok",
            prompt_tokens=self.count_tokens(prompt),
            completion_tokens=1,
            prefill_ms=1.0,
            decode_ms=1.0,
            finish_reason="stop",
        )

    def generate_stream(
        self, prompt, *, max_tokens, temperature=0.0, top_p=1.0, stop=None, cancel=None
    ):
        self.prompts.append(prompt)
        yield StreamEvent(kind="start", prompt_tokens=self.count_tokens(prompt), prefill_ms=1.0)
        yield StreamEvent(kind="text", text=" ok")
        yield StreamEvent(kind="end", finish_reason="stop", completion_tokens=1, decode_ms=1.0)


def _start(backend: CacheBackend):
    config = ServingConfig(
        model_id=backend.model_id,
        model_path="/tmp/fake",
        max_model_len=backend.max_model_len,
        default_max_len=32768,
        default_max_tokens=16,
        host="127.0.0.1",
        port=0,
    )
    server = create_server(config, backend, address=("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop(server, thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _get(server, path: str) -> tuple[int, dict]:
    connection = http.client.HTTPConnection("127.0.0.1", int(server.server_address[1]), timeout=10)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, json.loads(response.read().decode("utf-8"))
    finally:
        connection.close()


def _post(server, path: str, payload: dict) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", int(server.server_address[1]), timeout=20)
    body = json.dumps(payload).encode("utf-8")
    try:
        connection.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


@pytest.fixture()
def cache_server():
    backend = CacheBackend()
    server, thread = _start(backend)
    try:
        yield server, backend
    finally:
        _stop(server, thread)


def test_health_reports_the_cache_and_its_reason(cache_server) -> None:
    server, _ = cache_server
    status, health = _get(server, "/health")
    assert status == 200
    assert health["kv_cache"] == {
        "enabled": True,
        "reason": "the cache is exact.",
        "store": "bf16",
    }


def test_health_reports_a_refusal_with_the_sidecar_names() -> None:
    reason = "these sidecars read the whole chunk: engram, cross_attention, concept."
    backend = CacheBackend(supported=False, reason=reason)
    server, thread = _start(backend)
    try:
        status, health = _get(server, "/health")
        assert status == 200
        assert health["kv_cache"] == {"enabled": False, "reason": reason, "store": "bf16"}
    finally:
        _stop(server, thread)


def test_health_says_the_fp8_store_is_not_exact(cache_server) -> None:
    server, backend = cache_server
    backend.kv_cache = "fp8"
    status, health = _get(server, "/health")
    assert status == 200
    assert health["kv_cache"]["store"] == "fp8"
    assert "rounds K and V to 8 bits" in health["kv_cache"]["reason"]
    assert "not exact" in health["kv_cache"]["reason"]


def test_health_says_so_when_a_backend_has_no_cache_at_all() -> None:
    class Plain:
        model_id = "plain"
        max_model_len = 262144

        def count_tokens(self, text: str) -> int:
            return len(text.split())

        def generate(self, prompt, *, max_tokens, temperature=0.0, top_p=1.0, stop=None):
            return GenerationResult(
                text=" ok",
                prompt_tokens=1,
                completion_tokens=1,
                prefill_ms=0.0,
                decode_ms=0.0,
                finish_reason="stop",
            )

    server, thread = _start(Plain())
    try:
        status, health = _get(server, "/health")
        assert status == 200
        assert health["kv_cache"]["enabled"] is False
        assert "does not report" in health["kv_cache"]["reason"]
    finally:
        _stop(server, thread)


def test_two_answers_never_share_a_prompt(cache_server) -> None:
    server, backend = cache_server
    for _ in range(2):
        status, _ = _post(server, "/v1/chat/completions", CHAT)
        assert status == 200
    assert backend.prompts == ["<bos><user>hi<assistant>", "<bos><user>hi<assistant>"]


def test_the_stream_shape_is_the_same_with_a_cache(cache_server) -> None:
    server, _ = cache_server
    status, raw = _post(server, "/v1/chat/completions", {**CHAT, "stream": True})
    assert status == 200
    frames = [
        line[len("data: ") :]
        for line in raw.decode("utf-8").split("\n")
        if line.startswith("data: ")
    ]
    assert frames[-1] == "[DONE]"
    chunks = [json.loads(frame) for frame in frames[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert chunks[1]["choices"][0]["delta"] == {"content": " ok"}
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["choices"][0]["delta"] == {}


def test_the_blocking_json_is_the_same_with_a_cache(cache_server) -> None:
    server, _ = cache_server
    status, raw = _post(server, "/v1/chat/completions", CHAT)
    assert status == 200
    body = json.loads(raw)
    assert set(body) == {
        "id",
        "object",
        "created",
        "model",
        "choices",
        "usage",
        "timings",
        "serving",
    }
    assert body["choices"][0]["message"] == {"role": "assistant", "content": " ok"}
