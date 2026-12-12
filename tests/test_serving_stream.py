"""The streamed answer over a real socket: framing, order, cancel, busy guard.

Every test starts a real ``ThreadingHTTPServer`` on port 0 and talks HTTP to it,
so the SSE bytes checked here are the bytes a chat app receives.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time

import pytest

from bubba.serving.backend import GenerationResult
from bubba.serving.server import ServingConfig, create_server
from bubba.serving.stream import StreamEvent

CHAT = {"messages": [{"role": "user", "content": "hi"}]}


class StreamBackend:
    """A backend that streams fixed pieces, slowly when asked."""

    model_id = "stream-bubba"
    max_model_len = 262144

    def __init__(
        self,
        pieces: tuple[str, ...] = ("Hel", "lo", " world"),
        *,
        delay: float = 0.0,
        finish_reason: str = "length",
        fail_after: int | None = None,
        streaming: bool = True,
    ) -> None:
        self.pieces = pieces
        self.delay = delay
        self.finish_reason = finish_reason
        self.fail_after = fail_after
        self.streaming = streaming
        self.calls = 0
        self.cancelled = False
        self.last_stop: list[str] | None = None
        self.last_prompt = ""
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0
        if not streaming:
            self.generate_stream = None  # type: ignore[assignment]

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def _enter(self) -> None:
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)

    def _leave(self) -> None:
        with self._lock:
            self.active -= 1

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        self.calls += 1
        self.last_prompt = prompt
        self.last_stop = stop
        text = "".join(self.pieces)
        return GenerationResult(
            text=text,
            prompt_tokens=self.count_tokens(prompt),
            completion_tokens=len(self.pieces),
            prefill_ms=1.0,
            decode_ms=2.0,
            finish_reason=self.finish_reason,
        )

    def generate_stream(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        cancel: object | None = None,
    ):
        self.calls += 1
        self.last_prompt = prompt
        self.last_stop = stop
        self._enter()
        try:
            yield StreamEvent(kind="start", prompt_tokens=self.count_tokens(prompt), prefill_ms=1.0)
            for index, piece in enumerate(self.pieces):
                if cancel is not None and getattr(cancel, "cancelled", False):
                    self.cancelled = True
                    yield StreamEvent(
                        kind="end", finish_reason="cancelled", completion_tokens=index
                    )
                    return
                if self.fail_after is not None and index == self.fail_after:
                    raise RuntimeError("decode exploded")
                if self.delay:
                    time.sleep(self.delay)
                yield StreamEvent(kind="text", text=piece)
            yield StreamEvent(
                kind="end",
                finish_reason=self.finish_reason,
                completion_tokens=len(self.pieces),
                decode_ms=2.0,
            )
        finally:
            self._leave()


def _start(
    backend: StreamBackend,
    *,
    max_concurrency: int = 1,
    queue_timeout_s: float = 30.0,
    runtime: object | None = None,
):
    config = ServingConfig(
        model_id=backend.model_id,
        model_path="/tmp/fake",
        max_model_len=backend.max_model_len,
        default_max_len=32768,
        default_max_tokens=16,
        host="127.0.0.1",
        port=0,
        max_concurrency=max_concurrency,
        queue_timeout_s=queue_timeout_s,
    )
    server = create_server(config, backend, address=("127.0.0.1", 0), runtime=runtime)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop(server, thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


@pytest.fixture()
def stream_server():
    backend = StreamBackend()
    server, thread = _start(backend)
    try:
        yield server, backend
    finally:
        _stop(server, thread)


def _post_raw(server, path: str, payload: dict) -> tuple[int, dict[str, str], bytes]:
    port = int(server.server_address[1])
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    body = json.dumps(payload).encode("utf-8")
    try:
        connection.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        headers = {key.lower(): value for key, value in response.getheaders()}
        data = response.read()
        return response.status, headers, data
    finally:
        connection.close()


def _frames(raw: bytes) -> list[str]:
    lines = raw.decode("utf-8").split("\n")
    return [line[len("data: ") :] for line in lines if line.startswith("data: ")]


def _sse(server, path: str, payload: dict) -> tuple[int, dict[str, str], list[dict], bool]:
    status, headers, raw = _post_raw(server, path, payload)
    frames = _frames(raw)
    done = bool(frames) and frames[-1] == "[DONE]"
    payloads = [json.loads(frame) for frame in frames if frame != "[DONE]"]
    return status, headers, payloads, done


def test_chat_stream_framing_and_order(stream_server) -> None:
    server, backend = stream_server
    status, headers, chunks, done = _sse(server, "/v1/chat/completions", {**CHAT, "stream": True})
    assert status == 200
    assert headers["content-type"].startswith("text/event-stream")
    assert headers["cache-control"].startswith("no-cache")
    assert done is True

    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    assert {chunk["id"] for chunk in chunks} == {chunks[0]["id"]}
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert chunks[0]["choices"][0]["finish_reason"] is None

    pieces = [chunk["choices"][0]["delta"]["content"] for chunk in chunks[1:-1]]
    assert pieces == ["Hel", "lo", " world"]
    assert all(chunk["choices"][0]["finish_reason"] is None for chunk in chunks[1:-1])
    # OpenAI clients read logprobs on every choice, even when it is null.
    assert all(chunk["choices"][0]["logprobs"] is None for chunk in chunks)

    last = chunks[-1]
    assert last["choices"][0]["delta"] == {}
    assert last["choices"][0]["finish_reason"] == "length"
    assert last["serving"]["stream"] is True
    assert last["serving"]["use_cache"] is False
    assert last["timings"]["prefill_ms"] == 1.0
    assert backend.calls == 1


def test_completion_stream_uses_text_completion(stream_server) -> None:
    server, backend = stream_server
    status, _, chunks, done = _sse(
        server, "/v1/completions", {"prompt": "hello bubba", "stream": True}
    )
    assert status == 200 and done is True
    assert all(chunk["object"] == "text_completion" for chunk in chunks)
    assert all("delta" not in chunk["choices"][0] for chunk in chunks)
    assert "".join(chunk["choices"][0]["text"] for chunk in chunks[:-1]) == "Hello world"
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    # The last chunk keeps the completion shape: an empty text, not a delta.
    assert chunks[-1]["choices"][0]["text"] == ""
    assert chunks[-1]["choices"][0]["logprobs"] is None
    assert backend.last_stop is None


def test_completion_stream_can_include_usage(stream_server) -> None:
    server, _ = stream_server
    status, _, chunks, done = _sse(
        server,
        "/v1/completions",
        {"prompt": "hello", "stream": True, "stream_options": {"include_usage": True}},
    )
    assert status == 200 and done is True
    assert chunks[-1]["object"] == "text_completion"
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["total_tokens"] == 4


def test_include_usage_adds_one_final_chunk_before_done(stream_server) -> None:
    server, backend = stream_server
    status, _, chunks, done = _sse(
        server,
        "/v1/chat/completions",
        {**CHAT, "stream": True, "stream_options": {"include_usage": True}},
    )
    assert status == 200 and done is True
    usage_chunk = chunks[-1]
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"] == {
        "prompt_tokens": 1,
        "completion_tokens": 3,
        "total_tokens": 4,
    }
    assert chunks[-2]["choices"][0]["finish_reason"] == "length"
    assert backend.calls == 1


def test_without_stream_the_json_is_unchanged(stream_server) -> None:
    server, _ = stream_server
    status, headers, raw = _post_raw(server, "/v1/chat/completions", CHAT)
    assert status == 200
    assert headers["content-type"].startswith("application/json")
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
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Hello world"}
    assert body["serving"]["use_cache"] is False
    assert "stream" not in body["serving"]


def test_stop_from_the_client_reaches_the_backend(stream_server) -> None:
    server, backend = stream_server
    status, _, _, done = _sse(
        server, "/v1/chat/completions", {**CHAT, "stream": True, "stop": ["###", ""]}
    )
    assert status == 200 and done is True
    assert backend.last_stop is not None
    assert "<eos>" in backend.last_stop
    assert "###" in backend.last_stop
    assert "" not in backend.last_stop


def test_a_second_stream_waits_for_the_first(stream_server) -> None:
    server, backend = stream_server
    backend.delay = 0.02
    results: list[tuple[int, bool]] = []
    lock = threading.Lock()

    def call() -> None:
        status, _, chunks, done = _sse(server, "/v1/chat/completions", {**CHAT, "stream": True})
        with lock:
            results.append((status, done))

    threads = [threading.Thread(target=call) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert results == [(200, True), (200, True)]
    assert backend.calls == 2
    assert backend.peak == 1


def test_a_busy_server_answers_429_in_json() -> None:
    backend = StreamBackend(("a",) * 40, delay=0.05)
    server, thread = _start(backend, queue_timeout_s=0.2)
    try:
        first: list[int] = []

        def call() -> None:
            status, _, _, _ = _sse(server, "/v1/chat/completions", {**CHAT, "stream": True})
            first.append(status)

        worker = threading.Thread(target=call)
        worker.start()
        time.sleep(0.2)
        status, headers, raw = _post_raw(server, "/v1/chat/completions", {**CHAT, "stream": True})
        worker.join(timeout=30)
        assert first == [200]
        assert status == 429
        assert headers["content-type"].startswith("application/json")
        error = json.loads(raw)["error"]
        assert error["type"] == "rate_limit_error"
        assert error["code"] == "queue_timeout"
    finally:
        _stop(server, thread)


def test_client_disconnect_stops_the_decode_and_frees_the_slot() -> None:
    backend = StreamBackend(("x",) * 200, delay=0.05)
    server, thread = _start(backend)
    try:
        port = int(server.server_address[1])
        body = json.dumps({**CHAT, "stream": True}).encode("utf-8")
        client = socket.create_connection(("127.0.0.1", port), timeout=10)
        client.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body
        )
        assert client.recv(64)  # the status line arrived: the stream started
        deadline = time.time() + 10
        while backend.calls == 0 and time.time() < deadline:
            time.sleep(0.01)
        client.close()

        deadline = time.time() + 10
        while not backend.cancelled and time.time() < deadline:
            time.sleep(0.05)
        assert backend.cancelled is True

        # The slot came back: a new answer goes through at once.
        started = time.perf_counter()
        status, _, raw = _post_raw(server, "/v1/chat/completions", CHAT)
        assert status == 200
        assert json.loads(raw)["choices"][0]["message"]["content"]
        assert time.perf_counter() - started < 5.0
    finally:
        _stop(server, thread)


def test_a_backend_failure_mid_stream_ends_with_an_error_frame() -> None:
    backend = StreamBackend(("a", "b", "c"), fail_after=1)
    server, thread = _start(backend)
    try:
        status, _, chunks, done = _sse(server, "/v1/chat/completions", {**CHAT, "stream": True})
        assert status == 200
        assert done is True
        assert chunks[-1]["error"]["type"] == "backend_error"
        assert "decode exploded" in chunks[-1]["error"]["message"]
        # A failed stream must not keep the slot.
        status, _, raw = _post_raw(server, "/v1/chat/completions", CHAT)
        assert status == 200
        assert json.loads(raw)["choices"][0]["message"]["content"]
    finally:
        _stop(server, thread)


def test_a_backend_without_streaming_still_answers() -> None:
    backend = StreamBackend(("one piece",), streaming=False)
    server, thread = _start(backend)
    try:
        status, _, chunks, done = _sse(server, "/v1/chat/completions", {**CHAT, "stream": True})
        assert status == 200 and done is True
        assert chunks[1]["choices"][0]["delta"]["content"] == "one piece"
        assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    finally:
        _stop(server, thread)


@pytest.mark.parametrize(
    "payload,param",
    [
        ({**CHAT, "stream": "yes"}, "stream"),
        ({**CHAT, "stream": True, "stream_options": "on"}, "stream_options"),
        ({**CHAT, "stream": True, "stop": 5}, "stop"),
        ({**CHAT, "stream": True, "stop": ["a", "b", "c", "d", "e"]}, "stop"),
    ],
)
def test_bad_stream_fields_are_json_400(stream_server, payload, param) -> None:
    server, backend = stream_server
    status, headers, raw = _post_raw(server, "/v1/chat/completions", payload)
    assert status == 400
    assert headers["content-type"].startswith("application/json")
    assert json.loads(raw)["error"]["param"] == param
    assert backend.calls == 0


def test_stream_keeps_memory_and_remember() -> None:
    class Pack:
        id = "evp_stream"
        items = [object()]
        tokens = 5
        budget = "cheap"

        def prompt_block(self) -> str:
            return "<evidence_pack>x</evidence_pack>"

    class Runtime:
        fabric = object()

        def __init__(self) -> None:
            self.remembered: list[tuple[str, str | None]] = []

        def evidence_pack(self, query, *, session_id=None, max_evidence_tokens=None):
            return Pack()

        def remember_turn(self, text, *, session_id=None):
            self.remembered.append((text, session_id))
            return {"record_id": "rec_stream"}

    runtime = Runtime()
    backend = StreamBackend()
    server, thread = _start(backend, runtime=runtime)
    try:
        status, _, chunks, done = _sse(
            server,
            "/v1/chat/completions",
            {
                **CHAT,
                "stream": True,
                "use_memory": True,
                "remember": True,
                "session_id": "ses_stream",
            },
        )
        assert status == 200 and done is True
        assert backend.last_prompt.startswith("<bos><evidence>")
        last = chunks[-1]
        assert last["memory"]["used"] is True
        assert last["memory"]["remembered"] is True
        assert last["memory"]["record_id"] == "rec_stream"
        assert runtime.remembered == [("User: hi\nAssistant: Hello world", "ses_stream")]
    finally:
        _stop(server, thread)
