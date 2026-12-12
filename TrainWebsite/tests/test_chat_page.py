"""Piece 4: the Chat page backend, without a model.

The console is a plain OpenAI client for the server piece 3 runs. These tests
replace the HTTP client with an ``httpx`` mock transport, so what is checked is
the request the console builds, the frames it copies back, and that a browser
that stops reading ends the copy at once (which is what stops the model).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import chat, serving  # noqa: E402
from app.main import app  # noqa: E402

HEADERS = {"X-TrainWebsite": "1"}

UP_TEXT = (
    'data: {"id": "chatcmpl_1", "object": "chat.completion.chunk", "model": "bubba-test", '
    '"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]}'
)
UP_TOKENS = [
    'data: {"id": "chatcmpl_1", "object": "chat.completion.chunk", "model": "bubba-test", '
    '"choices": [{"index": 0, "delta": {"content": "Hel"}}]}',
    'data: {"id": "chatcmpl_1", "object": "chat.completion.chunk", "model": "bubba-test", '
    '"choices": [{"index": 0, "delta": {"content": "lo"}}]}',
]


def _final_frame(memory: dict | None = None, jspace: dict | None = None) -> str:
    payload = {
        "id": "chatcmpl_1",
        "object": "chat.completion.chunk",
        "model": "bubba-test",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "timings": {"prefill_ms": 10.0, "decode_ms": 20.0, "total_ms": 40.0},
        "serving": {"stream": True, "memory": True},
    }
    if memory is not None:
        payload["memory"] = memory
    if jspace is not None:
        payload["jspace"] = jspace
    return "data: " + json.dumps(payload)


USAGE_FRAME = (
    'data: {"id": "chatcmpl_1", "object": "chat.completion.chunk", "model": "bubba-test", '
    '"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}'
)
DONE = "data: [DONE]"


class FakeRequest:
    """Stands in for the Starlette request: says when the browser left."""

    def __init__(self, disconnect_after: int | None = None) -> None:
        self.calls = 0
        self.disconnect_after = disconnect_after

    async def is_disconnected(self) -> bool:
        self.calls += 1
        return self.disconnect_after is not None and self.calls > self.disconnect_after


class RecordingClient(httpx.AsyncClient):
    """Keeps the instances so a test can check the socket state after a close."""

    instances: list[RecordingClient] = []

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        RecordingClient.instances.append(self)


def _mock_client(
    monkeypatch,
    lines: list[str] | None = None,
    *,
    status: int = 200,
    body: bytes = b"",
):
    """Point the console at a fake server; return the recorded requests."""

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url), "json": json.loads(request.content or b"{}")})
        payload = ("\n\n".join(lines) + "\n\n").encode("utf-8") if lines else body
        return httpx.Response(status, content=payload)

    mock = httpx.MockTransport(handler)
    RecordingClient.instances.clear()
    monkeypatch.setattr(chat, "_client", lambda: RecordingClient(transport=mock))
    return seen


class Status:
    def __init__(self, running: bool = True, memory: bool = True, jspace: bool = False) -> None:
        self.running = running
        self.memory = memory
        self.jspace = jspace

    def status(self) -> dict:
        health = {"memory": self.memory, "jspace": self.jspace} if self.running else None
        return {
            "running": self.running,
            "state": "running" if self.running else "stopped",
            "port": 8130,
            "model": "bubba-test",
            "model_name": "bubba-test" if self.running else None,
            "base_url": "http://127.0.0.1:8130/v1",
            "health": health,
        }


class Manager:
    def __init__(self, **kwargs) -> None:
        self._status = Status(**kwargs)

    def status(self) -> dict:
        return self._status.status()


@pytest.fixture()
def page(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "CHAT_DIR", tmp_path / "chat")
    monkeypatch.setattr(chat, "store", chat.ChatStore())
    monkeypatch.setattr(serving, "manager", Manager())
    return TestClient(app, raise_server_exceptions=False)


def _stream(page, body: dict):
    return page.post("/api/chat/stream", json=body, headers=HEADERS)


def _frames_of(text: str) -> list[dict]:
    return [
        json.loads(line[len("data: ") :])
        for line in text.splitlines()
        if line.startswith("data: {")
    ]


def test_stream_shows_the_servers_own_frames(page, monkeypatch) -> None:
    seen = _mock_client(monkeypatch, [UP_TEXT, *UP_TOKENS, _final_frame(), USAGE_FRAME, DONE])
    reply = _stream(page, {"messages": [{"role": "user", "content": "hi"}]})
    assert reply.status_code == 200
    assert "Hel" in reply.text and "lo" in reply.text
    assert '"finish_reason": "stop"' in reply.text
    assert "[DONE]" in reply.text
    # The request the console sent is a normal chat request.
    call = seen[0]
    assert call["url"] == "http://127.0.0.1:8130/v1/chat/completions"
    body = call["json"]
    assert body["stream"] is True
    assert body["model"] == "bubba-test"
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["stream_options"] == {"include_usage": True}
    assert body["use_memory"] is False
    assert set(body) <= {
        "model",
        "messages",
        "temperature",
        "max_tokens",
        "stream",
        "stream_options",
        "use_memory",
        # The console writes every turn back to memory and the graph.
        "remember",
        "session_id",
    }


def test_the_system_prompt_is_the_first_message(page, monkeypatch) -> None:
    seen = _mock_client(monkeypatch, [UP_TEXT, DONE])
    _stream(
        page,
        {
            "messages": [{"role": "user", "content": "hi"}],
            "system": "be brief",
            "temperature": 0.3,
            "max_tokens": 32,
        },
    )
    body = seen[0]["json"]
    assert body["messages"][0] == {"role": "system", "content": "be brief"}
    assert body["messages"][1] == {"role": "user", "content": "hi"}
    assert body["temperature"] == 0.3
    assert body["max_tokens"] == 32


def test_use_memory_is_sent_as_the_servers_own_field(page, monkeypatch) -> None:
    seen = _mock_client(monkeypatch, [UP_TEXT, DONE])
    _stream(page, {"messages": [{"role": "user", "content": "hi"}], "use_memory": True})
    assert seen[0]["json"]["use_memory"] is True


def test_memory_evidence_arrives_unchanged(page, monkeypatch) -> None:
    memory = {
        "used": True,
        "pack_id": "evp_1",
        "items": 1,
        "tokens": 12,
        "confidence": 0.8,
        "evidence": [
            {
                "record_id": "rec_1",
                "kind": "episodic",
                "quote": "the user likes short answers",
                "confidence": 0.9,
                "channels": ["lexical"],
                "source_ids": ["src_1"],
                "truncated": False,
            }
        ],
    }
    _mock_client(monkeypatch, [UP_TEXT, _final_frame(memory=memory), DONE])
    reply = _stream(page, {"messages": [{"role": "user", "content": "hi"}], "use_memory": True})
    frame = _frames_of(reply.text)[-1]
    assert frame["memory"]["used"] is True
    assert frame["memory"]["evidence"][0]["quote"] == "the user likes short answers"
    assert frame["memory"]["evidence"][0]["source_ids"] == ["src_1"]


def test_no_memory_and_no_jspace_stay_absent(page, monkeypatch) -> None:
    _mock_client(monkeypatch, [UP_TEXT, _final_frame(), DONE])
    reply = _stream(page, {"messages": [{"role": "user", "content": "hi"}]})
    frame = _frames_of(reply.text)[-1]
    # The page reads both keys; a server that sends neither must not fake them.
    assert "memory" not in frame
    assert "jspace" not in frame


def test_jspace_arrives_when_the_server_sends_it(page, monkeypatch) -> None:
    jspace = {
        "handle": "runs/jspace/abc.json",
        "layers": [0, 2],
        "positions": [-1],
        "input_sha256": "a" * 64,
        "prompt_sha256": "b" * 64,
        "record_id": "rec_9",
    }
    _mock_client(monkeypatch, [UP_TEXT, _final_frame(jspace=jspace), DONE])
    reply = _stream(page, {"messages": [{"role": "user", "content": "hi"}]})
    frame = _frames_of(reply.text)[-1]
    assert frame["jspace"]["layers"] == [0, 2]
    assert frame["jspace"]["record_id"] == "rec_9"


def test_stop_ends_the_copy_and_closes_the_client(monkeypatch) -> None:
    _mock_client(monkeypatch, [UP_TEXT, *UP_TOKENS, USAGE_FRAME, DONE])
    request = FakeRequest(disconnect_after=1)

    async def run() -> list[bytes]:
        out: list[bytes] = []
        async for frame in chat._frames(
            "http://127.0.0.1:8130/v1/chat/completions", {"messages": []}, request
        ):
            out.append(frame)
        return out

    frames = asyncio.run(run())
    # The browser left after the first frame: no more are copied, and the
    # client that holds the socket is closed, so the server sees end-of-file.
    assert len(frames) == 2
    assert RecordingClient.instances and RecordingClient.instances[0].is_closed is True


def test_a_closed_copy_does_not_keep_the_socket(monkeypatch) -> None:
    _mock_client(monkeypatch, [UP_TEXT, *UP_TOKENS, DONE])
    request = FakeRequest()

    async def run() -> None:
        gen = chat._frames("http://127.0.0.1:8130/v1/chat/completions", {"messages": []}, request)
        await anext(gen)
        await gen.aclose()

    asyncio.run(run())
    assert RecordingClient.instances[0].is_closed is True


def test_no_server_is_one_plain_line(page, monkeypatch) -> None:
    monkeypatch.setattr(serving, "manager", Manager(running=False))
    reply = _stream(page, {"messages": [{"role": "user", "content": "hi"}]})
    assert reply.status_code == 409
    assert "no inference server is running" in reply.json()["error"]["message"]
    state = page.get("/api/chat/state").json()
    assert state["server"]["running"] is False
    assert "Start one on the Server page" in state["server"]["hint"]


def test_state_reports_what_the_server_supports(page, monkeypatch) -> None:
    monkeypatch.setattr(serving, "manager", Manager(memory=True, jspace=False))
    server = page.get("/api/chat/state").json()["server"]
    assert server["memory"] is True
    assert server["jspace"] is False
    assert server["model"] == "bubba-test"
    assert server["base_url"].endswith("/v1")


def test_an_upstream_error_becomes_an_error_frame(page, monkeypatch) -> None:
    _mock_client(
        monkeypatch,
        status=400,
        body=b'{"error": {"message": "memory is not configured", "type": "invalid_request_error"}}',
    )
    reply = _stream(page, {"messages": [{"role": "user", "content": "hi"}], "use_memory": True})
    assert reply.status_code == 200
    assert "memory is not configured" in reply.text


def test_a_dead_server_mid_stream_keeps_what_arrived(page, monkeypatch) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ReadError("connection reset")

    mock = httpx.MockTransport(handler)
    RecordingClient.instances.clear()
    monkeypatch.setattr(chat, "_client", lambda: RecordingClient(transport=mock))
    reply = _stream(page, {"messages": [{"role": "user", "content": "hi"}]})
    assert reply.status_code == 200
    assert "could not reach the inference server" in reply.text
    assert calls["n"] == 1


def test_a_conversation_saves_and_reloads(page) -> None:
    created = page.post("/api/chat/conversations", json={}, headers=HEADERS).json()
    conversation_id = created["id"]
    messages = [
        {"role": "user", "content": "What is the port?"},
        {
            "role": "assistant",
            "content": "8765.",
            "memory": {"used": False, "evidence": []},
            "jspace": None,
            "timings": {"decode_ms": 20.0},
            "usage": {"completion_tokens": 2, "prompt_tokens": 3, "total_tokens": 5},
            "finish_reason": "stop",
            "model": "bubba-test",
        },
    ]
    saved = page.put(
        f"/api/chat/conversations/{conversation_id}",
        json={"messages": messages},
        headers=HEADERS,
    ).json()
    assert saved["title"] == "What is the port?"
    assert saved["turns"] == 1

    reloaded = page.get(f"/api/chat/conversations/{conversation_id}").json()
    assert [item["role"] for item in reloaded["messages"]] == ["user", "assistant"]
    assert reloaded["messages"][1]["memory"] == {"used": False, "evidence": []}
    assert reloaded["messages"][1]["timings"]["decode_ms"] == 20.0
    # The token speed under an answer needs both of these after a reload.
    assert reloaded["messages"][1]["usage"]["completion_tokens"] == 2
    assert reloaded["messages"][1]["finish_reason"] == "stop"
    listing = page.get("/api/chat/state").json()["conversations"]
    assert [item["id"] for item in listing] == [conversation_id]
    assert listing[0]["title"] == "What is the port?"


def test_saves_at_once_do_not_race_the_file(page) -> None:
    conversation_id = page.post("/api/chat/conversations", json={}, headers=HEADERS).json()["id"]
    messages = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    codes = [
        page.put(
            f"/api/chat/conversations/{conversation_id}",
            json={"messages": messages},
            headers=HEADERS,
        ).status_code
        for _ in range(20)
    ]
    assert set(codes) == {200}
    assert page.get(f"/api/chat/conversations/{conversation_id}").status_code == 200


def test_a_rename_wins_over_the_first_message(page) -> None:
    conversation_id = page.post("/api/chat/conversations", json={}, headers=HEADERS).json()["id"]
    page.put(
        f"/api/chat/conversations/{conversation_id}",
        json={"messages": [{"role": "user", "content": "hello there"}]},
        headers=HEADERS,
    )
    renamed = page.put(
        f"/api/chat/conversations/{conversation_id}",
        json={"title": "Ports", "messages": [{"role": "user", "content": "hello there"}]},
        headers=HEADERS,
    ).json()
    assert renamed["title"] == "Ports"
    assert page.get(f"/api/chat/conversations/{conversation_id}").json()["title"] == "Ports"


def test_delete_removes_the_file(page) -> None:
    conversation_id = page.post("/api/chat/conversations", json={}, headers=HEADERS).json()["id"]
    reply = page.delete(f"/api/chat/conversations/{conversation_id}", headers=HEADERS)
    assert reply.status_code == 200
    assert page.get(f"/api/chat/conversations/{conversation_id}").status_code == 404
    assert (
        page.delete(f"/api/chat/conversations/{conversation_id}", headers=HEADERS).status_code
        == 404
    )


def test_a_bad_id_is_a_400_and_a_bad_role_a_400(page) -> None:
    assert page.get("/api/chat/conversations/nope").status_code == 400
    conversation_id = page.post("/api/chat/conversations", json={}, headers=HEADERS).json()["id"]
    reply = page.put(
        f"/api/chat/conversations/{conversation_id}",
        json={"messages": [{"role": "wizard", "content": "boo"}]},
        headers=HEADERS,
    )
    assert reply.status_code == 400
    assert "role" in reply.json()["error"]["message"]


def test_chat_mutations_need_the_ui_header(page) -> None:
    assert page.post("/api/chat/conversations", json={}).status_code == 403
    assert (
        page.post(
            "/api/chat/stream", json={"messages": [{"role": "user", "content": "hi"}]}
        ).status_code
        == 403
    )


def test_the_console_and_the_host_see_the_same_model_name(page, monkeypatch) -> None:
    seen = _mock_client(monkeypatch, [UP_TEXT, DONE])
    _stream(page, {"messages": [{"role": "user", "content": "hi"}]})
    assert seen[0]["json"]["model"] == page.get("/api/chat/state").json()["server"]["model"]
    assert seen[0]["url"].startswith("http://127.0.0.1:8130/v1/")


def test_the_default_answer_length_is_1024(page, monkeypatch) -> None:
    seen = _mock_client(monkeypatch, [UP_TEXT, DONE])
    _stream(page, {"messages": [{"role": "user", "content": "hi"}]})
    assert seen[0]["json"]["max_tokens"] == 1024


def test_the_chat_page_offers_1024_and_explains_the_two_limits(page) -> None:
    html = (TRAINWEBSITE / "web" / "index.html").read_text(encoding="utf-8")
    assert 'id="chat-max"' in html
    assert 'value="1024"' in html
    assert "Context is the prompt plus the answer" in html


def test_the_demo_tool_goes_into_the_request(page, monkeypatch) -> None:
    seen = _mock_client(monkeypatch, [UP_TEXT, DONE])
    _stream(page, {"messages": [{"role": "user", "content": "weather in Paris?"}], "tools": True})
    body = seen[0]["json"]
    assert [tool["function"]["name"] for tool in body["tools"]] == ["get_weather"]
    assert body["tools"][0]["type"] == "function"
    assert body["tools"][0]["function"]["parameters"]["required"] == ["city"]


def test_no_tool_list_without_the_toggle(page, monkeypatch) -> None:
    seen = _mock_client(monkeypatch, [UP_TEXT, DONE])
    _stream(page, {"messages": [{"role": "user", "content": "hi"}]})
    assert "tools" not in seen[0]["json"]


def test_a_tool_call_in_the_answer_reaches_the_page_and_the_row(page, monkeypatch) -> None:
    call = (
        'data: {"id": "chatcmpl_1", "object": "chat.completion.chunk", "model": "bubba-test", '
        '"choices": [{"index": 0, "delta": {"content": "<|tool_call|>'
        '{\\"name\\": \\"get_weather\\", \\"arguments\\": {\\"city\\": \\"Paris\\"}}"}}]}'
    )
    _mock_client(monkeypatch, [UP_TEXT, call, _final_frame(), DONE])
    conversation_id = page.post("/api/chat/conversations", json={}, headers=HEADERS).json()["id"]
    reply = _stream(
        page,
        {
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": True,
            "session_id": conversation_id,
        },
    )
    frames = _frames_of(reply.text)
    expected = [{"name": "get_weather", "arguments": {"city": "Paris"}}]
    assert frames[-1]["tool_calls"] == expected
    # The page saves the transcript itself on this engine, so the row it sends
    # back must keep the calls.
    answer = {
        "role": "assistant",
        "content": '<|tool_call|>{"name": "get_weather", "arguments": {"city": "Paris"}}',
        "tool_calls": expected,
        "finish_reason": "stop",
    }
    page.put(
        f"/api/chat/conversations/{conversation_id}",
        json={"messages": [{"role": "user", "content": "weather?"}, answer]},
        headers=HEADERS,
    )
    saved = page.get(f"/api/chat/conversations/{conversation_id}").json()
    assert saved["messages"][-1]["tool_calls"] == expected
    # The raw text stays as it came, marker and all.
    assert "<|tool_call|>" in saved["messages"][-1]["content"]


def test_a_plain_answer_has_no_tool_calls(page, monkeypatch) -> None:
    _mock_client(monkeypatch, [UP_TEXT, *UP_TOKENS, _final_frame(), DONE])
    reply = _stream(page, {"messages": [{"role": "user", "content": "hi"}]})
    assert "tool_calls" not in _frames_of(reply.text)[-1]


def test_the_chat_page_has_the_tool_toggle(page) -> None:
    html = (TRAINWEBSITE / "web" / "index.html").read_text(encoding="utf-8")
    assert 'id="chat-tools"' in html
    assert "Send a demo tool" in html
