"""The server-side Chat stop: one session, one live stream, one cancel.

The page used to abort only its own fetch.  These tests prove the server keeps
the stream in a registry, the stop route finds it by session id (so a reloaded
page still can), the partial assistant text is saved with ``stopped: true``,
and the next turn runs normally.  One extra test closes a real socket upstream
and checks that the loop ends and the socket sees the close.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import tempfile
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import site_api, site_tools
from app.main import app

PAGE = Path(__file__).resolve().parents[1] / "web" / "site" / "pages.js"
TEST_ROOT = Path("E:/BubbaAIv2-test-tmp/pytest-chat-stop")
TEST_ROOT.mkdir(parents=True, exist_ok=True)
HEADERS = {"X-TrainWebsite": "1"}


class Request:
    headers = {"x-trainwebsite": "1"}


def _server() -> dict:
    return {
        "running": True,
        "state": "running",
        "engine": "llamacpp",
        "model_id": "m1",
        "port": 8000,
        "proxy_url": "http://127.0.0.1:8000",
        "context": 8192,
    }


@pytest.fixture()
def client(monkeypatch):
    root = Path(tempfile.mkdtemp(prefix="chat-stop-", dir=TEST_ROOT))
    monkeypatch.setenv("BUBBA_SITE_DATA", str(root / "site"))
    monkeypatch.setenv("BUBBA_SITE_STANDIN", "1")
    monkeypatch.setattr(site_api, "serve_status", _server)
    monkeypatch.setattr(site_tools, "ready", lambda server: None)
    site_api._ACTIVE_STREAMS.clear()
    with TestClient(app) as api:
        yield api
    site_api._ACTIVE_STREAMS.clear()
    shutil.rmtree(root, ignore_errors=True)


def _session(api: TestClient) -> str:
    created = api.post("/api/v2/chat/sessions", headers=HEADERS, json={"title": "stop"})
    assert created.status_code == 201, created.text
    return created.json()["id"]


def _start_stream(session: str, events) -> tuple[threading.Thread, list[str]]:
    """Run the real route body in a thread, without a TestClient portal."""

    chunks: list[str] = []
    response = site_api.chat_stream(
        session,
        Request(),
        {"content": "write a long answer", "tools": True, "max_tokens": 256},
    )

    async def consume() -> None:
        async for chunk in response.body_iterator:
            chunks.append(chunk.decode("utf-8", "replace") if isinstance(chunk, bytes) else str(chunk))

    def run() -> None:
        asyncio.run(consume())

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, chunks


def test_the_stop_route_stops_the_live_stream_and_keeps_the_partial_text(client, monkeypatch) -> None:
    def slow_events(question, *, server, max_tokens, temperature, stop=None, project_id="default"):
        yield "token", "The partial "
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if stop is not None and stop.is_set():
                yield "stopped", None
                return
            time.sleep(0.02)
        yield "done", {"answer": "too late", "steps": [], "finish_reasons": ["stop"]}

    monkeypatch.setattr(site_tools, "stream_events", slow_events)
    session = _session(client)
    thread, chunks = _start_stream(session, slow_events)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        live = client.get(f"/api/v2/chat/sessions/{session}/stream").json()
        if live["active"]:
            break
        time.sleep(0.01)
    assert live["active"] is True

    stopped = client.post(f"/api/v2/chat/sessions/{session}/stop", headers=HEADERS)
    assert stopped.status_code == 200, stopped.text
    assert stopped.json()["stopped"] is True
    assert stopped.json()["finished"] is True
    thread.join(timeout=3)
    assert not thread.is_alive()

    text = "".join(chunks)
    assert "event: token" in text
    assert "event: stopped" in text
    saved = client.get(f"/api/v2/chat/sessions/{session}").json()
    assert [message["role"] for message in saved["messages"]] == ["user", "assistant"]
    answer = saved["messages"][-1]
    assert answer["content"] == "The partial "
    assert answer["stopped"] is True
    assert "Stopped" in answer["stop_reason"]
    assert client.get(f"/api/v2/chat/sessions/{session}/stream").json()["active"] is False


def test_a_new_page_request_can_stop_the_stream_and_the_next_turn_works(client, monkeypatch) -> None:
    def slow_events(question, *, server, max_tokens, temperature, stop=None, project_id="default"):
        yield "token", "first half"
        while stop is not None and not stop.is_set():
            time.sleep(0.02)
        yield "stopped", None

    monkeypatch.setattr(site_tools, "stream_events", slow_events)
    session = _session(client)
    thread, _chunks = _start_stream(session, slow_events)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and not client.get(f"/api/v2/chat/sessions/{session}/stream").json()["active"]:
        time.sleep(0.01)
    assert client.get(f"/api/v2/chat/sessions/{session}/stream").json()["active"] is True

    # A fresh request is what a reloaded page makes; the registry is server-side.
    stopped = client.post(f"/api/v2/chat/sessions/{session}/stop", headers=HEADERS)
    assert stopped.status_code == 200, stopped.text
    thread.join(timeout=3)

    def finished_events(question, *, server, max_tokens, temperature, stop=None, project_id="default"):
        yield "token", "second answer"
        yield "done", {"answer": "second answer", "steps": [], "finish_reasons": ["stop"]}

    monkeypatch.setattr(site_tools, "stream_events", finished_events)
    with client.stream(
        "POST",
        f"/api/v2/chat/sessions/{session}/stream",
        headers=HEADERS,
        json={"content": "next question", "tools": True},
    ) as reply:
        assert reply.status_code == 200, reply.text
        body = "".join(reply.iter_text())
    assert "event: done" in body
    saved = client.get(f"/api/v2/chat/sessions/{session}").json()
    assert saved["messages"][-1]["content"] == "second answer"
    assert saved["messages"][-1].get("stopped") is None


def test_a_stopped_tool_turn_keeps_serving_memory_marker(client, monkeypatch) -> None:
    """A tool turn stopped mid-answer must save the ids serving already used."""

    marker = {
        "available": True,
        "used": [{"id": "rec_toolstop", "source": "raw-src", "kind": "semantic"}],
        "reason": "",
        "sourced": None,
    }
    monkeypatch.setattr(site_api, "_chat_memory_state", lambda server: (True, ""))

    def events(question, *, server, max_tokens, temperature, stop=None, project_id="default"):
        yield "memory", marker
        yield "token", "The partial tool answer "
        while stop is not None and not stop.is_set():
            time.sleep(0.02)
        yield "stopped", {"memory": marker}

    monkeypatch.setattr(site_tools, "stream_events", events)
    session = _session(client)
    response = site_api.chat_stream(
        session,
        Request(),
        {"content": "use memory", "tools": True, "memory": True, "max_tokens": 128},
    )
    chunks: list[str] = []

    async def consume() -> None:
        async for chunk in response.body_iterator:
            chunks.append(chunk.decode("utf-8", "replace") if isinstance(chunk, bytes) else str(chunk))

    thread = threading.Thread(target=lambda: asyncio.run(consume()), daemon=True)
    thread.start()
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if client.get(f"/api/v2/chat/sessions/{session}/stream").json()["active"]:
            break
        time.sleep(0.01)
    assert client.post(f"/api/v2/chat/sessions/{session}/stop", headers=HEADERS).status_code == 200
    thread.join(timeout=3)
    assert not thread.is_alive()
    saved = client.get(f"/api/v2/chat/sessions/{session}").json()
    answer = saved["messages"][-1]
    assert answer["content"] == "The partial tool answer "
    assert answer["stopped"] is True
    assert answer["memory"]["used"][0]["id"] == "rec_toolstop"
    assert answer["memory"]["used"][0]["source"] == "raw-src"
    assert "rec_toolstop" in "".join(chunks)


def test_the_page_uses_the_server_stop_and_the_reload_status() -> None:
    source = PAGE.read_text(encoding="utf-8")
    assert "/chat/sessions/" in source and "/stop" in source
    assert "event: stopped" in source or "kind === 'stopped'" in source
    assert "live.active" in source
    assert "A reply is still generating on the server" in source
    assert "The reply did not finish" in source
    assert "Stopped. The partial reply is saved." in source


def test_a_stop_that_races_a_clean_finish_does_not_claim_a_stop(client, monkeypatch) -> None:
    token_sent = threading.Event()
    release_done = threading.Event()

    def finishes_after_the_stop(question, *, server, max_tokens, temperature, stop=None, project_id="default"):
        yield "token", "a clean answer"
        token_sent.set()
        release_done.wait(3)
        yield "done", {"answer": "a clean answer", "steps": [], "finish_reasons": ["stop"]}

    monkeypatch.setattr(site_tools, "stream_events", finishes_after_the_stop)
    session = _session(client)
    thread, _chunks = _start_stream(session, finishes_after_the_stop)
    assert token_sent.wait(3)

    result: dict = {}
    stopper = threading.Thread(
        target=lambda: result.update(site_api.chat_stop(session, Request(), None)),
        daemon=True,
    )
    stopper.start()
    time.sleep(0.1)
    release_done.set()
    stopper.join(timeout=3)
    thread.join(timeout=3)
    assert result["stopped"] is False
    assert result["finished"] is True
    assert "finished before the stop" in result["message"]
    saved = client.get(f"/api/v2/chat/sessions/{session}").json()
    assert saved["messages"][-1]["content"] == "a clean answer"
    assert saved["messages"][-1].get("stopped") is None


def test_a_stop_after_the_stream_ended_is_a_plain_404(client) -> None:
    session = _session(client)
    response = client.post(f"/api/v2/chat/sessions/{session}/stop", headers=HEADERS)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_stream"


def test_stop_returns_in_seconds_when_the_no_tools_stream_never_sends_a_token(client, monkeypatch) -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    release = threading.Event()

    def serve() -> None:
        conn, _ = listener.accept()
        try:
            conn.recv(65536)
            conn.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            )
            release.wait(8)
        finally:
            conn.close()
            listener.close()

    threading.Thread(target=serve, daemon=True).start()
    server = {
        "running": True, "state": "running", "engine": "llamacpp", "model_id": "m1",
        "port": port, "context": 8192,
    }
    monkeypatch.setattr(site_api, "serve_status", lambda: server)
    session = _session(client)
    response = site_api.chat_stream(
        session, Request(), {"content": "never answer", "tools": False, "memory": False},
    )
    thread = threading.Thread(target=lambda: asyncio.run(_consume(response)), daemon=True)
    thread.start()
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if client.get(f"/api/v2/chat/sessions/{session}/stream").json()["active"]:
            break
        time.sleep(0.01)
    assert client.get(f"/api/v2/chat/sessions/{session}/stream").json()["active"] is True

    started = time.monotonic()
    stopped = client.post(f"/api/v2/chat/sessions/{session}/stop", headers=HEADERS)
    elapsed = time.monotonic() - started
    release.set()
    thread.join(timeout=3)
    assert stopped.status_code == 200, stopped.text
    assert stopped.json()["stopped"] is True
    assert stopped.json()["finished"] is True
    print(f"measured stalled-stream Stop: {elapsed:.3f}s")
    assert elapsed < 3.0, f"Stop took {elapsed:.2f}s"
    saved = client.get(f"/api/v2/chat/sessions/{session}").json()
    assert saved["messages"][-1]["stopped"] is True


async def _consume(response) -> None:
    async for _chunk in response.body_iterator:
        pass


def test_the_loop_closes_a_real_upstream_socket_when_stop_is_set(monkeypatch) -> None:
    """A real HTTP socket, not a mock: stop must end the read and close it."""

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    seen_close = threading.Event()
    seen_request = threading.Event()

    def serve_one() -> None:
        conn, _ = listener.accept()
        try:
            conn.settimeout(5)
            request = b""
            while b"\r\n\r\n" not in request:
                piece = conn.recv(4096)
                if not piece:
                    return
                request += piece
            seen_request.set()
            conn.sendall(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
            )
            chunk = b'data: {"choices":[{"delta":{"content":"one"},"finish_reason":null}]}\n\n'
            conn.sendall(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            try:
                while True:
                    if conn.recv(1024) == b"":
                        seen_close.set()
                        break
            except OSError:
                # A timeout is not a close; leave the event clear so the test
                # fails when the model-side socket stayed open.
                pass
        finally:
            conn.close()

    server_thread = threading.Thread(target=serve_one, daemon=True)
    server_thread.start()
    folder = Path(tempfile.mkdtemp(prefix="chat-socket-", dir=TEST_ROOT))
    monkeypatch.setattr(site_tools, "_check_ready", lambda server: None)
    monkeypatch.setattr(site_tools, "folder", lambda: folder)
    stop = threading.Event()
    kinds: list[tuple[str, object]] = []
    try:
        for kind, value in site_tools.stream_events(
            "hello",
            server={"engine": "llamacpp", "proxy_url": f"http://127.0.0.1:{port}"},
            max_tokens=16,
            temperature=0.0,
            stop=stop,
        ):
            kinds.append((kind, value))
            if kind == "token":
                stop.set()
        assert any(kind == "token" for kind, _ in kinds), kinds
        assert kinds[-1][0] == "stopped", kinds
        assert seen_request.wait(2)
        assert seen_close.wait(3), "the model-side socket did not see the close"
    finally:
        stop.set()
        listener.close()
        shutil.rmtree(folder, ignore_errors=True)
