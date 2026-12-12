"""The llama.cpp engine: the switch, the GGUF guard, and the chat frame shape.

No GPU, no network: the child is never started and httpx is mocked.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import httpx
import pytest

TRAINWEBSITE = Path(__file__).resolve().parents[1]
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import chat, llamacpp, serving  # noqa: E402
from fastapi import HTTPException  # noqa: E402


@pytest.fixture()
def manager(tmp_path: Path, monkeypatch) -> serving.ServingManager:
    monkeypatch.setattr(serving, "STATE_PATH", tmp_path / "serving.json")
    monkeypatch.setattr(serving, "LOG_PATH", tmp_path / "serving.log")
    return serving.ServingManager()


def test_the_default_engine_is_pytorch(manager: serving.ServingManager) -> None:
    assert manager.status()["engine"] == "pytorch"
    assert manager.status()["engine_label"].startswith("PyTorch")


def test_switching_the_engine_is_saved(manager: serving.ServingManager) -> None:
    manager.set_engine("llamacpp")
    assert serving.ServingManager().status()["engine"] == "llamacpp"
    manager.set_engine("pytorch")
    assert manager.status()["engine"] == "pytorch"


def test_switching_is_refused_while_running(manager: serving.ServingManager, monkeypatch) -> None:
    monkeypatch.setattr(manager, "_alive", lambda: True)
    with pytest.raises(HTTPException) as caught:
        manager.set_engine("llamacpp")
    assert caught.value.status_code == 409
    assert "stop the running server" in caught.value.detail


def test_a_bad_engine_name_is_refused(manager: serving.ServingManager) -> None:
    with pytest.raises(HTTPException) as caught:
        manager.set_engine("tensorrt")
    assert caught.value.status_code == 400


def test_a_gguf_must_exist_and_not_be_on_c(manager: serving.ServingManager, tmp_path: Path) -> None:
    with pytest.raises(HTTPException) as caught:
        manager.set_gguf(str(tmp_path / "missing.gguf"))
    assert caught.value.status_code == 400
    with pytest.raises(HTTPException) as caught:
        manager.set_gguf("C:/Users/someone/model.gguf")
    assert caught.value.status_code == 400


def test_a_missing_gguf_never_breaks_the_model_list(
    manager: serving.ServingManager, tmp_path: Path
) -> None:
    before = manager.models()
    if not before["models"]:
        pytest.skip("no model folders in this checkout")
    manager._save(engine="llamacpp", model="bubba-7b-a1b", gguf=str(tmp_path / "gone.gguf"))
    after = manager.models()
    # The same models, whatever order the selected one moves to.
    assert sorted(item["folder"] for item in after["models"]) == sorted(
        item["folder"] for item in before["models"]
    )
    assert after["gguf_exists"] is False
    status = manager.status()
    assert status["gguf_exists"] is False
    assert status["gguf_stale_line"]


def test_an_older_gguf_is_reported_stale(tmp_path: Path) -> None:
    folder = tmp_path / "weights"
    folder.mkdir()
    weights = folder / "config.json"
    weights.write_text("{}", encoding="utf-8")
    gguf = tmp_path / "model-Q6_K.gguf"
    gguf.write_text("gguf", encoding="utf-8")
    old = 1_600_000_000
    os.utime(gguf, (old, old))
    facts = llamacpp.gguf_facts(gguf, folder)
    assert facts["gguf_exists"] is True
    assert facts["gguf_stale"] is True
    assert "older than the weights" in facts["gguf_stale_line"]
    new = weights.stat().st_mtime + 5
    os.utime(gguf, (new, new))
    assert llamacpp.gguf_facts(gguf, folder)["gguf_stale"] is False


def test_the_engine_label_names_the_file() -> None:
    plain = Path("F:/bubba-cache/gguf/bubba-7b-a1b-Q6_K.gguf")
    dated = Path("F:/bubba-cache/gguf/bubba-7b-a1b-Q6_K-2026-12-12.gguf")
    assert llamacpp.engine_label(plain, "Bubba 7B A1B") == "llama.cpp, Q6_K from Bubba 7B A1B"
    assert llamacpp.engine_label(dated, "Bubba 7B A1B") == "llama.cpp, Q6_K from Bubba 7B A1B"


def test_a_dated_gguf_is_found_before_the_plain_one(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(llamacpp, "GGUF_HOME", tmp_path)
    plain = tmp_path / "bubba-7b-a1b-Q6_K.gguf"
    plain.write_text("old", encoding="utf-8")
    # No dated file yet: the plain name is the fallback, so a machine that has
    # never rebuilt still finds its model.
    assert llamacpp.default_gguf("bubba-7b-a1b") == plain
    dated = tmp_path / "bubba-7b-a1b-Q6_K-2026-12-12.gguf"
    dated.write_text("new", encoding="utf-8")
    assert llamacpp.default_gguf("bubba-7b-a1b") == dated


class Turn:
    temperature = 0.0
    max_tokens = 64
    use_memory = False
    remember = False


class Request:
    async def is_disconnected(self) -> bool:
        return False


def _frames(reply: bytes, monkeypatch) -> list[dict]:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=reply, headers={"Content-Type": "text/event-stream"})

    monkeypatch.setattr(
        chat, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def run() -> list[dict]:
        info = {
            "base_url": "http://127.0.0.1:9999/v1",
            "model": "bubba-7b-a1b",
            "memory": True,
            "engine": "llamacpp",
        }
        messages = [{"role": "user", "content": "hello"}]
        rows: list[dict] = []
        async for raw in chat._llamacpp_frames(info, Turn(), messages, Request(), ""):
            text = raw.decode("utf-8").strip()
            if text.startswith("data: ") and text != "data: [DONE]":
                rows.append(json.loads(text[6:]))
        return rows

    return asyncio.run(run())


def _chunk(text: str, done: bool = False) -> bytes:
    payload = {
        "id": "x",
        "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {} if done else {"content": text}, "finish_reason": None}
        ],
    }
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


def test_the_chat_frames_keep_the_openai_shape(monkeypatch) -> None:
    reply = _chunk("Hi") + _chunk(" there") + b"data: [DONE]\n\n"
    rows = _frames(reply, monkeypatch)
    assert [row["choices"][0]["delta"].get("content") for row in rows[:-1]] == ["Hi", " there"]
    last = rows[-1]
    assert last["object"] == "chat.completion.chunk"
    assert last["choices"][0]["finish_reason"] == "stop"
    assert "only the PyTorch engine" in last["jspace"]["error"]
    assert last["usage"]["completion_tokens"] == 2
    assert last["timings"]["decode_ms"] >= 0
    assert last["memory"]["used"] is False


def test_a_broken_upstream_says_so_and_ends(monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no server", request=request)

    monkeypatch.setattr(
        chat, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def run() -> list[str]:
        info = {
            "base_url": "http://127.0.0.1:9999/v1",
            "model": "m",
            "memory": False,
            "engine": "llamacpp",
        }
        out: list[str] = []
        async for raw in chat._llamacpp_frames(
            info, Turn(), [{"role": "user", "content": "x"}], Request(), ""
        ):
            out.append(raw.decode("utf-8"))
        return out

    rows = asyncio.run(run())
    assert any("llama-server" in row for row in rows)


# ------------------------------------------------- the window, trims and failures


class Sending:
    """A Run that keeps the request body llama-server was sent."""

    def __init__(self) -> None:
        self.body: dict | None = None


def _run_turn(reply: bytes, monkeypatch, *, rows: list | None = None, info: dict | None = None):
    """Send one turn through the adapter and return (frames, request body)."""

    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=reply, headers={"Content-Type": "text/event-stream"})

    monkeypatch.setattr(
        chat, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def run() -> list[dict]:
        base = {
            "base_url": "http://127.0.0.1:9999/v1",
            "model": "bubba-7b-a1b",
            "memory": True,
            "engine": "llamacpp",
            "max_model_len": 4096,
        }
        base.update(info or {})
        out: list[dict] = []
        async for raw in chat._llamacpp_frames(
            base, Turn(), rows or [{"role": "user", "content": "hello"}], Request(), ""
        ):
            text = raw.decode("utf-8").strip()
            if text.startswith("data: ") and text != "data: [DONE]":
                out.append(json.loads(text[6:]))
        return out

    return asyncio.run(run()), seen


def test_a_prompt_that_fits_is_sent_whole(monkeypatch) -> None:
    frames, sent = _run_turn(_chunk("Hi") + b"data: [DONE]\n\n", monkeypatch)
    last = frames[-1]
    assert last["error"] is None
    assert "trim_line" not in last["memory"]
    assert sent["messages"] == [{"role": "user", "content": "hello"}]
    assert sent["max_tokens"] <= 4096 - chat.WINDOW_RESERVE


def test_a_long_prompt_is_trimmed_to_the_window(monkeypatch) -> None:
    history = [
        {"role": "user", "content": "old question " * 1200},
        {"role": "assistant", "content": "old answer " * 1200},
        {"role": "user", "content": "the real question " * 60},
    ]
    frames, sent = _run_turn(_chunk("Hi") + b"data: [DONE]\n\n", monkeypatch, rows=history)
    last = frames[-1]
    assert last["memory"]["trim_line"]
    assert "trimmed to fit the 4096-token window" in last["memory"]["trim_line"]
    prompt = sum(chat._estimate_tokens(item["content"]) for item in sent["messages"])
    assert prompt + sent["max_tokens"] + chat.WINDOW_RESERVE <= 4096
    assert sent["messages"][-1]["content"].endswith("the real question ")


def test_an_engine_error_is_shown_and_kept(monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500, json={"error": {"message": "the prompt is too long for this window"}}
        )

    monkeypatch.setattr(
        chat, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )

    async def run() -> list[dict]:
        info = {
            "base_url": "http://127.0.0.1:9999/v1",
            "model": "m",
            "memory": False,
            "engine": "llamacpp",
        }
        out: list[dict] = []
        async for raw in chat._llamacpp_frames(
            info, Turn(), [{"role": "user", "content": "x"}], Request(), ""
        ):
            text = raw.decode("utf-8").strip()
            if text.startswith("data: ") and text != "data: [DONE]":
                out.append(json.loads(text[6:]))
        return out

    frames = asyncio.run(run())
    last = frames[-1]
    assert last["error"]["message"] == "the prompt is too long for this window"
    assert last["memory"]["used"] is False


def test_a_stream_cut_mid_answer_keeps_what_arrived(monkeypatch) -> None:
    reply = _chunk("The first half, ") + _chunk("then it stopped")
    frames, _ = _run_turn(reply, monkeypatch)
    assert [row["choices"][0]["delta"].get("content") for row in frames[:-1]] == [
        "The first half, ",
        "then it stopped",
    ]
    last = frames[-1]
    assert last["error"]["message"] == "the answer ended before it finished"
    assert last["usage"]["completion_tokens"] == 2


def test_a_failed_turn_is_written_back_to_the_chat(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(chat, "CHAT_DIR", tmp_path)
    (tmp_path / "abc123abc123.json").write_text(
        json.dumps(
            {
                "id": "abc123abc123",
                "title": "New chat",
                "messages": [{"role": "user", "content": "the question"}],
            }
        ),
        encoding="utf-8",
    )
    answer = {"role": "assistant", "content": "half an", "error": "the connection broke"}
    chat.store.append_assistant("abc123abc123", "the question", answer)
    saved = json.loads((tmp_path / "abc123abc123.json").read_text(encoding="utf-8"))
    assert [item["role"] for item in saved["messages"]] == ["user", "assistant"]
    assert saved["messages"][-1]["content"] == "half an"
    assert saved["messages"][-1]["error"] == "the connection broke"
