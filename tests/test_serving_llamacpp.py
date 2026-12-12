"""The llama.cpp path: the flags, the context bounds, one real answer, one refusal.

The pure tests build a config from temporary files, so they need no card and no
GGUF. The real test starts llama-server on the machine's GGUF, asks one
question through the proxy and proves a second start is refused. It runs in the
project's own venv, which has no torch: this path must not import it.
"""

from __future__ import annotations

import http.client
import json
import shutil
import socket
import threading
import time
from pathlib import Path

import pytest

from bubba.serving.llamacpp import (
    DEFAULT_CONFIG,
    AlreadyRunning,
    ContextRefused,
    LlamaCppApp,
    LlamaCppConfig,
    LlamaServer,
    StartupFailed,
    wait_for_proxy,
)


def _fake_config(tmp_path: Path) -> LlamaCppConfig:
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"fake")
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"fake")
    template = tmp_path / "chat.jinja"
    template.write_text("{{ messages }}", encoding="utf-8")
    return LlamaCppConfig.from_dict(
        {
            "exe": str(exe),
            "gguf": str(gguf),
            "chat_template_file": str(template),
            "alias": "lfm3",
            "model_name": "LFM3 1.7B",
            "context": 8192,
            "min_context": 4096,
            "max_context": 262144,
            "warn_above": 32768,
            "n_gpu_layers": 999,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
            "flash_attn": "on",
            "slots": 1,
            "cache_idle_slots": True,
            "jinja": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "seed": 42,
            "host": "127.0.0.1",
            "port": 8090,
        }
    )


def test_the_command_carries_the_proven_flags(tmp_path: Path) -> None:
    config = _fake_config(tmp_path)
    command = config.command(8192, port=8123)
    text = " ".join(command)
    assert command[0] == str(config.exe)
    assert f"-m {config.gguf}" in text
    assert "-ngl 999" in text
    assert "-ctk q8_0" in text and "-ctv q8_0" in text
    assert "-fa on" in text
    assert "-np 1" in text
    assert "--cache-idle-slots" in command
    assert "--jinja" in command
    assert "--chat-template-file" in text
    assert "--chat-template-kwargs" in command
    assert '"enable_thinking":false' in text
    assert command[command.index("-c") + 1] == "8192"
    assert command[command.index("--port") + 1] == "8123"
    assert command[command.index("--alias") + 1] == "lfm3"


def test_context_inside_the_range_is_allowed_and_the_top_is_only_a_warning(
    tmp_path: Path,
) -> None:
    config = _fake_config(tmp_path)
    assert config.check_context(4096) == []
    warning = config.check_context(262144)
    assert warning and "long context" in warning[0]
    with pytest.raises(ContextRefused, match="at least"):
        config.check_context(4095)
    with pytest.raises(ContextRefused, match="at most"):
        config.check_context(262145)


@pytest.mark.skipif(not DEFAULT_CONFIG.is_file(), reason="no llama.cpp config file")
def test_the_shipped_config_selects_the_llama_cpp_engine() -> None:
    data = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    assert data["engine"] == "llamacpp"
    assert data["slots"] == 1
    assert data["cache_type_k"] == "q8_0" and data["cache_type_v"] == "q8_0"
    assert data["cache_idle_slots"] is True
    assert data["jinja"] is True
    assert data["n_gpu_layers"] >= 24
    assert 4096 <= data["context"] <= 262144


# -- the real engine ---------------------------------------------------------


def _engine_present() -> bool:
    if not DEFAULT_CONFIG.is_file():
        return False
    try:
        config = LlamaCppConfig.load(DEFAULT_CONFIG)
    except (OSError, ValueError):
        return False
    return bool(config.exe.is_file() and config.gguf.is_file() and shutil.which("nvidia-smi"))


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(not _engine_present(), reason="no llama-server, GGUF or CUDA")
def test_one_real_answer_and_a_second_start_is_refused() -> None:
    config = LlamaCppConfig.load(DEFAULT_CONFIG)
    app = LlamaCppApp(config, 4096, port=0)
    app.start()
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    try:
        health = wait_for_proxy(app.base_url, timeout=60)
        assert health["status"] == "ok"
        assert health["engine"] == "llamacpp"
        assert health["max_model_len"] == 4096
        assert "--cache-idle-slots" in health["result"]["command"]
        assert health["result"]["context"] == 4096
        assert health["result"]["pid"]

        status, body = _chat(
            app.base_url,
            "What is the capital of France? Answer in one sentence.",
            max_tokens=48,
        )
        assert status == 200, body
        answer = body["choices"][0]["message"]["content"]
        assert "Paris" in answer, answer
        timings = body.get("timings") or {}
        assert timings.get("prompt_per_second", 0) > 0
        assert timings.get("predicted_per_second", 0) > 0

        # One server at a time: the second start is refused before any spawn.
        second = LlamaServer(config, 4096)
        with pytest.raises(AlreadyRunning, match="already running"):
            second.start()

        pieces, done = _stream(app.base_url, "Say hello in five words.", max_tokens=16)
        assert done is True
        assert pieces.strip()
    finally:
        app.stop()
        thread.join(timeout=15)
    assert LlamaServer.current() is None


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(not _engine_present(), reason="no llama-server, GGUF or CUDA")
def test_a_busy_proxy_port_leaves_no_model_running() -> None:
    config = LlamaCppConfig.load(DEFAULT_CONFIG)
    holder = socket.socket()
    holder.bind((config.host, 0))
    holder.listen(1)
    busy = holder.getsockname()[1]
    app = LlamaCppApp(config, 4096, port=busy)
    try:
        with pytest.raises(StartupFailed, match="not free"):
            app.start()
    finally:
        holder.close()
    assert LlamaServer.current() is None
    assert app.manager.is_running() is False


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(not _engine_present(), reason="no llama-server, GGUF or CUDA")
def test_stop_without_a_serve_loop_does_not_hang() -> None:
    config = LlamaCppConfig.load(DEFAULT_CONFIG)
    app = LlamaCppApp(config, 4096, port=0)
    app.start()
    started = time.perf_counter()
    app.stop()
    assert time.perf_counter() - started < 20
    assert LlamaServer.current() is None
    assert app.manager.is_running() is False


def _connection(base_url: str, timeout: float) -> http.client.HTTPConnection:
    host, port = base_url.rsplit(":", 1)[0].split("//")[-1], base_url.rsplit(":", 1)[1]
    return http.client.HTTPConnection(host, int(port), timeout=timeout)


def _chat(base_url: str, question: str, *, max_tokens: int) -> tuple[int, dict]:
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": question}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        }
    ).encode("utf-8")
    connection = _connection(base_url, timeout=300)
    try:
        connection.request(
            "POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"}
        )
        reply = connection.getresponse()
        return reply.status, json.loads(reply.read().decode("utf-8"))
    finally:
        connection.close()


def _stream(base_url: str, question: str, *, max_tokens: int) -> tuple[str, bool]:
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": question}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
        }
    ).encode("utf-8")
    connection = _connection(base_url, timeout=300)
    pieces: list[str] = []
    done = False
    try:
        connection.request(
            "POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"}
        )
        reply = connection.getresponse()
        assert reply.status == 200
        for raw in reply:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                done = True
                break
            chunk = json.loads(data)
            assert "error" not in chunk, chunk
            delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content"):
                pieces.append(delta["content"])
    finally:
        connection.close()
    return "".join(pieces), done
