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
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest
from serving_helpers import (
    chat,
    engine_present,
    pid_alive,
    port_free,
    require_free_card,
)

from bubba.serving.llamacpp import (
    DEFAULT_CONFIG,
    RUNTIME,
    AlreadyRunning,
    ContextRefused,
    LlamaCppApp,
    LlamaCppConfig,
    LlamaServer,
    StartupFailed,
    free_port,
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
            "alias": "bubba",
            "model_name": "Bubba 1.7B",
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
    assert command[command.index("--alias") + 1] == "bubba"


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


# -- tool calls -------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name, for example Paris"},
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit",
                    },
                },
                "required": ["location", "unit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get the current time in a timezone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA timezone, for example Europe/Paris",
                    }
                },
                "required": ["timezone"],
                "additionalProperties": False,
            },
        },
    },
]
TOOL_QUESTION = "What is the weather in Paris right now? Use the get_weather tool in celsius."


def _tool_payload(choice: object, *, stream: bool) -> dict:
    return {
        "messages": [{"role": "user", "content": TOOL_QUESTION}],
        "tools": TOOLS,
        "tool_choice": choice,
        "temperature": 0,
        "max_tokens": 160,
        "stream": stream,
    }


# -- the real engine ---------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(not engine_present(), reason="no llama-server, GGUF or CUDA")
def test_one_real_answer_and_a_second_start_is_refused() -> None:
    require_free_card()
    config = LlamaCppConfig.load(DEFAULT_CONFIG)
    app = LlamaCppApp(config, 4096, port=0)
    try:
        app.start()
    except AlreadyRunning as exc:
        pytest.skip(f"another llama-server holds the card: {exc}")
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

        status, body = chat(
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
@pytest.mark.skipif(not engine_present(), reason="no llama-server, GGUF or CUDA")
def test_a_busy_proxy_port_leaves_no_model_running() -> None:
    require_free_card()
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
@pytest.mark.skipif(not engine_present(), reason="no llama-server, GGUF or CUDA")
def test_stop_without_a_serve_loop_does_not_hang() -> None:
    require_free_card()
    config = LlamaCppConfig.load(DEFAULT_CONFIG)
    app = LlamaCppApp(config, 4096, port=0)
    try:
        app.start()
    except AlreadyRunning as exc:
        pytest.skip(f"another llama-server holds the card: {exc}")
    child_pid = app.manager.process.pid
    child_port = app.manager.port
    started = time.perf_counter()
    app.stop()
    assert time.perf_counter() - started < 20
    assert pid_alive(child_pid) is False
    assert port_free(config.host, child_port) is True
    assert LlamaServer.current() is None
    assert app.manager.is_running() is False


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(not engine_present(), reason="no llama-server, GGUF or CUDA")
def test_a_hard_parent_kill_leaves_no_llama_server() -> None:
    require_free_card()
    config = LlamaCppConfig.load(DEFAULT_CONFIG)
    port = free_port(config.host)
    log_dir = Path(tempfile.mkdtemp(prefix="serving_stop_", dir="E:/BubbaAIv2-tmp"))
    log_path = log_dir / "cli.log"
    settings = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    settings["memory_root"] = None
    temp_config = log_dir / "serving-llamacpp.json"
    temp_config.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    proc: subprocess.Popen | None = None
    child_pid = 0
    child_port = 0
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "bubba.serving",
                "--engine",
                "llamacpp",
                "--config",
                str(temp_config),
                "--port",
                str(port),
                "--max-model-len",
                "4096",
            ],
            cwd=str(Path(__file__).parents[1]),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        wait_for_proxy(f"http://127.0.0.1:{port}", timeout=60)
        state = LlamaServer.current() or {}
        child_pid = int(state.get("pid") or 0)
        child_port = int(state.get("port") or 0)
        assert child_pid and child_port
        assert pid_alive(child_pid) is True
        proc.terminate()
        proc.wait(timeout=20)
        deadline = time.time() + 15
        while time.time() < deadline and pid_alive(child_pid):
            time.sleep(0.2)
        assert pid_alive(child_pid) is False, f"llama-server {child_pid} survived"
        assert port_free(config.host, child_port) is True
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        if child_pid and pid_alive(child_pid):
            subprocess.run(
                ["taskkill", "/PID", str(child_pid), "/T", "/F"],
                check=False,
                capture_output=True,
                timeout=20,
            )
        state_path = RUNTIME / "server.json"
        if child_pid and (LlamaServer.current() or {}).get("pid") == child_pid:
            try:
                state_path.unlink()
            except OSError:
                pass
        shutil.rmtree(log_dir, ignore_errors=True)


def _connection(base_url: str, timeout: float) -> http.client.HTTPConnection:
    host, port = base_url.rsplit(":", 1)[0].split("//")[-1], base_url.rsplit(":", 1)[1]
    return http.client.HTTPConnection(host, int(port), timeout=timeout)


def _post(base_url: str, payload: dict, timeout: float = 300.0) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    connection = _connection(base_url, timeout)
    try:
        connection.request(
            "POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"}
        )
        reply = connection.getresponse()
        return reply.status, json.loads(reply.read().decode("utf-8"))
    finally:
        connection.close()


@pytest.mark.cuda
@pytest.mark.slow
@pytest.mark.skipif(not engine_present(), reason="no llama-server, GGUF or CUDA")
def test_a_tool_call_comes_back_parsed_and_tool_choice_is_enforced() -> None:
    require_free_card()
    config = LlamaCppConfig.load(DEFAULT_CONFIG)
    app = LlamaCppApp(config, 8192, port=0)
    try:
        app.start()
    except AlreadyRunning as exc:
        pytest.skip(f"another llama-server holds the card: {exc}")
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    try:
        wait_for_proxy(app.base_url, timeout=60)
        forced = {"type": "function", "function": {"name": "get_weather"}}
        status, body = _post(app.base_url, _tool_payload(forced, stream=False))
        assert status == 200, body
        choice = body["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        calls = choice["message"].get("tool_calls") or []
        assert len(calls) == 1, calls
        assert calls[0]["function"]["name"] == "get_weather", calls
        arguments = json.loads(calls[0]["function"]["arguments"])
        assert arguments["location"].lower() == "paris", arguments
        assert arguments["unit"] == "celsius", arguments

        streamed = _stream_tool_call(app.base_url, _tool_payload(forced, stream=True))
        assert streamed["done"] is True
        assert streamed["finish_reason"] == "tool_calls"
        assert len(streamed["calls"]) == 1, streamed
        call = streamed["calls"][0]
        assert call["name"] == "get_weather", call
        streamed_args = json.loads(call["arguments"])
        assert streamed_args["location"].lower() == "paris", streamed_args
        assert streamed_args["unit"] == "celsius", streamed_args

        # The server enforces the named function: the question asks for weather,
        # tool_choice names the clock, and the clock is what comes back.
        wrong = {"type": "function", "function": {"name": "get_time"}}
        status, body = _post(app.base_url, _tool_payload(wrong, stream=False))
        assert status == 200, body
        choice = body["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        calls = choice["message"].get("tool_calls") or []
        assert calls and calls[0]["function"]["name"] == "get_time", calls
        assert isinstance(json.loads(calls[0]["function"]["arguments"]), dict)

        # "required" forces a parsed call; "none" refuses it and leaves text.
        status, body = _post(app.base_url, _tool_payload("required", stream=False))
        assert status == 200, body
        choice = body["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        calls = choice["message"].get("tool_calls") or []
        assert calls and calls[0]["function"]["name"] == "get_weather", calls

        status, body = _post(app.base_url, _tool_payload("none", stream=False))
        assert status == 200, body
        choice = body["choices"][0]
        assert choice["finish_reason"] == "stop"
        assert not choice["message"].get("tool_calls")
        assert "<tool_call>" in (choice["message"].get("content") or "")
    finally:
        app.stop()
        thread.join(timeout=15)
    assert LlamaServer.current() is None


def _stream_tool_call(base_url: str, payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    connection = _connection(base_url, timeout=300)
    calls: dict[int, dict[str, str]] = {}
    finish: str | None = None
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
            choice = (chunk.get("choices") or [{}])[0]
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            for part in (choice.get("delta") or {}).get("tool_calls") or []:
                slot = calls.setdefault(part.get("index", 0), {"name": "", "arguments": ""})
                function = part.get("function") or {}
                if function.get("name"):
                    slot["name"] += function["name"]
                if function.get("arguments"):
                    slot["arguments"] += function["arguments"]
    finally:
        connection.close()
    return {"done": done, "finish_reason": finish, "calls": [calls[key] for key in sorted(calls)]}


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
