"""Helpers shared by the serving tests.

``engine_present`` is the one check for the real llama.cpp path: the config,
the exe, the GGUF and an NVIDIA driver. ``fake_server`` is one scripted
OpenAI-shaped fake, so a test does not need its own HTTP handler.
"""

from __future__ import annotations

import http.client
import http.server
import json
import shutil
import socket
import subprocess
import threading
from typing import Any

import pytest

from bubba.serving.llamacpp import DEFAULT_CONFIG, LlamaCppConfig, LlamaServer


def engine_present() -> bool:
    if not DEFAULT_CONFIG.is_file():
        return False
    try:
        config = LlamaCppConfig.load(DEFAULT_CONFIG)
    except (OSError, ValueError):
        return False
    return bool(config.exe.is_file() and config.gguf.is_file() and shutil.which("nvidia-smi"))


def chat(
    base_url: str, question: str, *, max_tokens: int = 160, timeout: float = 300.0
) -> tuple[int, dict]:
    """One non-stream chat turn; the tests share this HTTP shape."""

    host, port = base_url.rsplit(":", 1)[0].split("//")[-1], int(base_url.rsplit(":", 1)[1])
    body = json.dumps(
        {
            "messages": [{"role": "user", "content": question}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        }
    ).encode("utf-8")
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        connection.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        reply = connection.getresponse()
        return reply.status, json.loads(reply.read())
    finally:
        connection.close()


def get_json(base_url: str, path: str, *, timeout: float = 30.0) -> tuple[int, dict]:
    """One GET; the health and state tests share it."""

    host, port = base_url.rsplit(":", 1)[0].split("//")[-1], int(base_url.rsplit(":", 1)[1])
    connection = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        connection.request("GET", path)
        reply = connection.getresponse()
        return reply.status, json.loads(reply.read())
    finally:
        connection.close()


def pid_alive(pid: int) -> bool:
    result = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return str(pid) in result.stdout and "No tasks" not in result.stdout


def port_free(host: str, port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex((host, port)) != 0


def serving_busy() -> bool:
    """True when any llama-server is on the card, ours or another owner's.

    The tests must not kill another owner's process and must not start a second
    model. A stale state file alone is not busy: the next start clears it.
    """

    state = LlamaServer.current() or {}
    try:
        pid = int(state.get("pid") or 0)
    except (TypeError, ValueError):
        pid = 0
    if pid and pid_alive(pid):
        return True
    result = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return "llama-server.exe" in result.stdout


def require_free_card() -> None:
    if serving_busy():
        pytest.skip("another llama-server is on the card; wait or use the fake server")


def fake_server(
    replies: dict[str, Any] | list[dict[str, Any]],
) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, list[dict[str, Any]]]:
    """One reply per request, and every request body kept for assertions.

    ``replies`` may be one dict (repeated for every request) or a list (the
    last reply is repeated after the list ends). The return is the server, its
    thread and the seen bodies.
    """

    script = replies if isinstance(replies, list) else [replies]
    seen: list[dict[str, Any]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            seen.append(json.loads(self.rfile.read(length) or b"{}"))
            reply = script[min(len(seen) - 1, len(script) - 1)]
            body = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, seen


def stop_server(server: http.server.ThreadingHTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)
