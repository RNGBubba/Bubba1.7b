"""Helpers shared by the serving tests.

``engine_present`` is the one check for the real llama.cpp path: the config,
the exe, the GGUF and an NVIDIA driver. ``fake_server`` is one scripted
OpenAI-shaped fake, so a test does not need its own HTTP handler.
"""

from __future__ import annotations

import http.server
import json
import shutil
import threading
from typing import Any

from bubba.serving.llamacpp import DEFAULT_CONFIG, LlamaCppConfig


def engine_present() -> bool:
    if not DEFAULT_CONFIG.is_file():
        return False
    try:
        config = LlamaCppConfig.load(DEFAULT_CONFIG)
    except (OSError, ValueError):
        return False
    return bool(config.exe.is_file() and config.gguf.is_file() and shutil.which("nvidia-smi"))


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
