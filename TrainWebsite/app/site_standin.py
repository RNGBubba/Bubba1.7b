"""A test-only stand-in process for the rebuilt job state machine.

This is not a trainer and not a model server.  It exists so the break pass can
kill a real child, watch the heartbeat, and see the site report ``failed`` or
``stopped`` honestly without starting a training run.  Production start routes
only use it when ``BUBBA_SITE_STANDIN=1`` is set in the test environment.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _checkpoint(folder: Path, step: int) -> None:
    """A complete checkpoint, so the restart screen can list it and resume.

    The payload is not a real adapter; the path and the two files are what the
    site's checkpoint route checks.  A real trainer run is the only proof for
    the weights themselves.
    """

    root = folder / "checkpoints" / f"step_{step:06d}"
    root.mkdir(parents=True, exist_ok=True)
    (root / ".stand-in").write_text("test-only checkpoint\n", encoding="utf-8")
    (root / "adapter.safetensors").write_bytes(b"stand-in adapter")
    _write(root / "adapter.json", {"step": step, "stand_in": True})
    _write(root / "state.json", {"step": step, "stand_in": True})


def train(folder: Path, steps: int, delay: float) -> int:
    status = {"state": "running", "step": 0, "loss": None, "message": "stand-in running", "updated_at": time.time()}
    _write(folder / "status.json", status)
    metrics = folder / "metrics.jsonl"
    metrics.parent.mkdir(parents=True, exist_ok=True)
    for step in range(1, steps + 1):
        if (folder / "STOP").exists():
            _write(folder / "status.json", {**status, "state": "stopped", "message": "stand-in stopped", "updated_at": time.time()})
            return 3
        time.sleep(delay)
        loss = round(2.0 - step / max(steps, 1), 6)
        status.update({"step": step, "loss": loss, "message": "stand-in running", "updated_at": time.time()})
        _write(folder / "status.json", status)
        _checkpoint(folder, step)
        with metrics.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": step, "loss": loss}) + "\n")
    _write(folder / "status.json", {**status, "state": "completed", "message": "stand-in completed", "updated_at": time.time()})
    return 0


def serve(folder: Path, port: int) -> int:
    _write(
        folder / "status.json",
        {"state": "running", "message": "stand-in model server", "port": port, "updated_at": time.time()},
    )

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - stdlib name
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length) if length else b"{}"
            try:
                request = json.loads(body or b"{}")
            except ValueError:
                request = {}
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send_error(404)
                return
            text = "stand-in reply"
            messages = request.get("messages") if isinstance(request, dict) else None
            if isinstance(messages, list) and messages:
                content = messages[-1].get("content") if isinstance(messages[-1], dict) else ""
                if isinstance(content, str) and content:
                    text = f"stand-in: {content[:200]}"
            answer = {
                "id": "stand-in",
                "object": "chat.completion",
                "model": request.get("model") or "stand-in",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
            raw = json.dumps(answer).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, _format: str, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", int(port)), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--mode", choices=("train", "serve"), default="train")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--delay", type=float, default=0.1)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args(argv)
    folder = Path(args.dir)

    def _term(_sig: int, _frame: Any) -> None:
        _write(folder / "status.json", {"state": "stopped", "message": "terminated", "updated_at": time.time()})
        raise SystemExit(3)

    signal.signal(signal.SIGTERM, _term)
    if args.mode == "serve":
        return serve(folder, args.port)
    return train(folder, args.steps, args.delay)


if __name__ == "__main__":
    raise SystemExit(main())
