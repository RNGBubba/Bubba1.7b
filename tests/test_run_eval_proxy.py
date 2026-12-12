"""The GGUF transport's score, collapse record and exit code, with a fake server.

No card and no model: ``run_eval.main`` talks to a loopback server that returns
canned answers, so the same ``score``, ``_finish`` and report fields the real
GGUF run uses are tested every time.
"""

from __future__ import annotations

import http.server
import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_eval_proxy_under_test", ROOT / "scripts" / "run_eval.py"
)
assert SPEC is not None and SPEC.loader is not None
run_eval = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = run_eval
SPEC.loader.exec_module(run_eval)


class _Proxy:
    """A llama-server stand-in: /props plus one chat reply per POST."""

    def __init__(self, answer) -> None:
        self.answer = answer
        self.requests = 0
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _reply(self, status: int, payload: dict) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/props":
                    self._reply(200, {"chat_template": "fake template"})
                elif self.path == "/health":
                    self._reply(200, {"status": "ok"})
                else:
                    self._reply(404, {})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                owner.requests += 1
                prompt = str((body.get("messages") or [{}])[-1].get("content") or "")
                self._reply(
                    200,
                    {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": owner.answer(prompt)},
                            }
                        ]
                    },
                )

            def log_message(self, *_args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture()
def proxy_factory():
    servers: list[_Proxy] = []

    def make(answer) -> _Proxy:
        proxy = _Proxy(answer)
        servers.append(proxy)
        return proxy

    try:
        yield make
    finally:
        for proxy in servers:
            proxy.stop()


def _items(tmp_path: Path) -> Path:
    path = tmp_path / "eval.jsonl"
    rows = [
        {
            "id": "t1",
            "area": "reasoning",
            "prompt": "answer alpha",
            "max_words": 10,
            "check": {"kind": "contains_all", "all": ["alpha"]},
        },
        {
            "id": "t2",
            "area": "reasoning",
            "prompt": "answer beta",
            "max_words": 10,
            "check": {"kind": "contains_all", "all": ["Paris"]},
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _run(proxy: _Proxy, tmp_path: Path) -> tuple[int, dict]:
    out = tmp_path / "report.json"
    code = run_eval.main(
        [
            "--base-url",
            proxy.url,
            "--eval",
            str(_items(tmp_path)),
            "--out",
            str(out),
            "--greedy",
            "--seeds",
            "42",
        ]
    )
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_a_punctuation_run_inside_an_answer_is_not_a_collapse() -> None:
    assert run_eval._collapse_text("print('-' * 40)") is None
    assert run_eval._collapse_text("The line is:\n" + "-" * 40 + "\nDone.") is None
    assert run_eval._collapse_text("-" * 40) is not None


def test_a_five_word_phrase_repeated_four_times_is_a_collapse() -> None:
    phrase = "the same five words here"
    assert run_eval._collapse_text(" ".join([phrase] * 4)) is not None
    assert run_eval._collapse_text(" ".join([phrase] * 3)) is None


def test_a_collapsed_proxy_answer_is_a_failed_item_and_exit_1(tmp_path: Path, proxy_factory) -> None:
    proxy = proxy_factory(
        lambda prompt: " Paris" + "#" * 30 if "beta" in prompt else "alpha"
    )
    code, report = _run(proxy, tmp_path)

    assert code == 1
    assert report["model"] == "llama.cpp proxy"
    assert report["score"] == 1
    assert report["total"] == 2
    assert report["collapsed"] == 1
    assert report["passes"][0]["collapsed"] == 1
    assert report["collapse_failures"][0]["id"] == "t2"
    assert "repeated" in report["collapse_failures"][0]["reason"]
    assert report["failures"][0]["id"] == "t2"
    assert report["failures"][0]["reasons"] == ["collapsed"]
    assert report["wall_s"] >= 0
    assert report["per_item_s"] >= 0
    assert proxy.requests == 2, "the run must continue after the collapsed item"


def test_a_clean_proxy_run_scores_and_returns_zero(tmp_path: Path, proxy_factory) -> None:
    proxy = proxy_factory(lambda prompt: "alpha" if "alpha" in prompt else "Paris")
    code, report = _run(proxy, tmp_path)

    assert code == 0
    assert report["score"] == 2
    assert report["total"] == 2
    assert report["collapsed"] == 0
    assert report["collapse_failures"] == []
    assert report["failures"] == []


def test_a_wrong_answer_is_a_miss_not_a_failed_run(tmp_path: Path, proxy_factory) -> None:
    proxy = proxy_factory(lambda _prompt: "gamma")
    code, report = _run(proxy, tmp_path)

    assert code == 0, "only a collapsed answer makes the run fail"
    assert report["score"] == 0
    assert report["collapsed"] == 0
    assert [row["id"] for row in report["failures"]] == ["t1", "t2"]
