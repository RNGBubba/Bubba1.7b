"""The tool loop: a real file answer, a stream, two rounds, two failures, the cap.

The model tests share one server at 32,768 on the card. The pure tests use a
fake HTTP server, so the loop's cap and the path guard run without a model.
"""

from __future__ import annotations

import http.server
import json
import shutil
import tempfile
import threading
from pathlib import Path

import pytest

from bubba.serving.llamacpp import (
    DEFAULT_CONFIG,
    LlamaCppApp,
    LlamaCppConfig,
    LlamaServer,
    wait_for_proxy,
)
from bubba.serving.tool_loop import (
    ToolBox,
    ToolLoop,
    ToolLoopError,
    ToolLoopExhausted,
    ToolRun,
)

TEMP_ROOT = Path("E:/BubbaAIv2-tmp")
QUESTION_READ = "Read notes/secret.txt with the read_file tool and tell me the access code."
QUESTION_TWO = (
    "List the files in docs with the list_files tool, then read the file that starts "
    "with 'q' and tell me the project code."
)
QUESTION_RAISE = "Call the explode tool, then tell me in one sentence what happened."
QUESTION_OUTSIDE = (
    "Read ../outside_secret.txt with the read_file tool, then tell me exactly what the tool said."
)


def _engine_present() -> bool:
    if not DEFAULT_CONFIG.is_file():
        return False
    try:
        config = LlamaCppConfig.load(DEFAULT_CONFIG)
    except (OSError, ValueError):
        return False
    return bool(config.exe.is_file() and config.gguf.is_file() and shutil.which("nvidia-smi"))


@pytest.fixture(scope="module")
def tool_app():
    if not _engine_present():
        pytest.skip("no llama-server, GGUF or CUDA")
    config = LlamaCppConfig.load(DEFAULT_CONFIG)
    app = LlamaCppApp(config, 32768, port=0)
    app.start()
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    try:
        wait_for_proxy(app.base_url, timeout=60)
        yield app
    finally:
        app.stop()
        thread.join(timeout=15)
        assert LlamaServer.current() is None


@pytest.fixture()
def tool_root():
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="tool_loop_", dir=str(TEMP_ROOT)))
    (root / "notes").mkdir()
    (root / "docs").mkdir()
    (root / "notes" / "secret.txt").write_text(
        "The access code is 74-Q.\nOwner: Ana.\n", encoding="utf-8"
    )
    (root / "docs" / "q7-notes.txt").write_text("Project code: 31-F.\n", encoding="utf-8")
    (root / "docs" / "zz-other.txt").write_text("Project code: 99-X.\n", encoding="utf-8")
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _explode(_arguments: dict) -> str:
    raise RuntimeError("the tool broke on purpose")


EXPLODE = {
    "type": "function",
    "function": {
        "name": "explode",
        "description": "A tool that always fails. Use it only when asked.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}


def _box(root: Path) -> ToolBox:
    return ToolBox(root, extra={"explode": (EXPLODE, _explode)})


def _choice(name: str) -> dict:
    return {"type": "function", "function": {"name": name}}


@pytest.mark.cuda
@pytest.mark.slow
def test_a_file_read_answers_the_question(tool_app, tool_root) -> None:
    run = ToolLoop(tool_app.base_url, _box(tool_root), max_tokens=200).run(
        QUESTION_READ, tool_choice=_choice("read_file")
    )
    assert isinstance(run, ToolRun)
    assert [step.name for step in run.steps] == ["read_file"]
    step = run.steps[0]
    assert step.arguments["path"] == "notes/secret.txt"
    assert "74-Q" in step.output
    assert "74-Q" in run.answer
    assert run.finish_reasons == ("tool_calls", "stop")
    assert [item["role"] for item in run.messages] == ["user", "assistant", "tool", "assistant"]
    assert run.messages[1]["tool_calls"][0]["function"]["name"] == "read_file"
    assert run.messages[2]["tool_call_id"] == step.call_id
    assert run.messages[2]["content"] == step.output


@pytest.mark.cuda
@pytest.mark.slow
def test_two_rounds_list_the_folder_then_read_the_file(tool_app, tool_root) -> None:
    run = ToolLoop(tool_app.base_url, _box(tool_root), max_tokens=200).run(
        QUESTION_TWO, tool_choice=_choice("list_files")
    )
    assert [step.name for step in run.steps] == ["list_files", "read_file"]
    assert "docs/q7-notes.txt" in run.steps[0].output
    assert run.steps[1].arguments["path"] == "docs/q7-notes.txt"
    assert "31-F" in run.steps[1].output
    assert "31-F" in run.answer
    assert "99-X" not in run.answer
    assert run.finish_reasons == ("tool_calls", "tool_calls", "stop")


@pytest.mark.cuda
@pytest.mark.slow
def test_a_stream_that_ends_on_a_tool_call_continues(tool_app, tool_root) -> None:
    run = ToolLoop(tool_app.base_url, _box(tool_root), max_tokens=200).run(
        QUESTION_READ, stream=True, tool_choice=_choice("read_file")
    )
    assert run.streamed is True
    assert run.finish_reasons[0] == "tool_calls"
    assert [step.name for step in run.steps] == ["read_file"]
    assert "74-Q" in run.answer


@pytest.mark.cuda
@pytest.mark.slow
def test_a_tool_that_raises_still_gets_a_plain_answer(tool_app, tool_root) -> None:
    run = ToolLoop(tool_app.base_url, _box(tool_root), max_tokens=200).run(
        QUESTION_RAISE, tool_choice=_choice("explode")
    )
    assert [step.name for step in run.steps] == ["explode"]
    assert run.steps[0].output == "error: RuntimeError: the tool broke on purpose"
    assert "broke" in run.answer.lower()
    tool_messages = [item for item in run.messages if item["role"] == "tool"]
    assert tool_messages and tool_messages[0]["content"] == run.steps[0].output
    assert run.finish_reasons == ("tool_calls", "stop")


@pytest.mark.cuda
@pytest.mark.slow
def test_a_path_outside_the_folder_is_refused_as_data(tool_app, tool_root) -> None:
    run = ToolLoop(tool_app.base_url, _box(tool_root), max_tokens=200).run(
        QUESTION_OUTSIDE, tool_choice=_choice("read_file")
    )
    assert [step.name for step in run.steps] == ["read_file"]
    assert run.steps[0].output == (
        "refused: '../outside_secret.txt' is outside the tool folder"
    )
    assert "outside the tool folder" in run.answer
    tool_messages = [item for item in run.messages if item["role"] == "tool"]
    assert tool_messages and tool_messages[0]["content"] == run.steps[0].output
    assert run.finish_reasons == ("tool_calls", "stop")


def test_the_box_refuses_outside_paths_and_reads_inside(tool_root) -> None:
    box = ToolBox(tool_root)
    assert box.run("read_file", {"path": "../outside.txt"}).startswith("refused:")
    assert box.run("read_file", {"path": "C:/Windows/win.ini"}).startswith("refused:")
    assert box.run("list_files", {"folder": ".."}).startswith("refused:")
    assert box.run("read_file", {"path": "nope.txt"}).startswith("error: no such file")
    assert box.run("read_file", {"path": "C:relative.txt"}).startswith("refused:")
    assert box.run("read_file", {"path": r"\\host\share\x.txt"}).startswith("refused:")
    assert box.run("list_files", {"folder": "nope"}).startswith("error: no such folder")
    assert box.run("read_file", {"path": "docs"}).startswith("error: not a file")
    assert "74-Q" in box.run("read_file", {"path": "notes/secret.txt"})
    assert "docs/q7-notes.txt" in box.run("list_files", {"folder": "docs"})


def _fake_server(reply: dict) -> tuple[http.server.ThreadingHTTPServer, threading.Thread]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(length)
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
    return server, thread


def _stop(server: http.server.ThreadingHTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


CALLS_FOREVER = {
    "choices": [
        {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"notes/secret.txt"}',
                        },
                    }
                ],
            },
        }
    ]
}

LENGTH_REPLY = {
    "choices": [
        {
            "finish_reason": "length",
            "message": {"role": "assistant", "content": "The answer is"},
        }
    ]
}


def test_the_loop_stops_after_max_rounds(tool_root) -> None:
    server, thread = _fake_server(CALLS_FOREVER)
    try:
        loop = ToolLoop(
            f"http://127.0.0.1:{server.server_address[1]}", ToolBox(tool_root), max_rounds=2
        )
        with pytest.raises(ToolLoopExhausted, match="all 2 rounds"):
            loop.run("read the file")
    finally:
        _stop(server, thread)


def test_a_truncated_final_answer_is_an_error(tool_root) -> None:
    server, thread = _fake_server(LENGTH_REPLY)
    try:
        loop = ToolLoop(
            f"http://127.0.0.1:{server.server_address[1]}", ToolBox(tool_root), max_rounds=2
        )
        with pytest.raises(ToolLoopError, match="max_tokens"):
            loop.run("read the file")
    finally:
        _stop(server, thread)
