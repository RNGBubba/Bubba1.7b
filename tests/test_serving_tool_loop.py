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
from serving_helpers import engine_present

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
    validate_arguments,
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


@pytest.fixture(scope="module")
def tool_app():
    if not engine_present():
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


def _scripted_server(
    replies: list[dict],
) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, list[dict]]:
    """One reply per request, and every request body kept for assertions."""

    seen: list[dict] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            seen.append(json.loads(self.rfile.read(length) or b"{}"))
            reply = replies[min(len(seen) - 1, len(replies) - 1)]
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


FINAL_REPLY = {
    "choices": [
        {
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Both results are in."},
        }
    ]
}

TWO_CALLS_REPLY = {
    "choices": [
        {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-a",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"notes/secret.txt"}',
                        },
                    },
                    {
                        "id": "call-b",
                        "type": "function",
                        "function": {
                            "name": "list_files",
                            "arguments": '{"folder":"docs"}',
                        },
                    },
                ],
            },
        }
    ]
}


def test_every_call_in_one_message_runs_in_order(tool_root) -> None:
    """Two calls in one assistant message: both run, in order, each with its id."""

    server, thread, seen = _scripted_server([TWO_CALLS_REPLY, FINAL_REPLY])
    try:
        run = ToolLoop(
            f"http://127.0.0.1:{server.server_address[1]}", ToolBox(tool_root), max_rounds=2
        ).run("read the note and list the docs")
    finally:
        _stop(server, thread)

    assert [step.call_id for step in run.steps] == ["call-a", "call-b"]
    assert [step.name for step in run.steps] == ["read_file", "list_files"]
    assert "74-Q" in run.steps[0].output
    assert "docs/q7-notes.txt" in run.steps[1].output
    assert run.answer == "Both results are in."
    assert len(seen) == 2, "the loop must ask once after the whole list, not once per call"
    assert seen[0]["tool_choice"] == "auto"
    tool_messages = [message for message in seen[1]["messages"] if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == ["call-a", "call-b"]
    assert [message["content"] for message in tool_messages] == [
        run.steps[0].output,
        run.steps[1].output,
    ]


BAD_ARGUMENTS_REPLY = {
    "choices": [
        {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "bad-1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    },
                    {
                        "id": "bad-2",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": '{"path": 5}'},
                    },
                    {
                        "id": "bad-3",
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": '{"path":"notes/secret.txt","mode":"r"}',
                        },
                    },
                ],
            },
        }
    ]
}

RETRY_REPLY = {
    "choices": [
        {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "good-1",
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


def test_arguments_are_checked_before_the_tool_runs(tool_root) -> None:
    """A bad call is refused as data; the tool is untouched; the model may retry."""

    server, thread, seen = _scripted_server([BAD_ARGUMENTS_REPLY, RETRY_REPLY, FINAL_REPLY])
    try:
        run = ToolLoop(
            f"http://127.0.0.1:{server.server_address[1]}", ToolBox(tool_root), max_rounds=3
        ).run("read the note")
    finally:
        _stop(server, thread)

    assert [step.call_id for step in run.steps] == ["bad-1", "bad-2", "bad-3", "good-1"]
    assert [step.output for step in run.steps[:3]] == [
        "refused: arguments do not match the schema: path is required",
        "refused: arguments do not match the schema: path must be a string",
        "refused: arguments do not match the schema: mode is not a known argument",
    ]
    assert "74-Q" not in "".join(step.output for step in run.steps[:3])
    assert "74-Q" in run.steps[3].output, "the corrected call must still run"
    assert run.answer == "Both results are in."
    assert len(seen) == 3, "three bad calls go back in one message, then one retry"
    refused = [message for message in seen[1]["messages"] if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in refused] == ["bad-1", "bad-2", "bad-3"]
    assert all(message["content"].startswith("refused:") for message in refused)


NON_OBJECT_REPLY = {
    "choices": [
        {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "null-1",
                        "type": "function",
                        "function": {"name": "explode", "arguments": "null"},
                    },
                    {
                        "id": "array-1",
                        "type": "function",
                        "function": {"name": "explode", "arguments": "[]"},
                    },
                ],
            },
        }
    ]
}


def test_non_object_arguments_never_reach_a_tool(tool_root) -> None:
    """A tool with no required keys must not run on ``null`` or ``[]``."""

    server, thread, seen = _scripted_server([NON_OBJECT_REPLY, FINAL_REPLY])
    try:
        run = ToolLoop(
            f"http://127.0.0.1:{server.server_address[1]}", _box(tool_root), max_rounds=2
        ).run("explode")
    finally:
        _stop(server, thread)

    refused = "refused: arguments do not match the schema: arguments must be a JSON object"
    assert [step.output for step in run.steps] == [refused, refused]
    assert not any("broke" in step.output for step in run.steps)
    assert len(seen) == 2


def test_validate_arguments_names_the_field_and_the_reason(tool_root) -> None:
    schema = ToolBox(tool_root).schema_for("read_file")
    assert schema is not None
    assert validate_arguments({"path": "notes/secret.txt"}, schema) is None
    assert validate_arguments({}, schema) == "path is required"
    assert validate_arguments({"path": 5}, schema) == "path must be a string"
    assert validate_arguments({"path": "x", "mode": "r"}, schema) == (
        "mode is not a known argument"
    )
    enum_schema = {
        "type": "object",
        "properties": {"unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["unit"],
        "additionalProperties": False,
    }
    assert validate_arguments({"unit": "celsius"}, enum_schema) is None
    assert validate_arguments({"unit": "kelvin"}, enum_schema) == (
        "unit must be one of celsius, fahrenheit"
    )


@pytest.mark.cuda
@pytest.mark.slow
def test_the_model_chooses_the_tool_without_a_forced_choice(tool_app, tool_root) -> None:
    """No ``tool_choice``: both file questions, three times each.

    The site may use ``auto`` only if every one of these six runs picks the
    right tool with the right arguments. A failure here makes the rule "force
    the first call, then auto"; it is not a lucky single run.
    """

    loop = ToolLoop(tool_app.base_url, _box(tool_root), max_tokens=200)
    for attempt in range(3):
        run = loop.run(QUESTION_READ)
        assert [step.name for step in run.steps] == ["read_file"], f"read run {attempt + 1}"
        assert run.steps[0].arguments["path"] == "notes/secret.txt", f"read run {attempt + 1}"
        assert "74-Q" in run.answer, f"read run {attempt + 1}"
    for attempt in range(3):
        run = loop.run(QUESTION_TWO)
        assert [step.name for step in run.steps] == ["list_files", "read_file"], (
            f"two-round run {attempt + 1}: {[step.name for step in run.steps]}"
        )
        assert run.steps[0].arguments["folder"] == "docs", f"two-round run {attempt + 1}"
        assert run.steps[1].arguments["path"] == "docs/q7-notes.txt", f"two-round run {attempt + 1}"
        assert "31-F" in run.answer, f"two-round run {attempt + 1}"
