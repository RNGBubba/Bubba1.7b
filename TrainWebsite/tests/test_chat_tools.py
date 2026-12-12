"""The Chat tool switch and the page's tool steps, with no model card.

The real loop is proved in the serving tree; these tests prove the site's link
to it: the default, the stored switch, the folder refusal, the PyTorch line,
the request shape and the steps renderer.  One real card run is separate.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import config, site_api, site_llamacpp, site_tools
from app.main import app
from app.site_store import settings_path, update_settings

TEST_ROOT = Path("E:/BubbaAIv2-test-tmp/pytest-chat-tools")
TEST_ROOT.mkdir(parents=True, exist_ok=True)
HEADERS = {"X-TrainWebsite": "1"}
STEPS = [
    {
        "round": 1,
        "call_id": "call_1",
        "name": "list_files",
        "arguments": {"folder": "docs"},
        "output": "q7-notes.txt\nzz-other.txt",
    },
    {
        "round": 1,
        "call_id": "call_2",
        "name": "read_file",
        "arguments": {"path": "docs/q7-notes.txt"},
        "output": "Project code: 31-F.",
    },
]


@pytest.fixture()
def client(monkeypatch):
    root = Path(tempfile.mkdtemp(prefix="chat-tools-", dir=TEST_ROOT))
    monkeypatch.setenv("BUBBA_SITE_DATA", str(root / "site"))
    monkeypatch.setenv("BUBBA_SITE_STANDIN", "1")
    with TestClient(app) as api:
        yield api
    shutil.rmtree(root, ignore_errors=True)


def _llama(engine: str = "llamacpp") -> dict:
    return {
        "running": True,
        "state": "running",
        "engine": engine,
        "model_id": "m1",
        "port": 8000,
        "proxy_url": "http://127.0.0.1:8000",
        "context": 8192,
        "server_pid": 1234,
    }


def _session(client: TestClient) -> str:
    created = client.post("/api/v2/chat/sessions", headers=HEADERS, json={"title": "tools"})
    assert created.status_code == 201, created.text
    return created.json()["id"]


def test_the_tool_switch_is_on_by_default_and_names_its_folder(client) -> None:
    state = client.get("/api/v2/chat/tools").json()
    assert state["enabled"] is True
    assert state["requested"] is True
    assert state["proved"] is True
    assert Path(state["folder"]).name == "toolbox"
    assert state["folder_exists"] is True
    assert state["engine"] is None
    assert state["tools"] == ["list_files", "read_file"]
    assert "Start a llama.cpp server" in state["note"]


def test_the_tool_switch_survives_a_reload(client) -> None:
    off = client.put("/api/v2/chat/tools", headers=HEADERS, json={"enabled": False})
    assert off.status_code == 200, off.text
    assert off.json()["enabled"] is False
    assert client.get("/api/v2/chat/tools").json()["enabled"] is False
    on = client.put("/api/v2/chat/tools", headers=HEADERS, json={"enabled": True})
    assert on.status_code == 200, on.text
    assert on.json()["enabled"] is True
    assert client.get("/api/v2/chat/tools").json()["enabled"] is True
    stored = json.loads(settings_path().read_text(encoding="utf-8"))
    assert stored["chat"]["tools"] is True


def test_a_missing_tool_folder_is_refused_with_its_path(client) -> None:
    missing = TEST_ROOT / "missing-folder"
    shutil.rmtree(missing, ignore_errors=True)
    refused = client.put("/api/v2/chat/tools", headers=HEADERS, json={"folder": str(missing)})
    assert refused.status_code == 409, refused.text
    error = refused.json()["error"]
    assert error["code"] == "tool_folder_missing"
    assert str(missing) in error["message"]
    assert error["details"]["path"] == str(missing)
    assert client.get("/api/v2/chat/tools").json()["folder_exists"] is True


def test_a_c_drive_folder_is_refused(client) -> None:
    refused = client.put(
        "/api/v2/chat/tools", headers=HEADERS, json={"folder": "C:/Users/Public/tools"}
    )
    assert refused.status_code == 400, refused.text
    assert refused.json()["error"]["code"] == "c_drive"
    assert "E: or F:" in refused.json()["error"]["message"]


def test_a_c_drive_folder_from_the_settings_route_is_refused(client) -> None:
    update_settings({"chat": {"tool_folder": "C:/Users/Public/tools"}})
    refused = client.get("/api/v2/chat/tools")
    assert refused.status_code == 400, refused.text
    assert refused.json()["error"]["code"] == "c_drive"


def test_the_switch_refuses_to_turn_on_when_its_folder_is_gone(client) -> None:
    gone = TEST_ROOT / "gone-folder"
    shutil.rmtree(gone, ignore_errors=True)
    update_settings({"chat": {"tool_folder": str(gone)}})
    refused = client.put("/api/v2/chat/tools", headers=HEADERS, json={"enabled": True})
    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["code"] == "tool_folder_missing"
    assert str(gone) in refused.json()["error"]["message"]
    assert client.get("/api/v2/chat/tools").json()["enabled"] is False


def test_pytorch_says_tools_are_off_in_one_line(client, monkeypatch) -> None:
    monkeypatch.setattr(site_api, "serve_status", lambda: _llama("pytorch"))
    state = client.get("/api/v2/chat/tools").json()
    assert state["enabled"] is False
    assert state["engine"] == "pytorch"
    assert state["note"] == "Tools are off for the PyTorch engine. Switch to llama.cpp to use them."
    refused = client.put("/api/v2/chat/tools", headers=HEADERS, json={"enabled": True})
    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["code"] == "tools_off"


def test_a_failed_llama_record_does_not_claim_a_server_is_reading(client) -> None:
    state = site_tools.state({"running": False, "state": "failed", "engine": "llamacpp"})
    assert state["enabled"] is True
    assert state["engine"] == "llamacpp"
    assert "Start a llama.cpp server" in state["note"]
    assert "The model may read" not in state["note"]


def test_a_stream_with_no_model_is_refused_before_the_stream(client) -> None:
    session = _session(client)
    refused = client.post(
        f"/api/v2/chat/sessions/{session}/stream",
        headers=HEADERS,
        json={"content": "hello"},
    )
    assert refused.status_code == 409, refused.text
    assert refused.json()["error"]["code"] == "model_not_running"


def test_a_plain_answer_has_no_tool_steps(client, monkeypatch) -> None:
    monkeypatch.setattr(site_api, "_running_server", lambda: _llama())

    class Reply:
        status_code = 200
        text = ""

        def json(self):
            return {
                "choices": [{"message": {"content": "A plain answer."}}],
                "usage": {"total_tokens": 5},
            }

    monkeypatch.setattr(site_api.httpx, "post", lambda *args, **kwargs: Reply())
    session = _session(client)
    reply = client.post(
        f"/api/v2/chat/sessions/{session}/messages",
        headers=HEADERS,
        json={"content": "hello", "tools": False},
    )
    assert reply.status_code == 201, reply.text
    body = reply.json()
    assert body["message"]["content"] == "A plain answer."
    assert body["tool_steps"] == []
    assert "tool_steps" not in body["message"]


def test_a_tool_turn_saves_the_steps_the_arguments_and_the_answer(client, monkeypatch) -> None:
    monkeypatch.setattr(site_api, "_running_server", lambda: _llama())
    seen: dict = {}

    def fake_answer(question, *, server, max_tokens, temperature):
        seen.update(
            question=question, server=server, max_tokens=max_tokens, temperature=temperature
        )
        return "The project code is 31-F.", STEPS, ["stop"], {}

    monkeypatch.setattr(site_tools, "answer", fake_answer)
    session = _session(client)
    reply = client.post(
        f"/api/v2/chat/sessions/{session}/messages",
        headers=HEADERS,
        json={"content": "list docs and read q", "tools": True, "max_tokens": 256, "temperature": 0.2},
    )
    assert reply.status_code == 201, reply.text
    body = reply.json()
    assert body["message"]["content"] == "The project code is 31-F."
    assert body["message"]["tool_steps"] == STEPS
    assert body["tool_steps"] == STEPS
    assert seen["question"] == "list docs and read q"
    assert seen["server"]["engine"] == "llamacpp"
    assert seen["max_tokens"] == 256
    assert seen["temperature"] == 0.2
    saved = client.get(f"/api/v2/chat/sessions/{session}").json()
    assert saved["messages"][-1]["tool_steps"] == STEPS
    assert saved["model_id"] == "m1"


def test_a_plain_turn_saves_and_returns_the_serving_memory_marker(client, monkeypatch) -> None:
    """The non-stream route must use memory the same way the stream does."""

    marker = {
        "available": True,
        "used": [{"id": "rec_plain", "source": "raw-src", "kind": "semantic"}],
        "reason": "",
        "sourced": None,
    }
    monkeypatch.setattr(site_api, "_running_server", lambda: _llama())
    monkeypatch.setattr(site_api, "_chat_memory_state", lambda server: (True, ""))

    class Reply:
        status_code = 200
        text = ""
        headers = {"X-Bubba-Memory": json.dumps(marker)}

        def json(self):
            return {
                "choices": [{"message": {"content": "A stored answer."}}],
                "usage": {"total_tokens": 5},
            }

    monkeypatch.setattr(site_api.httpx, "post", lambda *args, **kwargs: Reply())
    session = _session(client)
    reply = client.post(
        f"/api/v2/chat/sessions/{session}/messages",
        headers=HEADERS,
        json={"content": "hello", "tools": False, "memory": True},
    )
    assert reply.status_code == 201, reply.text
    body = reply.json()
    assert body["message"]["memory"]["used"][0]["id"] == "rec_plain"
    assert body["memory"]["used"][0]["source"] == "raw-src"
    saved = client.get(f"/api/v2/chat/sessions/{session}").json()
    assert saved["messages"][-1]["memory"]["used"][0]["id"] == "rec_plain"


def test_a_tool_turn_returns_the_serving_memory_marker_without_streaming(client, monkeypatch) -> None:
    marker = {
        "available": True,
        "used": [{"id": "rec_toolplain", "source": "raw-src", "kind": "episodic"}],
        "reason": "",
        "sourced": None,
    }
    monkeypatch.setattr(site_api, "_running_server", lambda: _llama())
    monkeypatch.setattr(site_api, "_chat_memory_state", lambda server: (True, ""))

    def fake_answer(question, *, server, max_tokens, temperature):
        return "A tool answer.", STEPS, ["stop"], marker

    monkeypatch.setattr(site_tools, "answer", fake_answer)
    session = _session(client)
    reply = client.post(
        f"/api/v2/chat/sessions/{session}/messages",
        headers=HEADERS,
        json={"content": "read the docs", "tools": True, "memory": True},
    )
    assert reply.status_code == 201, reply.text
    body = reply.json()
    assert body["message"]["memory"]["used"][0]["id"] == "rec_toolplain"
    assert body["memory"]["used"][0]["kind"] == "episodic"


def test_the_stream_emits_the_tool_steps_before_the_done_event(client, monkeypatch) -> None:
    monkeypatch.setattr(site_api, "_running_server", lambda: _llama())

    def fake_events(question, *, server, max_tokens, temperature, stop=None, project_id="default"):
        yield "token", "The project "
        yield "tools", STEPS
        yield "done", {"answer": "The project code is 31-F.", "steps": STEPS, "finish_reasons": ["stop"]}

    monkeypatch.setattr(site_tools, "stream_events", fake_events)
    session = _session(client)
    with client.stream(
        "POST",
        f"/api/v2/chat/sessions/{session}/stream",
        headers=HEADERS,
        json={"content": "list docs and read q", "tools": True},
    ) as reply:
        assert reply.status_code == 200
        text = "".join(reply.iter_text())
    assert text.index("event: tools") < text.index("event: done")
    assert "event: token" in text
    done = json.loads(text.split("event: done\ndata: ", 1)[1].split("\n\n", 1)[0])
    assert done["tool_steps"] == STEPS
    assert done["message"]["content"] == "The project code is 31-F."
    saved = client.get(f"/api/v2/chat/sessions/{session}").json()
    assert saved["messages"][-1]["tool_steps"] == STEPS


def test_the_chat_page_asks_for_tools_and_shows_the_steps() -> None:
    source = (config.WEB / "site" / "pages.js").read_text(encoding="utf-8")
    assert "tools: !!B.chatTools" in source
    assert "B.api('/chat/tools')" in source
    assert "B.renderToolSteps = function renderToolSteps" in source
    assert "if (!Array.isArray(steps) || !steps.length) return '';" in source
    assert "step.arguments" in source and "step.output" in source
    assert "kind === 'tools'" in source
    assert "payload.tool_steps" in source
    assert "if (!saved)" in source
    assert "B.safe(() => B.pages.chat(), null)" in source
    assert "id=\"chat-tool-folder\"" in source
    serve = source.split("// ---------------------------------------------------------------------- Chat")[0]
    assert "tools on in Chat" in serve
    assert "engines.tool_calls" in serve
    assert "status.vram" in serve
    assert "read " in serve


def test_a_tool_stream_keeps_the_serving_header_before_its_first_token() -> None:
    """The stream must not wait for a done event to learn serving's marker."""

    class Reply:
        status = 200

        def getheader(self, name, default=None):
            if name.lower() == "x-bubba-memory":
                return json.dumps({"used": [{"id": "rec_header", "kind": "semantic"}]})
            return default

        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"one"},"finish_reason":null}]}\n\n'
            yield b"data: [DONE]\n\n"

        def close(self):
            return None

    seen: list[dict] = []
    reply = site_tools._TeeReply(Reply(), lambda piece: None, on_memory=seen.append)
    assert "".join(part.decode() for part in reply).count("one") == 1
    assert seen and seen[0]["used"][0]["id"] == "rec_header"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_the_evidence_lines_name_what_was_used_and_flag_an_unknown_id() -> None:
    pages = (config.WEB / "site" / "pages.js").read_text(encoding="utf-8")
    start = pages.index("B.renderMemoryUsed = function renderMemoryUsed")
    end = pages.index("B.pages.chat", start)
    renderer = pages[start:end]
    harness = TEST_ROOT / f"render-memory-{os.getpid()}.cjs"
    harness.write_text(
        "const B = { esc: (value) => String(value).replace(/[&<>\"']/g, (c) => "
        "({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;','\\'':'&#39;'}[c])) };\n"
        + renderer
        + "\nconst used=[{id:'rec_aaaaaaaaaaaaaaaa',project_id:'alpha',"
        "created_at:'2026-12-10T08:00:00Z',first_line:'The lighthouse code is ZX-41.',"
        "score:0.81,matched_terms:['lighthouse'],channels:['lexical'],"
        "check_status:'verified',checked_at:'2026-12-12T09:15:00Z',source_kind:'file'}];\n"
        "const bad = B.renderMemoryUsed({used}, 'It cites rec_bbbbbbbbbbbbbbbb.');\n"
        "if (!bad.includes('did not use') || !bad.includes('rec_bbbbbbbbbbbbbbbb')) process.exit(1);\n"
        "if (!bad.includes('rec_aaaaaaaaaaaaaaaa') || !bad.includes('project alpha')) process.exit(2);\n"
        "if (!bad.includes('match score 0.8100') || !bad.includes('checked against the file')) process.exit(3);\n"
        "const good = B.renderMemoryUsed({used}, 'It cites rec_aaaaaaaaaaaaaaaa.');\n"
        "if (good.includes('did not use')) process.exit(4);\n"
        "const none = B.renderMemoryUsed({used: []}, 'It cites rec_bbbbbbbbbbbbbbbb.');\n"
        "if (!none.includes('No memory records were used.') || !none.includes('answered from its weights.')) process.exit(5);\n"
        "if (!none.includes('rec_bbbbbbbbbbbbbbbb') || none.includes('Unsourced')) process.exit(6);\n"
        "const refused = B.renderMemoryUsed({used: [], refused: true}, 'I do not know.');\n"
        "if (!refused.includes('refused to answer')) process.exit(7);\n"
        "const phrase = B.renderMemoryUsed({used: []}, 'I cannot answer.');\n"
        "if (!phrase.includes('refused to answer')) process.exit(9);\n"
        "const old = B.renderMemoryUsed(null, 'I cannot answer.');\n"
        "if (!old.includes('No memory record list was saved') || old.includes('answered from its weights.')) process.exit(10);\n"
        "const only = B.renderMemoryUsed({used: [{id:'rec_dddddddddddddddd',matched_terms:['lighthouse'],"
        "channels:[],matched_only_subject:true}]}, 'The lighthouse code is ZX-41.');\n"
        "if (!only.includes('used only because it shares a subject word') || !only.includes('lighthouse')) process.exit(8);\n",
        encoding="utf-8",
    )
    try:
        done = subprocess.run(["node", str(harness)], capture_output=True, text=True, timeout=30)
    finally:
        harness.unlink(missing_ok=True)
    assert done.returncode == 0, done.stderr + done.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_the_memory_split_renders_the_store_counts_it_is_given() -> None:
    pages = (config.WEB / "site" / "pages.js").read_text(encoding="utf-8")
    start = pages.index("B.memoryCountText = function memoryCountText")
    end = pages.index("B.pages.memory", start)
    helper = pages[start:end]
    harness = TEST_ROOT / f"render-memory-counts-{os.getpid()}.cjs"
    harness.write_text(
        "const B = { num: (value) => Number(value).toLocaleString('en-US') };\n"
        + helper
        +         "\nconst one = B.memoryCountText({active_records: 223, superseded_records: 0, "
        "tombstones: 1, live_records: 223, procedures: 1, current_procedures: 1});\n"
        "if (one.active !== '223' || one.superseded !== '0' || one.tombstones !== '1' "
        "|| one.live !== '223' || one.procedures !== '1 current') process.exit(1);\n"
        "const two = B.memoryCountText({active_records: 5, superseded_records: 2, "
        "tombstones: 1, live_records: 7, procedures: 3, current_procedures: 2});\n"
        "if (two.superseded !== '2' || two.live !== '7' || two.procedures !== '2 current of 3') process.exit(2);\n"
        "const none = B.memoryCountText({});\n"
        "if (none.active !== 'not read' || none.superseded !== 'not read' "
        "|| none.tombstones !== 'not read' || none.procedures !== 'not read' "
        "|| none.live !== 'not read') process.exit(3);\n",
        encoding="utf-8",
    )
    try:
        done = subprocess.run(["node", str(harness)], capture_output=True, text=True, timeout=30)
    finally:
        harness.unlink(missing_ok=True)
    assert done.returncode == 0, done.stderr + done.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_the_steps_renderer_outputs_the_call_and_escapes_the_result() -> None:
    pages = (config.WEB / "site" / "pages.js").read_text(encoding="utf-8")
    start = pages.index("B.renderToolSteps = function renderToolSteps")
    end = pages.index("B.pages.chat", start)
    renderer = pages[start:end]
    harness = TEST_ROOT / f"render-steps-{os.getpid()}.cjs"
    harness.write_text(
        "const B = { esc: (value) => String(value).replace(/[&<>\"']/g, (c) => "
        "({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;','\\'':'&#39;'}[c])) };\n"
        + renderer
        + "\nconst html = B.renderToolSteps([{ round: 1, call_id: 'call_1', name: 'read_file', "
        "arguments: { path: 'docs/q7-notes.txt' }, output: 'Project code: 31-F.' }]);\n"
        "if (!html.includes('read_file') || !html.includes('docs/q7-notes.txt') "
        "|| !html.includes('31-F') || !html.includes('tool-step')) process.exit(1);\n"
        "if (B.renderToolSteps([]) !== '') process.exit(2);\n"
        "const unsafe = B.renderToolSteps([{ name: 'read_file', arguments: {}, "
        "output: '<script>x</script>' }]);\n"
        "if (unsafe.includes('<script>') || !unsafe.includes('&lt;script&gt;')) process.exit(3);\n",
        encoding="utf-8",
    )
    try:
        done = subprocess.run(
            ["node", str(harness)], capture_output=True, text=True, timeout=30
        )
    finally:
        harness.unlink(missing_ok=True)
    assert done.returncode == 0, done.stderr


def test_vram_prefers_the_servers_health_and_names_it(monkeypatch) -> None:
    monkeypatch.setattr(site_llamacpp, "nvidia_vram", lambda: (5 * 1024**3, "2026-12-12T04:00:00Z"))
    value = site_llamacpp.vram({"result": {"vram_bytes": 8 * 1024**3}})
    assert value["bytes"] == 8 * 1024**3
    assert value["text"] == "8.6 GB"
    assert value["source"] == "the server's /health"
    assert value["read_at"]


def test_vram_falls_back_to_nvidia_smi_with_its_read_time(monkeypatch) -> None:
    monkeypatch.setattr(site_llamacpp, "nvidia_vram", lambda: (6 * 1024**3, "2026-12-12T04:05:00Z"))
    value = site_llamacpp.vram({"result": {"status": "ok"}})
    assert value["bytes"] == 6 * 1024**3
    assert value["source"] == "nvidia-smi"
    assert value["read_at"] == "2026-12-12T04:05:00Z"
    assert "includes other programs" in value["detail"]


def test_vram_is_not_reported_never_zero(monkeypatch) -> None:
    monkeypatch.setattr(site_llamacpp, "nvidia_vram", lambda: (None, None))
    value = site_llamacpp.vram(None)
    assert value["bytes"] is None
    assert value["text"] == "not reported"
    assert value["source"] is None
    assert value["read_at"] is None
