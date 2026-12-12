"""Piece 3: the Start Server page, without starting a model.

``subprocess.Popen`` is replaced by a fake process, the port check says "free",
and ``/health`` answers nothing, so the tests are about the rules the page
promises: a bad folder is a plain 400, a second start is refused, a second model
stops the first, stop is safe twice, the status survives a dead server, and the
log tail is short and current.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, serving  # noqa: E402
from app.main import app  # noqa: E402

HEADERS = {"X-TrainWebsite": "1"}


class FakeProcess:
    """Stands in for ``Popen``: alive until the test kills it."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0


class Page:
    def __init__(self, manager, client, root: Path, models: dict[str, str]) -> None:
        self.manager = manager
        self.client = client
        self.root = root
        self.models = models
        self.started: list[list[str]] = []
        self.killed: list[int] = []
        # pid -> port: what each child process holds while it is alive.
        self.listeners: dict[int, int] = {}

    def hold_foreign_port(self, port: int) -> None:
        """A port some other program owns, not a child this console started."""

        self.listeners[-1] = port


@pytest.fixture()
def page(tmp_path, monkeypatch):
    exports = tmp_path / "exports"
    out = tmp_path / "TrainWebsite" / "exports"
    names = {"moe": "bubba-1_6b-v2-with-moe", "dev": "bubba-dev"}
    for name in names.values():
        folder = exports / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}", encoding="utf-8")
        (folder / "model.safetensors").write_bytes(b"x" * 4096)
    nested = out / "20260101-000000-abcd" / "merged-100"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text("{}", encoding="utf-8")
    (nested / "model.safetensors").write_bytes(b"y" * 2048)

    monkeypatch.setattr(config, "PROJECT", tmp_path)
    monkeypatch.setattr(config, "ROOT", tmp_path / "TrainWebsite")
    monkeypatch.setattr(config, "MODEL_ROOTS", [exports])
    monkeypatch.setattr(config, "OUT_EXPORTS", out)
    monkeypatch.setattr(config, "DATA", tmp_path / "TrainWebsite" / "data")
    monkeypatch.setattr(config, "LOGS", tmp_path / "TrainWebsite" / "logs")
    monkeypatch.setattr(serving, "STATE_PATH", config.DATA / "serving.json")
    monkeypatch.setattr(serving, "LOG_PATH", config.LOGS / "serving.log")
    config.DATA.mkdir(parents=True, exist_ok=True)
    config.LOGS.mkdir(parents=True, exist_ok=True)

    processes: list[FakeProcess] = []
    started: list[list[str]] = []
    killed: list[int] = []
    listeners: dict[int, int] = {}

    def fake_popen(command, **kwargs):
        started.append(list(command))
        process = FakeProcess(4000 + len(processes))
        processes.append(process)
        listeners[process.pid] = int(command[command.index("--port") + 1])
        return process

    def fake_kill(pid):
        killed.append(int(pid))
        listeners.pop(int(pid), None)

    monkeypatch.setattr(serving.subprocess, "Popen", fake_popen)
    # A port is free unless a live child or a foreign program holds it.
    monkeypatch.setattr(serving, "_port_free", lambda port: port not in listeners.values())
    monkeypatch.setattr(serving, "_probe", lambda port, path: None)

    def fake_pid_alive(pid):
        for process in processes:
            if process.pid == int(pid):
                return process.returncode is None
        return int(pid) in listeners

    monkeypatch.setattr(config, "kill_tree", fake_kill)
    monkeypatch.setattr(config, "pid_alive", fake_pid_alive)
    monkeypatch.setattr(
        serving, "_pid_is_our_server", lambda pid: any(p.pid == int(pid) for p in processes)
    )

    manager = serving.ServingManager()
    monkeypatch.setattr(serving, "manager", manager)
    client = TestClient(app, raise_server_exceptions=False)
    harness = Page(manager, client, tmp_path, names)
    harness.started = started
    harness.killed = killed
    harness.processes = processes
    harness.listeners = listeners
    return harness


def _start(page: Page, folder: str, port: int = 8000):
    return page.client.post(
        "/api/serving/start", json={"folder": folder, "port": port}, headers=HEADERS
    )


def test_a_bad_folder_is_a_plain_400(page: Page) -> None:
    reply = _start(page, "not-a-model")
    assert reply.status_code == 400
    message = reply.json()["error"]["message"]
    assert "not a model folder" in message
    assert page.started == []


def test_starting_twice_on_the_same_port_is_refused(page: Page) -> None:
    first = _start(page, page.models["moe"])
    assert first.status_code == 200, first.text
    second = _start(page, page.models["moe"])
    assert second.status_code == 409
    assert "already running" in second.json()["error"]["message"]
    assert len(page.started) == 1


def test_a_different_model_stops_the_running_one_first(page: Page) -> None:
    assert _start(page, page.models["moe"], 8123).status_code == 200
    reply = _start(page, page.models["dev"], 8123)
    assert reply.status_code == 200, reply.text
    assert reply.json()["stopped_previous"] is True
    assert page.killed == [4000]
    assert len(page.started) == 2
    assert page.models["dev"] in " ".join(page.started[1])
    assert reply.json()["status"]["state"] == "starting"


def test_stop_when_stopped_is_still_a_200(page: Page) -> None:
    reply = page.client.post("/api/serving/stop", json={}, headers=HEADERS)
    assert reply.status_code == 200
    body = reply.json()
    assert body["stopped"] is False
    assert body["status"]["state"] == "stopped"
    assert body["status"]["running"] is False


def test_stop_after_start_reports_what_it_stopped(page: Page) -> None:
    assert _start(page, page.models["moe"]).status_code == 200
    body = page.client.post("/api/serving/stop", json={}, headers=HEADERS).json()
    assert body["stopped"] is True
    assert page.killed == [4000]
    assert body["status"]["state"] == "stopped"


def test_status_when_the_server_is_down(page: Page) -> None:
    body = page.client.get("/api/serving/status").json()
    assert body["running"] is False
    assert body["state"] == "stopped"
    assert body["port"] == 8000
    assert body["uptime_label"] is None
    assert body["kv_cache"] is None
    assert body["base_url"] == "http://127.0.0.1:8000/v1"
    assert body["snippets"]["curl"].startswith("curl -sN http://127.0.0.1:8000/v1/")


def test_the_choice_is_saved_and_read_back(page: Page) -> None:
    assert _start(page, page.models["moe"], 8123).status_code == 200
    saved = json.loads(serving.STATE_PATH.read_text(encoding="utf-8"))
    assert saved["port"] == 8123
    assert saved["model"] == page.models["moe"]

    again = serving.ServingManager()
    listing = again.models()
    assert listing["port"] == 8123
    assert listing["selected"] == page.models["moe"]


def test_models_show_a_size_and_the_loaded_mark(page: Page) -> None:
    listing = page.client.get("/api/serving/models").json()
    paths = {item["id"]: item for item in listing["models"]}
    assert f"exports/{page.models['moe']}" in paths
    # One entry per model name: a run's own merged export is not a name, and
    # the merge keeps the name's folder current.
    assert "TrainWebsite/exports/20260101-000000-abcd/merged-100" not in paths
    moe = paths[f"exports/{page.models['moe']}"]
    assert moe["size_label"].endswith("KB")
    assert moe["loaded"] is False

    assert _start(page, page.models["moe"]).status_code == 200
    listing = page.client.get("/api/serving/models").json()
    paths = {item["id"]: item for item in listing["models"]}
    assert paths[f"exports/{page.models['moe']}"]["loaded"] is True


def test_a_taken_port_is_explained(page: Page) -> None:
    page.hold_foreign_port(8000)
    reply = _start(page, page.models["moe"], 8000)
    assert reply.status_code == 409
    assert "in use" in reply.json()["error"]["message"]
    assert page.started == []


def test_a_crashed_server_reports_failed(page: Page) -> None:
    assert _start(page, page.models["moe"]).status_code == 200
    page.processes[0].returncode = 1
    body = page.client.get("/api/serving/status").json()
    assert body["state"] == "failed"
    assert body["running"] is False
    assert body["exit_code"] == 1


def test_a_state_file_that_is_not_an_object_is_ignored(page: Page) -> None:
    serving.STATE_PATH.write_text("[1, 2, 3]", encoding="utf-8")
    fresh = serving.ServingManager()
    assert fresh.models()["models"]
    assert fresh.status()["state"] == "stopped"


def test_console_shutdown_leaves_a_server_another_console_started(page: Page) -> None:
    serving.STATE_PATH.write_text(
        json.dumps({"pid": 4000, "owner_pid": 999, "port": 8000}), encoding="utf-8"
    )
    page.listeners[4000] = 8000
    fresh = serving.ServingManager()
    assert fresh._process is None
    assert fresh.stop_if_owned() is False
    assert page.killed == []


def test_console_shutdown_stops_the_child_it_started(page: Page) -> None:
    assert _start(page, page.models["moe"]).status_code == 200
    assert page.manager.stop_if_owned() is True
    assert page.killed == [4000]


def test_cleanup_leaves_a_server_a_live_console_owns(page: Page, monkeypatch) -> None:
    serving.STATE_PATH.write_text(
        json.dumps({"pid": 4000, "owner_pid": 1234, "port": 8000}), encoding="utf-8"
    )
    page.listeners[4000] = 8000
    monkeypatch.setattr(config, "pid_alive", lambda pid: int(pid) in (4000, 1234))
    fresh = serving.ServingManager()
    fresh.cleanup_stale()
    assert page.killed == []
    assert fresh._state.get("pid") == 4000


def test_cleanup_kills_a_leftover_when_its_console_is_gone(page: Page, monkeypatch) -> None:
    serving.STATE_PATH.write_text(
        json.dumps({"pid": 4000, "owner_pid": 555, "port": 8000}), encoding="utf-8"
    )
    page.listeners[4000] = 8000
    monkeypatch.setattr(config, "pid_alive", lambda pid: int(pid) == 4000)
    monkeypatch.setattr(serving, "_pid_is_our_server", lambda pid: int(pid) == 4000)
    fresh = serving.ServingManager()
    fresh.cleanup_stale()
    assert page.killed == [4000]
    assert fresh._state.get("pid") is None


def test_cleanup_does_not_kill_a_pid_that_is_not_ours(page: Page, monkeypatch) -> None:
    serving.STATE_PATH.write_text(json.dumps({"pid": 777, "model": "x"}), encoding="utf-8")
    page.listeners[777] = 9999  # a live pid, but it is not our server
    fresh = serving.ServingManager()
    monkeypatch.setattr(serving, "manager", fresh)
    monkeypatch.setattr(serving, "_pid_is_our_server", lambda pid: False)
    fresh.cleanup_stale()
    assert page.killed == []
    assert fresh._state.get("pid") is None


def test_a_port_outside_the_range_is_refused(page: Page) -> None:
    reply = _start(page, page.models["moe"], 80)
    assert reply.status_code == 422
    assert page.started == []


def test_the_log_tail_is_short_and_current(page: Page) -> None:
    config.LOGS.mkdir(parents=True, exist_ok=True)
    serving.LOG_PATH.write_text(
        "\n".join(f"line {index}" for index in range(100)) + "\n", encoding="utf-8"
    )
    body = page.client.get("/api/serving/log?lines=5").json()
    assert body["lines"] == [f"line {index}" for index in range(95, 100)]
    assert body["truncated"] is True
    assert body["path"].endswith("serving.log")


def test_the_log_tail_is_empty_before_any_start(page: Page) -> None:
    body = page.client.get("/api/serving/log").json()
    assert body["lines"] == []
    assert body["text"] == ""
    assert body["running"] is False


def test_the_command_carries_the_model_and_the_port(page: Page) -> None:
    assert _start(page, page.models["moe"], 8123).status_code == 200
    command = page.started[0]
    assert command[1:3] == ["-u", "-m"]
    assert "bubba.serving" in command
    assert str(page.root / "exports" / page.models["moe"]) in command
    assert command[command.index("--port") + 1] == "8123"
    assert command[command.index("--host") + 1] == "127.0.0.1"


def test_a_running_server_shows_up_as_starting_until_health_answers(page: Page) -> None:
    assert _start(page, page.models["moe"]).status_code == 200
    body = page.client.get("/api/serving/status").json()
    assert body["state"] == "starting"
    assert body["running"] is False
    assert body["probe_error"]
    assert body["uptime_label"] is not None


def test_every_snippet_is_valid_and_names_the_port(page: Page, monkeypatch) -> None:
    health = {"status": "ok", "model": page.models["moe"]}
    listing = {"data": [{"id": page.models["moe"], "object": "model"}]}
    assert _start(page, page.models["moe"], 8130).status_code == 200
    monkeypatch.setattr(
        serving, "_probe", lambda port, path: health if path == "/health" else listing
    )
    snippets = page.client.get("/api/serving/status").json()["snippets"]

    curl = snippets["curl"]
    assert "http://127.0.0.1:8130/v1/chat/completions" in curl
    body = curl.split("-d '", 1)[1].rsplit("'", 1)[0]
    parsed = json.loads(body)
    assert parsed["model"] == page.models["moe"]
    assert parsed["stream"] is True

    code = snippets["python"]
    compile(code, "snippet", "exec")
    assert "http://127.0.0.1:8130/v1/chat/completions" in code
    assert page.models["moe"] in code

    assert "not needed" in snippets["client"]
    assert "8130" in snippets["client"]


def test_a_mutating_call_needs_the_ui_header(page: Page) -> None:
    reply = page.client.post(
        "/api/serving/start", json={"folder": page.models["moe"], "port": 8000}
    )
    assert reply.status_code == 403
    assert page.started == []


