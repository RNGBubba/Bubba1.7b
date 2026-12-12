"""Tests for the Code tab: the path guard, the command allowlist, the loop.

No model and no network: ``codetask.ask_action`` is a script that returns the
next reply, so each test drives the loop through the exact step it wants.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parents[1]
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import codeguard, codetask, serving  # noqa: E402
from app.main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

MUTATION = {"X-TrainWebsite": "1"}
TERMINAL = {"done", "stopped", "failed", "step_cap", "time_cap", "bad_json"}


# --------------------------------------------------------------------- fixtures
class Status:
    def __init__(self, running: bool = True) -> None:
        self.running = running

    def status(self) -> dict:
        return {
            "running": self.running,
            "state": "running" if self.running else "stopped",
            "port": 8130,
            "model": "bubba-test",
            "model_name": "bubba-test" if self.running else None,
            "base_url": "http://127.0.0.1:8130/v1",
            "health": {"memory": True, "jspace": True} if self.running else None,
        }


class Manager:
    def __init__(self, running: bool = True) -> None:
        self._status = Status(running)

    def status(self) -> dict:
        return self._status.status()


class Script:
    """The model: one scripted reply per call."""

    def __init__(self, replies: list) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def __call__(self, base_url: str, model: str, messages: list[dict], timeout: float = 0) -> str:
        self.calls.append(messages)
        if not self.replies:
            return json.dumps({"action": "done", "summary": "script ended"})
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item()
        return item


@pytest.fixture()
def work(tmp_path: Path) -> Path:
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "README.md").write_text("# Demo\n", encoding="utf-8")
    return folder


@pytest.fixture()
def page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(codetask, "SNAPSHOT_DIR", tmp_path / "snapshots")
    monkeypatch.setattr(codetask, "LOG_DIR", tmp_path / "log")
    monkeypatch.setattr(serving, "manager", Manager())
    monkeypatch.setattr(codetask, "manager", codetask.CodeTaskManager())
    client = TestClient(app, raise_server_exceptions=False)
    yield client
    # Wait for every task thread to finish before monkeypatch restores LOG_DIR.
    # A thread that outlives the patch writes its log into the *next* test's
    # temporary folder, which is what made the listing test flaky.
    for task in list(codetask.manager._tasks.values()):  # noqa: SLF001 - test cleanup
        task.stop.set()
        for pending in list(task.approvals.values()):
            pending["approve"] = False
            pending["event"].set()
    for task in list(codetask.manager._tasks.values()):  # noqa: SLF001 - test cleanup
        thread = getattr(task, "thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=10)


def start(page: TestClient, folder: Path, goal: str = "make it nicer", **settings) -> str:
    body = {"folder": str(folder), "goal": goal, **settings}
    reply = page.post("/api/code/tasks", json=body, headers=MUTATION)
    assert reply.status_code == 200, reply.text
    return reply.json()["id"]


def wait(page: TestClient, task_id: str, states=TERMINAL, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        last = page.get(f"/api/code/tasks/{task_id}").json()
        if last.get("state") in states:
            return last
        time.sleep(0.02)
    raise AssertionError(f"task did not reach {states}: {last}")


def wait_step(page: TestClient, task_id: str, index: int, states, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        last = page.get(f"/api/code/tasks/{task_id}").json()
        steps = last.get("steps") or []
        if len(steps) > index and steps[index].get("state") in states:
            return steps[index]
        time.sleep(0.02)
    raise AssertionError(f"step {index} did not reach {states}: {last}")


# ---------------------------------------------------------------------- guard
def test_path_with_dotdot_is_refused(work: Path) -> None:
    with pytest.raises(codeguard.GuardError, match=r"\.\."):
        codeguard.resolve_inside(work, "../escape.txt")
    with pytest.raises(codeguard.GuardError, match=r"\.\."):
        codeguard.resolve_inside(work, "a/../../escape.txt", write=True)


def test_absolute_path_is_refused(work: Path) -> None:
    outside = work.parent / "outside.txt"
    with pytest.raises(codeguard.GuardError, match="absolute"):
        codeguard.resolve_inside(work, str(outside), write=True)
    with pytest.raises(codeguard.GuardError, match="absolute"):
        codeguard.resolve_inside(work, "C:\\Windows\\win.ini")


def test_read_only_folders_are_refused(work: Path) -> None:
    (work / ".git").mkdir()
    (work / ".git" / "config").write_text("x", encoding="utf-8")
    with pytest.raises(codeguard.GuardError, match="read-only"):
        codeguard.read_file(work, ".git/config")
    with pytest.raises(codeguard.GuardError, match="read-only"):
        codeguard.write_file(work, "store/memory.sqlite3", "x")
    # Windows does not care about case, so neither may the guard.
    for name in ("STORE", "Store", ".GIT", "Audit", "RUNS"):
        (work / name).mkdir(exist_ok=True)
        with pytest.raises(codeguard.GuardError, match="read-only"):
            codeguard.write_file(work, f"{name}/x.txt", "x")


@pytest.mark.skipif(os.name != "nt", reason="Windows path rules")
def test_a_windows_stream_name_and_a_trailing_dot_are_refused(work: Path) -> None:
    (work / "a.txt").write_text("secret\n", encoding="utf-8")
    with pytest.raises(codeguard.GuardError, match=":"):
        codeguard.write_file(work, "a.txt:hidden", "x")
    with pytest.raises(codeguard.GuardError, match="dot or a space"):
        codeguard.write_file(work, "b.txt.", "x")
    # A trailing space is trimmed before the check, so it names d.txt exactly.
    assert codeguard.write_file(work, "d.txt ", "x")["path"] == "d.txt"
    assert (work / "d.txt").read_text(encoding="utf-8") == "x"


def test_a_link_out_of_the_folder_is_refused(work: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    link = work / "link"
    if os.name == "nt":
        done = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            pytest.skip(f"cannot make a junction here: {done.stdout}{done.stderr}")
    else:
        link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(codeguard.GuardError, match="outside"):
        codeguard.write_file(work, "link/evil.txt", "x")
    assert not (outside / "evil.txt").exists()


def test_a_binary_file_is_refused(work: Path) -> None:
    (work / "blob.bin").write_bytes(b"\x00\x01\x02" * 100)
    with pytest.raises(codeguard.GuardError, match="binary"):
        codeguard.read_file(work, "blob.bin")


def test_a_big_file_is_cut_not_refused(work: Path) -> None:
    (work / "big.txt").write_text("a" * (codeguard.MAX_READ_BYTES + 50), encoding="utf-8")
    found = codeguard.read_file(work, "big.txt")
    assert found["truncated"] is True
    assert len(found["text"]) == codeguard.MAX_READ_BYTES


def test_write_inside_is_allowed(work: Path) -> None:
    with pytest.raises(codeguard.GuardError, match="does not exist"):
        codeguard.write_file(work, "notes/todo.md", "- buy milk\n")
    result = codeguard.write_file(work, "README.md", "# New\n")
    assert result["created"] is False
    assert (work / "README.md").read_text(encoding="utf-8") == "# New\n"


# ------------------------------------------------------------- command allowlist
@pytest.mark.parametrize(
    "argv, kind",
    [
        (["git", "status"], "safe"),
        (["git", "diff", "--stat"], "safe"),
        (["ruff", "check", "."], "safe"),
        (["pytest", "-q"], "ask"),
        (["python", "-m", "pytest"], "ask"),
        (["npm", "test"], "ask"),
        (["node", "index.js"], "ask"),
        (["py", "-V"], "ask"),
    ],
)
def test_allowed_commands(argv: list[str], kind: str) -> None:
    assert codeguard.check_command(argv) == (argv, kind)


@pytest.mark.parametrize(
    "argv",
    [
        ["rm", "-rf", "x"],
        ["del", "x"],
        ["git", "push"],
        ["git", "checkout", "."],
        ["python", "-c", "print(1)"],
        ["node", "-e", "1"],
        ["curl", "http://example.com"],
        ["powershell", "-Command", "ls"],
        ["pytest", "|", "cat"],
        ["pytest", ">", "out.txt"],
        "pytest -q",
        [],
        ["python", "a.py;rm", "-rf", "x"],
        ["python", "../evil.py"],
        ["pytest", "C:/Windows/x.py"],
        ["node", "..\\x.js"],
        ["python", "-m", "pip", "install", "requests"],
        ["python", "-m", "http.server"],
        ["npm", "install"],
        ["npm", "publish"],
        ["git", "diff", "--output=out.diff"],
        ["git", "diff", "--no-index", "C:/Windows/win.ini", "x"],
        ["git", "log", "--output=log.txt"],
        ["ruff", "check", "--add-noqa", "a.py"],
        ["ruff", "check", "--fix"],
        ["ruff", "check", "--output-file=out.txt"],
    ],
)
def test_refused_commands(argv) -> None:
    with pytest.raises(codeguard.GuardError):
        codeguard.check_command(argv)


def test_python_runs_the_console_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    assert codeguard.command_program(["python", "-V"])[0] == sys.executable
    assert codeguard.command_program(["git", "status"]) == ["git", "status"]


# --------------------------------------------------------------- the loop: write
def test_a_write_inside_is_allowed_and_undo_restores(
    page: TestClient, work: Path, monkeypatch
) -> None:
    script = Script(
        [
            json.dumps({"action": "write", "path": "README.md", "content": "# Better\n"}),
            json.dumps({"action": "done", "summary": "rewrote the readme"}),
        ]
    )
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work)
    done = wait(page, task_id)
    assert done["state"] == "done", done.get("end_reason")
    assert (work / "README.md").read_text(encoding="utf-8") == "# Better\n"
    assert done["files"][0]["path"] == "README.md"
    assert "-# Demo" in done["files"][0]["diff"]
    assert "+# Better" in done["files"][0]["diff"]
    assert done["snapshot"]["taken"] is True

    undo = page.post(f"/api/code/tasks/{task_id}/undo", headers=MUTATION)
    assert undo.status_code == 200, undo.text
    assert undo.json()["restored"] == ["README.md"]
    assert (work / "README.md").read_text(encoding="utf-8") == "# Demo\n"


def test_a_write_outside_is_blocked(page: TestClient, work: Path, monkeypatch) -> None:
    script = Script(
        [
            json.dumps({"action": "write", "path": "../evil.txt", "content": "x"}),
            json.dumps({"action": "done", "summary": "gave up"}),
        ]
    )
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work)
    done = wait(page, task_id)
    step = done["steps"][0]
    assert step["state"] == "refused"
    assert ".." in step["error"]
    assert not (work.parent / "evil.txt").exists()
    assert done["snapshot"]["taken"] is False


def test_a_delete_action_is_refused(page: TestClient, work: Path, monkeypatch) -> None:
    script = Script(
        [
            json.dumps({"action": "delete", "path": "README.md"}),
            json.dumps({"action": "remove", "path": "README.md"}),
        ]
    )
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work)
    stopped = wait(page, task_id)
    assert stopped["state"] == "bad_json"
    assert stopped["raw_text"]
    assert (work / "README.md").exists()


def test_a_command_that_deletes_is_refused_in_the_loop(
    page: TestClient, work: Path, monkeypatch
) -> None:
    script = Script(
        [
            json.dumps({"action": "run", "command": ["git", "status"]}),
            json.dumps({"action": "run", "command": ["rm", "-rf", "."]}),
            json.dumps({"action": "done", "summary": "ok"}),
        ]
    )
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work)
    done = wait(page, task_id)
    assert done["steps"][0]["state"] == "ok"
    assert done["steps"][1]["state"] == "refused"
    assert "not allowed" in done["steps"][1]["error"]
    assert (work / "README.md").exists()


# ------------------------------------------------------------------ the loop: json
def test_bad_json_is_retried_once_then_stops(page: TestClient, work: Path, monkeypatch) -> None:
    script = Script(["I will write the file now.", "still not json"])
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work)
    stopped = wait(page, task_id)
    assert stopped["state"] == "bad_json"
    assert len(script.calls) == 2
    assert "not a valid action" in script.calls[1][-1]["content"]
    assert stopped["raw_text"] == "still not json"


def test_a_reply_with_prose_around_json_is_accepted(
    page: TestClient, work: Path, monkeypatch
) -> None:
    script = Script(
        [
            'Here you go:\n```json\n{"action": "list", "path": "."}\n```\n',
            json.dumps({"action": "done", "summary": "listed"}),
        ]
    )
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work)
    done = wait(page, task_id)
    assert done["state"] == "done"
    assert [entry["name"] for entry in done["steps"][0]["entries"]] == ["README.md"]


def test_the_prompt_holds_the_tree_and_only_the_last_results(
    page: TestClient, work: Path, monkeypatch
) -> None:
    replies = [json.dumps({"action": "list", "path": "."}) for _ in range(4)]
    script = Script(replies + [json.dumps({"action": "done", "summary": "listed"})])
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work, max_steps=4)
    wait(page, task_id)
    system = script.calls[-1][0]["content"]
    user = script.calls[-1][1]["content"]
    assert "README.md" in system
    assert "list ." in user
    assert user.count("\n") <= 5  # three results at most, not the whole history


# ---------------------------------------------------------------------- caps
def test_the_step_cap_stops_the_task(page: TestClient, work: Path, monkeypatch) -> None:
    script = Script([json.dumps({"action": "list", "path": "."}) for _ in range(10)])
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work, max_steps=2)
    capped = wait(page, task_id)
    assert capped["state"] == "step_cap"
    assert len(capped["steps"]) == 2
    assert len(script.calls) == 2


def test_the_time_cap_stops_the_task(page: TestClient, work: Path, monkeypatch) -> None:
    monkeypatch.setattr(codetask, "ask_action", Script([json.dumps({"action": "list"})]))
    ticks = iter([0.0, 0.0, 10_000.0, 10_000.0])
    codetask.manager.clock = lambda: next(ticks, 10_000.0)
    task_id = start(page, work, max_minutes=1)
    capped = wait(page, task_id)
    assert capped["state"] == "time_cap"


def test_stop_is_shown_at_once(page: TestClient, work: Path, monkeypatch) -> None:
    def slow() -> str:
        time.sleep(0.5)
        return json.dumps({"action": "done", "summary": "late"})

    monkeypatch.setattr(codetask, "ask_action", Script([slow, slow]))
    task_id = start(page, work)
    time.sleep(0.05)
    reply = page.post(f"/api/code/tasks/{task_id}/stop", headers=MUTATION)
    assert reply.status_code == 200
    assert reply.json()["state"] == "stopped"
    shown = page.get(f"/api/code/tasks/{task_id}").json()
    assert shown["state"] == "stopped"
    assert shown["end_reason"] == "stopped by the owner"


def test_stop_kills_a_running_command(page: TestClient, work: Path, monkeypatch) -> None:
    (work / "slow.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    script = Script(
        [json.dumps({"action": "run", "command": ["python", "slow.py"]})]
        + [json.dumps({"action": "done", "summary": "x"})] * 4
    )
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work, auto_safe=False)
    step = wait_step(page, task_id, 0, {"waiting"})
    assert step["argv"] == ["python", "slow.py"]
    page.post(
        f"/api/code/tasks/{task_id}/approve",
        json={"index": 0, "approve": True},
        headers=MUTATION,
    )
    wait_step(page, task_id, 0, {"running"})
    started = time.time()
    page.post(f"/api/code/tasks/{task_id}/stop", headers=MUTATION)
    assert wait(page, task_id)["state"] == "stopped"
    wait_step(page, task_id, 0, {"ok", "timeout"}, timeout=15)
    assert time.time() - started < 10  # killed at once, not after its 60 s limit


def test_a_command_needs_a_yes_when_auto_safe_is_off(
    page: TestClient, work: Path, monkeypatch
) -> None:
    (work / "ok.py").write_text("print('hello from the task')\n", encoding="utf-8")
    script = Script(
        [
            json.dumps({"action": "run", "command": ["python", "ok.py"]}),
            json.dumps({"action": "done", "summary": "ran it"}),
        ]
    )
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work, auto_safe=False)
    wait_step(page, task_id, 0, {"waiting"})
    assert page.get(f"/api/code/tasks/{task_id}").json()["state"] == "waiting"
    page.post(
        f"/api/code/tasks/{task_id}/approve",
        json={"index": 0, "approve": False},
        headers=MUTATION,
    )
    step = wait_step(page, task_id, 0, {"refused"})
    assert "said no" in step["error"]
    done = wait(page, task_id)
    assert done["state"] == "done"


def test_a_safe_command_runs_without_a_yes(page: TestClient, work: Path, monkeypatch) -> None:
    subprocess.run(["git", "init", "-q"], cwd=work, check=True, capture_output=True)
    script = Script(
        [
            json.dumps({"action": "run", "command": ["git", "status"]}),
            json.dumps({"action": "done", "summary": "checked"}),
        ]
    )
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work, auto_safe=True)
    step = wait_step(page, task_id, 0, {"ok", "refused"})
    assert step["state"] == "ok"
    assert step["exit_code"] == 0
    assert "approved" not in step


def test_with_auto_safe_off_even_a_safe_command_waits(
    page: TestClient, work: Path, monkeypatch
) -> None:
    subprocess.run(["git", "init", "-q"], cwd=work, check=True, capture_output=True)
    script = Script(
        [
            json.dumps({"action": "run", "command": ["git", "status"]}),
            json.dumps({"action": "done", "summary": "checked"}),
        ]
    )
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work, auto_safe=False)
    wait_step(page, task_id, 0, {"waiting"})
    page.post(
        f"/api/code/tasks/{task_id}/approve",
        json={"index": 0, "approve": True},
        headers=MUTATION,
    )
    step = wait_step(page, task_id, 0, {"ok", "refused"})
    assert step["state"] == "ok"
    assert step["approved"] is True


# --------------------------------------------------------------- no git, log, list
def test_a_folder_without_git_still_works(page: TestClient, work: Path, monkeypatch) -> None:
    script = Script(
        [
            json.dumps({"action": "write", "path": "README.md", "content": "# No git\n"}),
            json.dumps({"action": "done", "summary": "wrote it"}),
        ]
    )
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work)
    done = wait(page, task_id)
    assert done["state"] == "done"
    assert done["snapshot"]["taken"] is True
    assert done["snapshot"]["git"] == ""


def test_the_log_is_written_and_listed(page: TestClient, work: Path, monkeypatch) -> None:
    script = Script(
        [
            json.dumps({"action": "read", "path": "README.md"}),
            json.dumps({"action": "done", "summary": "read it"}),
        ]
    )
    monkeypatch.setattr(codetask, "ask_action", script)
    task_id = start(page, work, goal="read the readme")
    done = wait(page, task_id)
    stored = json.loads((codetask.LOG_DIR / f"{task_id}.json").read_text(encoding="utf-8"))
    for key in ("goal", "model", "folder", "steps", "files", "commands", "state", "end_reason"):
        assert key in stored
    assert stored["goal"] == done["goal"] == "read the readme"
    assert stored["steps"][0]["text"].startswith("# Demo")
    assert stored["steps"][0]["ms"] is not None

    listed = page.get("/api/code/tasks").json()["items"]
    assert [item["id"] for item in listed] == [task_id]
    assert listed[0]["steps"] == 2
    assert page.get("/api/code/tasks", params={"folder": str(work.parent)}).json()["items"] == []


def test_no_server_means_a_clear_refusal(page: TestClient, work: Path, monkeypatch) -> None:
    monkeypatch.setattr(serving, "manager", Manager(running=False))
    reply = page.post("/api/code/tasks", json={"folder": str(work), "goal": "x"}, headers=MUTATION)
    assert reply.status_code == 409
    assert "Server page" in reply.json()["detail"]


def test_a_bad_folder_is_refused(page: TestClient, tmp_path: Path) -> None:
    reply = page.post(
        "/api/code/tasks",
        json={"folder": str(tmp_path / "missing"), "goal": "x"},
        headers=MUTATION,
    )
    assert reply.status_code == 400
    assert "not a folder" in reply.json()["detail"]


def test_one_task_at_a_time(page: TestClient, work: Path, monkeypatch) -> None:
    def slow() -> str:
        time.sleep(0.5)
        return json.dumps({"action": "done", "summary": "late"})

    monkeypatch.setattr(codetask, "ask_action", Script([slow, slow, slow]))
    first = start(page, work)
    reply = page.post("/api/code/tasks", json={"folder": str(work), "goal": "x"}, headers=MUTATION)
    assert reply.status_code == 409
    assert "one task at a time" in reply.json()["detail"]
    page.post(f"/api/code/tasks/{first}/stop", headers=MUTATION)


def test_state_and_folder_picker(page: TestClient, work: Path) -> None:
    state = page.get("/api/code/state").json()
    assert state["server"]["running"] is True
    assert state["defaults"]["max_steps"] == 25
    assert "store" in state["limits"]["blocked"]
    assert state["default_folder"]

    picker = page.get("/api/code/folders", params={"path": str(work)}).json()
    assert picker["path"] == str(work.resolve())
    assert picker["entries"] == []
    assert picker["roots"]

    reply = page.get("/api/code/folders", params={"path": str(work / "README.md")})
    assert reply.status_code == 400


def test_unknown_task_is_404(page: TestClient) -> None:
    assert page.get("/api/code/tasks/code-20260101-000000-abcd").status_code == 404
    assert page.get("/api/code/tasks/..%2F..%2Fetc").status_code == 404


# ------------------------------------------------------- the reply: one object
def test_parse_accepts_one_object() -> None:
    action, error = codetask.parse_action('{"action": "list", "path": "."}')
    assert error is None
    assert action == {"action": "list", "path": "."}


def test_parse_takes_the_first_of_two_objects() -> None:
    reply = (
        '{"action": "write", "path": "hello.py", "content": "print(1)"}\n'
        '{"action": "done", "summary": "wrote it"}'
    )
    action, error = codetask.parse_action(reply)
    assert error is None
    assert action is not None
    assert action["action"] == "write"
    assert action["path"] == "hello.py"


def test_parse_accepts_a_fenced_object() -> None:
    action, error = codetask.parse_action('```json\n{"action": "list", "path": "."}\n```')
    assert error is None
    assert action is not None
    assert action["action"] == "list"


def test_parse_takes_the_first_of_two_fenced_objects() -> None:
    reply = (
        "```json\n"
        '{"action": "write", "path": "hello.py", "content": "print(1)"}\n'
        '{"action": "done"}\n'
        "```"
    )
    action, error = codetask.parse_action(reply)
    assert error is None
    assert action is not None
    assert action["action"] == "write"


def test_parse_refuses_garbage() -> None:
    for reply in ("I will write the file now.", "", "{", "{not json}", '{"action": "explode"}'):
        action, error = codetask.parse_action(reply)
        assert action is None
        assert error


def test_a_done_first_still_ends_the_task() -> None:
    action, error = codetask.parse_action('{"action": "done", "summary": "ok"}\n{"action": "list"}')
    assert error is None
    assert action is not None
    assert action["action"] == "done"


def test_an_escaped_single_quote_is_read_as_a_quote() -> None:
    reply = r'{"action": "write", "path": "hello.py", "content": "print(\'bye\')\n"}'
    action, error = codetask.parse_action(reply)
    assert error is None
    assert action is not None
    assert action["content"] == "print('bye')\n"


def test_an_unknown_escape_stays_a_literal_backslash(caplog) -> None:
    reply = r'{"action": "write", "path": "a.py", "content": "path = C:\win\quiet"}'
    with caplog.at_level("WARNING", logger="trainwebsite.codetask"):
        action, error = codetask.parse_action(reply)
    assert error is None
    assert action is not None
    assert action["content"] == r"path = C:\win\quiet"
    assert "escape JSON does not allow" in caplog.text
    assert "\\q" in caplog.text


def test_a_real_json_error_is_still_refused() -> None:
    for reply in (
        '{"action": "write", "path": hello, "content": "x"}',
        '{"action": "write", "path": "a.py", "content": }',
        '{"action": "write", "path": "a.py", "content": "x"',
    ):
        action, error = codetask.parse_action(reply)
        assert action is None
        assert error


def test_a_brace_inside_a_file_text_does_not_end_the_object() -> None:
    reply = '{"action": "write", "path": "a.py", "content": "if x: { y() }"}'
    action, error = codetask.parse_action(reply)
    assert error is None
    assert action is not None
    assert action["content"] == "if x: { y() }"
