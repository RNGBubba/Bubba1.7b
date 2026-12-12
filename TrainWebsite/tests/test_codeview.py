"""Piece C2: the Code page backend.

Every route goes through ``codeguard``, so these tests check the guard as much
as the answer: a path with ``..``, an absolute path, a blocked folder, a binary
file and a file past the viewer's ceiling are all refused with a plain message.

No model and no network: ``codetask.ask_action`` is a fake, so the propose route
runs the exact reply a test wants, and the apply route is the only writer.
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

from app import codetask, codeview  # noqa: E402
from app.main import app  # noqa: E402

HEADERS = {"X-TrainWebsite": "1"}
BIG_LINES = 5_000


@pytest.fixture()
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "work"
    (folder / "pkg").mkdir(parents=True)
    (folder / "README.md").write_text("# Demo\nsecond line\n", encoding="utf-8")
    (folder / "pkg" / "app.py").write_text("def main():\n    print('hi')\n", encoding="utf-8")
    (folder / "big.py").write_text(
        "".join(f"line {index}\n" for index in range(1, BIG_LINES + 1)), encoding="utf-8"
    )
    (folder / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    (folder / "store").mkdir()
    (folder / "store" / "memory.sqlite3").write_bytes(b"not yours")
    monkeypatch.setattr(codetask, "LOG_DIR", tmp_path / "code-log")
    monkeypatch.setattr(codetask, "SNAPSHOT_DIR", tmp_path / "code-snapshots")
    (tmp_path / "code-log").mkdir()
    return folder


@pytest.fixture()
def page(work: Path) -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


def _tree(page: TestClient, work: Path, path: str = "."):
    return page.get("/api/code/tree", params={"folder": str(work), "path": path})


# ----------------------------------------------------------------------- tree
def test_the_tree_lists_folders_first_and_hides_blocked_ones(page, work) -> None:
    reply = _tree(page, work)
    assert reply.status_code == 200, reply.text
    entries = reply.json()["entries"]
    names = [entry["name"] for entry in entries]
    assert names[0] == "pkg"
    assert "README.md" in names
    # store/ holds the memory database: never listed, never read.
    assert "store" not in names


def test_the_tree_walks_into_a_folder(page, work) -> None:
    body = _tree(page, work, "pkg").json()
    assert body["path"] == "pkg"
    assert [entry["name"] for entry in body["entries"]] == ["app.py"]


def test_the_tree_refuses_a_path_that_leaves_the_folder(page, work) -> None:
    reply = _tree(page, work, "../")
    assert reply.status_code == 400
    assert ".." in reply.json()["detail"]


# ------------------------------------------------------------------ the viewer
def test_the_viewer_sends_one_window_and_the_line_count(page, work) -> None:
    body = page.get(
        "/api/code/file", params={"folder": str(work), "path": "big.py", "start": 0}
    ).json()
    assert body["total"] == BIG_LINES
    assert body["count"] == codeview.VIEW_LINES
    assert body["lines"][0] == "line 1"
    assert body["more"] is True


def test_the_viewer_reads_the_last_window(page, work) -> None:
    body = page.get(
        "/api/code/file",
        params={"folder": str(work), "path": "big.py", "start": BIG_LINES - 100},
    ).json()
    assert body["count"] == 100
    assert body["lines"][-1] == f"line {BIG_LINES}"
    assert body["more"] is False


def test_the_viewer_refuses_a_binary_file(page, work) -> None:
    reply = page.get("/api/code/file", params={"folder": str(work), "path": "blob.bin"})
    assert reply.status_code == 400
    assert "binary" in reply.json()["detail"]


def test_the_viewer_refuses_a_file_past_its_ceiling(page, work, monkeypatch) -> None:
    monkeypatch.setattr(codeview, "MAX_VIEW_BYTES", 10)
    reply = page.get("/api/code/file", params={"folder": str(work), "path": "README.md"})
    assert reply.status_code == 400
    assert "stops at" in reply.json()["detail"]


def test_the_viewer_refuses_a_blocked_folder(page, work) -> None:
    reply = page.get("/api/code/file", params={"folder": str(work), "path": "store/memory.sqlite3"})
    assert reply.status_code == 400
    assert "read-only" in reply.json()["detail"]


# ------------------------------------------------------------------- the save
def test_a_save_writes_the_file_and_the_change(page, work) -> None:
    reply = page.post(
        "/api/code/save",
        headers=HEADERS,
        json={"folder": str(work), "path": "README.md", "text": "# Demo\nsecond line\nthird\n"},
    )
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["added"] == 1 and body["removed"] == 0
    assert (work / "README.md").read_text(encoding="utf-8").endswith("third\n")
    log = page.get("/api/code/changes", params={"folder": str(work)}).json()
    assert log["total"] == 1
    assert log["items"][0]["by"] == "you"
    assert log["items"][0]["added"] == 1


def test_a_save_outside_the_folder_is_refused(page, work, tmp_path) -> None:
    reply = page.post(
        "/api/code/save",
        headers=HEADERS,
        json={"folder": str(work), "path": "../escape.txt", "text": "no"},
    )
    assert reply.status_code == 400
    assert not (tmp_path / "escape.txt").exists()


def test_a_save_over_a_binary_file_is_refused(page, work) -> None:
    reply = page.post(
        "/api/code/save",
        headers=HEADERS,
        json={"folder": str(work), "path": "blob.bin", "text": "text"},
    )
    assert reply.status_code == 400
    assert "binary" in reply.json()["detail"]


def test_a_save_of_too_much_text_is_refused(page, work, monkeypatch) -> None:
    monkeypatch.setattr(codeview, "MAX_EDIT_BYTES", 20)
    reply = page.post(
        "/api/code/save",
        headers=HEADERS,
        json={"folder": str(work), "path": "README.md", "text": "x" * 40},
    )
    assert reply.status_code == 400
    assert "larger than" in reply.json()["detail"]


def test_a_save_keeps_the_line_endings_of_the_file(page, work) -> None:
    # A Windows checkout is CRLF. A save must not turn every line into a change.
    target = work / "crlf.py"
    target.write_bytes(b"one\r\ntwo\r\n")
    reply = page.post(
        "/api/code/save",
        headers=HEADERS,
        json={"folder": str(work), "path": "crlf.py", "text": "one\ntwo\nthree\n"},
    )
    assert reply.status_code == 200, reply.text
    assert reply.json()["added"] == 1 and reply.json()["removed"] == 0
    assert target.read_bytes() == b"one\r\ntwo\r\nthree\r\n"
    # The diff shows one added line, not a whole-file rewrite.
    added_rows = [
        line
        for line in reply.json()["diff"].splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ]
    assert added_rows == ["+three"]


def test_a_save_needs_the_header(page, work) -> None:
    reply = page.post(
        "/api/code/save", json={"folder": str(work), "path": "README.md", "text": "x"}
    )
    assert reply.status_code == 403


# ------------------------------------------------------------- the change log
def _agent_task(work: Path, monkeypatch, steps: list[dict]) -> str:
    task_id = "code-20260101-000000-abcd"
    record = {
        "id": task_id,
        "folder": str(work.resolve()),
        "goal": "add a flag",
        "state": "done",
        "created_at": "2026-01-01T00:00:00+00:00",
        "steps": steps,
    }
    path = Path(codetask.LOG_DIR) / f"{task_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return task_id


def test_the_change_log_merges_agent_writes_and_saves(page, work) -> None:
    _agent_task(
        work,
        None,
        [
            {
                "index": 2,
                "kind": "write",
                "state": "ok",
                "path": "pkg/app.py",
                "started_at": "2026-01-01T00:00:05+00:00",
                "created": False,
                "diff": "--- a/pkg/app.py\n+++ b/pkg/app.py\n@@ -1,2 +1,3 @@\n def main():\n+    pass\n     print('hi')\n",
            }
        ],
    )
    page.post(
        "/api/code/save",
        headers=HEADERS,
        json={"folder": str(work), "path": "README.md", "text": "# Demo\n"},
    )
    body = page.get("/api/code/changes", params={"folder": str(work)}).json()
    assert body["total"] == 2
    who = [item["by"] for item in body["items"]]
    # The save is newer than the agent step, so it comes first.
    assert who == ["you", "agent"]
    agent = body["items"][1]
    assert agent["path"] == "pkg/app.py"
    assert agent["added"] == 1 and agent["removed"] == 0
    assert agent["reason"] == "add a flag"


def test_a_change_and_its_diff_rows(page, work) -> None:
    task = _agent_task(
        work,
        None,
        [
            {
                "index": 0,
                "kind": "write",
                "state": "ok",
                "path": "pkg/app.py",
                "started_at": "2026-01-01T00:00:05+00:00",
                "diff": "--- a/pkg/app.py\n+++ b/pkg/app.py\n@@ -1,2 +1,2 @@\n-def main():\n+def run():\n     print('hi')\n",
            }
        ],
    )
    body = page.get(
        "/api/code/change", params={"folder": str(work), "task": task, "step": 0}
    ).json()
    assert body["path"] == "pkg/app.py"
    assert body["added"] == 1 and body["removed"] == 1
    flat = [line["kind"] for hunk in body["hunks"] for line in hunk["lines"]]
    assert flat == ["del", "add", "same"]


def test_a_change_that_leaves_the_folder_is_not_found(page, work) -> None:
    task = _agent_task(work, None, [])
    reply = page.get("/api/code/change", params={"folder": str(work), "task": task, "step": 7})
    assert reply.status_code == 404


# ------------------------------------------------------------------- the revert
def test_a_revert_puts_the_snapshot_text_back(page, work, monkeypatch) -> None:
    task = _agent_task(
        work,
        None,
        [
            {
                "index": 0,
                "kind": "write",
                "state": "ok",
                "path": "pkg/app.py",
                "started_at": "2026-01-01T00:00:05+00:00",
                "created": False,
                "diff": "--- a/pkg/app.py\n+++ b/pkg/app.py\n@@ -1,2 +1,2 @@\n-def main():\n+def run():\n     print('hi')\n",
            }
        ],
    )
    snapshot = Path(codetask.SNAPSHOT_DIR) / task / "files" / "pkg" / "app.py"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_text("def main():\n    print('hi')\n", encoding="utf-8")
    (work / "pkg" / "app.py").write_text("def run():\n    print('hi')\n", encoding="utf-8")

    reply = page.post(
        "/api/code/revert",
        headers=HEADERS,
        json={"folder": str(work), "task": task, "step": 0, "confirm": True},
    )
    assert reply.status_code == 200, reply.text
    assert (work / "pkg" / "app.py").read_text(encoding="utf-8").startswith("def main():")
    # The revert is a change of its own, so the log never hides it.
    log = page.get("/api/code/changes", params={"folder": str(work)}).json()
    assert any(item["by"] == "revert" for item in log["items"])


def test_a_revert_without_a_yes_is_refused(page, work) -> None:
    task = _agent_task(work, None, [])
    reply = page.post(
        "/api/code/revert", headers=HEADERS, json={"folder": str(work), "task": task, "step": 0}
    )
    assert reply.status_code == 400
    assert "confirm" in reply.json()["detail"]


def test_a_revert_of_a_created_file_is_refused(page, work) -> None:
    task = _agent_task(
        work,
        None,
        [
            {
                "index": 0,
                "kind": "write",
                "state": "ok",
                "path": "new.py",
                "created": True,
                "started_at": "2026-01-01T00:00:05+00:00",
                "diff": "--- a/new.py\n+++ b/new.py\n@@ -0,0 +1 @@\n+print(1)\n",
            }
        ],
    )
    reply = page.post(
        "/api/code/revert",
        headers=HEADERS,
        json={"folder": str(work), "task": task, "step": 0, "confirm": True},
    )
    assert reply.status_code == 400
    assert "delete" in reply.json()["detail"]


def test_a_revert_without_a_snapshot_says_so(page, work) -> None:
    task = _agent_task(
        work,
        None,
        [
            {
                "index": 0,
                "kind": "write",
                "state": "ok",
                "path": "README.md",
                "created": False,
                "started_at": "2026-01-01T00:00:05+00:00",
                "diff": "--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-x\n+y\n",
            }
        ],
    )
    reply = page.post(
        "/api/code/revert",
        headers=HEADERS,
        json={"folder": str(work), "task": task, "step": 0, "confirm": True},
    )
    assert reply.status_code == 404
    assert "gone" in reply.json()["detail"]


def test_a_saved_edit_can_be_reverted_from_the_stored_copy(page, work) -> None:
    before = "# Demo\nsecond line\n"
    page.post(
        "/api/code/save",
        headers=HEADERS,
        json={"folder": str(work), "path": "README.md", "text": "# Demo\n"},
    )
    log = page.get("/api/code/changes", params={"folder": str(work)}).json()
    edit = log["items"][0]["edit"]
    reply = page.post(
        "/api/code/revert",
        headers=HEADERS,
        json={"folder": str(work), "edit": edit, "confirm": True},
    )
    assert reply.status_code == 200, reply.text
    assert (work / "README.md").read_text(encoding="utf-8") == before


# --------------------------------------------------------------- the AI panel
class FakeServer:
    def __init__(self, running: bool = True) -> None:
        self.running = running

    def __call__(self) -> dict:
        if not self.running:
            return {"running": False, "model": None, "base_url": None}
        return {"running": True, "model": "bubba-test", "base_url": "http://127.0.0.1:8130/v1"}


def test_a_proposal_is_a_diff_and_not_a_write(page, work, monkeypatch) -> None:
    monkeypatch.setattr(codeview, "_server", FakeServer())
    reply_json = {
        "action": "write",
        "path": "pkg/app.py",
        "content": "def main():\n    print('hello')\n",
    }
    monkeypatch.setattr(
        codetask, "ask_json", lambda *args, **kwargs: (json.dumps(reply_json), "stop")
    )
    reply = page.post(
        "/api/code/propose",
        headers=HEADERS,
        json={"folder": str(work), "path": "pkg/app.py", "instruction": "say hello"},
    )
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["ok"] is True
    assert body["added"] == 1 and body["removed"] == 1
    assert "+    print('hello')" in body["diff"]
    # Nothing on disk changed, and the log is still empty.
    assert "hi" in (work / "pkg" / "app.py").read_text(encoding="utf-8")
    assert page.get("/api/code/changes", params={"folder": str(work)}).json()["total"] == 0


def test_a_proposal_naming_another_file_is_refused(page, work, monkeypatch) -> None:
    monkeypatch.setattr(codeview, "_server", FakeServer())
    other = {"action": "write", "path": "README.md", "content": "x\n"}
    monkeypatch.setattr(codetask, "ask_json", lambda *args, **kwargs: (json.dumps(other), "stop"))
    reply = page.post(
        "/api/code/propose",
        headers=HEADERS,
        json={"folder": str(work), "path": "pkg/app.py", "instruction": "change it"},
    )
    body = reply.json()
    assert body["ok"] is False
    assert "README.md" in body["reason"]


def test_a_proposal_with_no_server_is_a_409(page, work, monkeypatch) -> None:
    monkeypatch.setattr(codeview, "_server", FakeServer(running=False))
    reply = page.post(
        "/api/code/propose",
        headers=HEADERS,
        json={"folder": str(work), "path": "pkg/app.py", "instruction": "change it"},
    )
    assert reply.status_code == 409
    assert "Server page" in reply.json()["detail"]


def test_a_proposal_past_the_context_limit_says_so_plainly(page, work, monkeypatch) -> None:
    monkeypatch.setattr(codeview, "_server", FakeServer())

    def too_long(*args, **kwargs):
        raise RuntimeError(
            'the server answered HTTP 413: {"error": {"message": "prompt has 16300 tokens; '
            'the exact limit is 8192"}}'
        )

    monkeypatch.setattr(codetask, "ask_json", too_long)
    reply = page.post(
        "/api/code/propose",
        headers=HEADERS,
        json={"folder": str(work), "path": "pkg/app.py", "instruction": "change it"},
    )
    assert reply.status_code == 413
    detail = reply.json()["detail"]
    assert "16,300 tokens" in detail and "8,192" in detail
    assert "smaller file" in detail


def test_a_proposal_needs_an_instruction(page, work) -> None:
    reply = page.post(
        "/api/code/propose",
        headers=HEADERS,
        json={"folder": str(work), "path": "pkg/app.py", "instruction": "   "},
    )
    assert reply.status_code == 400


def test_an_apply_writes_the_proposed_text(page, work) -> None:
    reply = page.post(
        "/api/code/apply",
        headers=HEADERS,
        json={
            "folder": str(work),
            "path": "pkg/app.py",
            "text": "def main():\n    print('applied')\n",
            "reason": "applied in the AI panel",
        },
    )
    assert reply.status_code == 200, reply.text
    assert "applied" in (work / "pkg" / "app.py").read_text(encoding="utf-8")
    log = page.get("/api/code/changes", params={"folder": str(work)}).json()
    assert log["items"][0]["by"] == "agent"


def test_an_apply_outside_the_folder_is_refused(page, work, tmp_path) -> None:
    reply = page.post(
        "/api/code/apply",
        headers=HEADERS,
        json={"folder": str(work), "path": "../out.txt", "text": "no"},
    )
    assert reply.status_code == 400
    assert not (tmp_path / "out.txt").exists()


# --------------------------------------------------------------- small helpers
def test_counts_and_hunks_read_a_stored_diff() -> None:
    diff = "--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,3 @@\n one\n-two\n+TWO\n+three\n"
    assert codeview.diff_counts(diff) == (2, 1)
    hunks = codeview.hunks(diff)
    assert hunks[0]["old_start"] == 1 and hunks[0]["new_start"] == 1
    assert [line["kind"] for line in hunks[0]["lines"]] == ["same", "del", "add", "add"]


def test_the_edit_log_keeps_its_newest_entries(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(codetask, "LOG_DIR", tmp_path / "log")
    monkeypatch.setattr(codeview, "MAX_EDITS", 3)
    root = tmp_path / "work"
    root.mkdir()
    for index in range(5):
        codeview.save_text(root, "a.txt", f"text {index}\n", by="you")
    items = codeview._read_edits()  # noqa: SLF001 - the cap is the point
    assert len(items) == 3
    assert items[0]["path"] == "a.txt"
    assert items[0]["diff"].startswith("--- a/a.txt")
