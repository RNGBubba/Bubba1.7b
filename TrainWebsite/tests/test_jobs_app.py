"""TW-07, TW-09, TW-13: run lock, log rotation and the dataset lock.

No trainer is started: ``subprocess.Popen`` is replaced by a fake process that
stays alive until the test releases it.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi import HTTPException

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, jobs  # noqa: E402


class FakeProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.done = threading.Event()

    def poll(self) -> int | None:
        return 0 if self.done.is_set() else None

    def wait(self, timeout: float | None = None) -> int:
        self.done.wait(timeout)
        return 0


@pytest.fixture()
def runs(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setattr(config, "RUNS", root)
    return root


@pytest.fixture()
def fake_popen(monkeypatch):
    created: list[FakeProcess] = []
    watchers_before = {thread.name for thread in threading.enumerate()}

    def factory(*args, **kwargs):
        process = FakeProcess(pid=os.getpid())
        created.append(process)
        return process

    monkeypatch.setattr(jobs.subprocess, "Popen", factory)
    yield created
    # Let every watchdog finish while config.RUNS still points at tmp_path.
    # Otherwise the thread writes a stray status.json into the real runs/.
    for process in created:
        process.done.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        alive = {
            thread.name
            for thread in threading.enumerate()
            if thread.name.startswith("watch-") and thread.name not in watchers_before
        }
        if not alive:
            break
        time.sleep(0.02)


def _run_config(dataset_id: str = "ds-1") -> dict:
    return {"dataset_id": dataset_id, "model": "non-moe", "name": "test run"}


def _wait_status(runs: Path, run_id: str, want_pid: bool = False) -> dict:
    """Wait for the launch thread, and return the run status it reached."""

    status: dict = {}
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        path = runs / run_id / "status.json"
        if path.is_file():
            status = json.loads(path.read_text(encoding="utf-8"))
            if not want_pid or status.get("pid"):
                return status
        time.sleep(0.02)
    return status


def _wait_spawn(created: list) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not created:
        time.sleep(0.02)


def test_start_writes_status_lock_and_active_lock(runs, fake_popen):
    manager = jobs.TrainingManager()
    run_id = manager.start(_run_config())

    folder = runs / run_id
    status = _wait_status(runs, run_id, want_pid=True)
    assert status["pid"] == os.getpid()
    assert status["state"] in {"starting", "running"}

    lock = json.loads((folder / "LOCK").read_text(encoding="utf-8"))
    assert lock["dataset_id"] == "ds-1"
    assert lock["pid"] == os.getpid()

    active = json.loads((runs / ".active.lock").read_text(encoding="utf-8"))
    assert active["run_id"] == run_id
    assert active["pid"] == os.getpid()

    fake_popen[0].done.set()


def test_second_start_is_refused_by_the_cross_process_lock(runs, fake_popen):
    manager = jobs.TrainingManager()
    manager.start(_run_config())
    with pytest.raises(HTTPException) as exc:
        manager.start(_run_config())
    assert exc.value.status_code == 409
    _wait_spawn(fake_popen)
    fake_popen[0].done.set()


def test_start_returns_before_the_snapshot_finishes(runs, fake_popen, monkeypatch):
    """The page must not wait for a snapshot: the launch runs in the background."""

    released = threading.Event()

    def slow_snapshot(*args, **kwargs):
        released.wait(5)
        raise RuntimeError("stopped by the test")

    monkeypatch.setattr(jobs.snapshots, "snapshot_model", slow_snapshot)
    payload = _run_config()
    payload["model_path"] = str(runs / "not-a-model")
    monkeypatch.setattr(
        jobs.TrainingManager, "_export_folder", staticmethod(lambda config: "bubba-test")
    )
    manager = jobs.TrainingManager()
    started = time.monotonic()
    run_id = manager.start(payload)
    elapsed = time.monotonic() - started
    assert elapsed < 1.0
    status = _wait_status(runs, run_id)
    assert status["state"] == "starting"
    assert "snapshot" in status["message"]
    released.set()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            status = json.loads((runs / run_id / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # Windows can refuse a read for the instant an atomic replace runs.
            status = {}
        if status.get("state") == "failed":
            break
        time.sleep(0.02)
    assert status["state"] == "failed"
    assert "stopped by the test" in status["message"]


def _wait_until(runs: Path, run_id: str, want, timeout: float = 5.0) -> dict:
    """Wait for a status the test is looking for, and return the last one."""

    status: dict = {}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            status = json.loads((runs / run_id / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            status = {}
        if want(status):
            return status
        time.sleep(0.02)
    return status


def _copy_stage(monkeypatch, runs: Path, snapshot) -> None:
    """Route a start through the snapshot stage, with no real weights."""

    monkeypatch.setattr(
        jobs.TrainingManager, "_export_folder", staticmethod(lambda config: "bubba-7b-a1b")
    )
    monkeypatch.setattr(jobs.snapshots, "model_dir", lambda folder: runs)
    monkeypatch.setattr(jobs.snapshots, "folder_bytes", lambda path: 13_800_000_000)
    monkeypatch.setattr(jobs.snapshots, "snapshot_model", snapshot)


def test_the_snapshot_stage_and_its_bytes_reach_the_run_record(runs, fake_popen, monkeypatch):
    """The page reads these: the copy stage, the real bytes, and the error."""

    released = threading.Event()
    entered = threading.Event()

    def snapshot(*args, **kwargs):
        entered.set()
        kwargs["progress"](3_000_000_000, 13_800_000_000)
        released.wait(5)
        raise RuntimeError("the copy died on purpose")

    _copy_stage(monkeypatch, runs, snapshot)
    manager = jobs.TrainingManager()
    run_id = manager.start(_run_config())
    assert entered.wait(5)

    status = _wait_until(runs, run_id, lambda s: (s.get("launch") or {}).get("percent") == 21)
    launch = status["launch"]
    assert launch["stage"] == "copy"
    assert launch["done_bytes"] == 3_000_000_000
    assert launch["total_bytes"] == 13_800_000_000
    assert "copying the snapshot" in launch["message"]
    assert "the trainer starts after the copy" in status["message"]

    released.set()
    status = _wait_until(runs, run_id, lambda s: s.get("state") == "failed")
    assert status["state"] == "failed"
    assert status["launch"]["stage"] == "failed"
    assert "the copy died on purpose" in status["launch"]["error"]
    assert "the copy died on purpose" in status["message"]
    assert not fake_popen, "no trainer may be launched after a failed copy"


def test_a_launch_error_is_recorded_even_after_the_run_was_stopped(runs, fake_popen, monkeypatch):
    """The silent case: stop during the copy, then the copy raises. Keep it."""

    entered = threading.Event()
    released = threading.Event()

    def snapshot(*args, **kwargs):
        entered.set()
        released.wait(5)
        raise RuntimeError("the copy died after the stop")

    _copy_stage(monkeypatch, runs, snapshot)
    monkeypatch.setattr(config, "pid_alive", lambda pid: False)
    manager = jobs.TrainingManager()
    run_id = manager.start(_run_config())
    assert entered.wait(5)

    manager.stop(run_id)
    status = _wait_until(runs, run_id, lambda s: s.get("state") == "stopped")
    assert status["state"] == "stopped"

    released.set()
    status = _wait_until(runs, run_id, lambda s: (s.get("launch") or {}).get("stage") == "failed")
    assert status["state"] == "stopped"
    assert "the copy died after the stop" in status["launch"]["error"]
    assert "the launch stopped with an error" in status["launch"]["message"]
    assert "the copy died after the stop" in status["error"]


def test_a_stop_during_the_copy_says_no_trainer_ran(runs, fake_popen, monkeypatch):
    entered = threading.Event()
    released = threading.Event()

    def snapshot(*args, **kwargs):
        entered.set()
        while not kwargs["cancel"]():
            time.sleep(0.01)
        # Let the stop record land first, so this test proves the copy's own
        # sentence is the one the page ends with.
        released.wait(5)
        raise jobs.snapshots.SnapshotCancelled(
            "the snapshot copy of bubba-7b-a1b was stopped at 3.0 GB of 13.8 GB, so the "
            "half-copied folder was removed and the trainer never started"
        )

    _copy_stage(monkeypatch, runs, snapshot)
    monkeypatch.setattr(config, "pid_alive", lambda pid: False)
    manager = jobs.TrainingManager()
    run_id = manager.start(_run_config())
    assert entered.wait(5)

    manager.stop(run_id)
    _wait_until(runs, run_id, lambda s: s.get("state") == "stopped")
    released.set()
    status = _wait_until(runs, run_id, lambda s: (s.get("launch") or {}).get("stage") == "stopped")
    assert status["state"] == "stopped"
    assert "nothing is running" in status["message"]
    assert "never started" in status["message"]
    assert not fake_popen, "a stopped run must not spawn a trainer"


def test_cleanup_says_a_run_that_never_reached_a_trainer_never_ran(runs, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SNAPSHOTS", tmp_path / "snapshots")
    run_id = "20260101-000000-abcd"
    folder = runs / run_id
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps({"name": "never", "dataset_id": "ds-1"}), encoding="utf-8"
    )
    (folder / "status.json").write_text(
        json.dumps(
            {
                "state": "starting",
                "pid": None,
                "message": "copying the snapshot of bubba-7b-a1b",
                "launch": {"stage": "copy", "message": "copying", "started_at": "x"},
            }
        ),
        encoding="utf-8",
    )

    jobs.TrainingManager().cleanup_stale()

    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert "nothing is running" in status["message"]
    assert "no trainer ran" in status["message"]
    assert status["launch"]["stage"] == "failed"


def test_stale_active_lock_is_cleared_and_says_what_it_found(runs, fake_popen):
    (runs / ".active.lock").write_text(
        json.dumps({"run_id": "gone", "pid": 999_999}), encoding="utf-8"
    )
    manager = jobs.TrainingManager()
    run_id = manager.start(_run_config())
    status = _wait_status(runs, run_id, want_pid=True)
    active = json.loads((runs / ".active.lock").read_text(encoding="utf-8"))
    assert active["run_id"] == run_id
    assert "stale run lock" in status["message"]
    assert "run gone" in status["message"]
    assert "999999" in status["message"]
    _wait_spawn(fake_popen)
    fake_popen[0].done.set()


def test_stop_writes_the_stop_file_before_terminating(runs, fake_popen, monkeypatch):
    manager = jobs.TrainingManager()
    run_id = manager.start(_run_config())
    killed: list[int] = []
    monkeypatch.setattr(config, "pid_alive", lambda pid: False)
    monkeypatch.setattr(config, "kill_tree", lambda pid: killed.append(pid))

    manager.stop(run_id)

    assert (runs / run_id / "STOP").is_file()
    deadline = time.monotonic() + 5
    state = ""
    while time.monotonic() < deadline:
        try:
            state = json.loads((runs / run_id / "status.json").read_text(encoding="utf-8"))[
                "state"
            ]
        except (OSError, ValueError, KeyError):
            # Windows can refuse a read for the instant an atomic replace runs.
            state = ""
        if state == "stopped":
            break
        time.sleep(0.02)
    assert state == "stopped"
    assert killed == []
    for process in fake_popen:
        process.done.set()


def test_dataset_in_use_reads_the_run_lock(runs):
    run_id = "20260101-000000-abcd"
    folder = runs / run_id
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps({"name": "held", "dataset_id": "ds-1"}), encoding="utf-8"
    )
    (folder / "status.json").write_text(
        json.dumps({"state": "running", "pid": os.getpid()}), encoding="utf-8"
    )
    (folder / "LOCK").write_text(json.dumps({"dataset_id": "ds-1"}), encoding="utf-8")

    manager = jobs.TrainingManager()
    assert manager.dataset_in_use("ds-1") == run_id
    assert manager.dataset_in_use("ds-2") is None

    (folder / "status.json").write_text(
        json.dumps({"state": "completed", "pid": os.getpid()}), encoding="utf-8"
    )
    assert manager.dataset_in_use("ds-1") is None


def test_rotate_log_keeps_one_previous_file(tmp_path):
    path = tmp_path / "doctor.log"
    path.write_bytes(b"x" * 64)
    jobs._rotate_log(path, max_bytes=16)
    assert path.exists() is False
    assert (tmp_path / "doctor.log.1").read_bytes() == b"x" * 64


def test_rotate_log_leaves_a_small_file_alone(tmp_path):
    path = tmp_path / "export.log"
    path.write_bytes(b"x" * 8)
    jobs._rotate_log(path, max_bytes=16)
    assert path.read_bytes() == b"x" * 8
    assert not (tmp_path / "export.log.1").exists()


def test_trainer_log_uses_a_rotating_handler(tmp_path):
    pytest.importorskip("torch")
    import logging.handlers

    sys.path.insert(0, str(TRAINWEBSITE / "trainer"))
    import train  # noqa: E402

    train.setup_logging(tmp_path)
    rotating = [
        handler
        for handler in train.LOG.handlers
        if isinstance(handler, logging.handlers.RotatingFileHandler)
    ]
    assert rotating, "train.log must be written through a RotatingFileHandler"
    assert rotating[0].maxBytes == 10 * 1024 * 1024
    assert rotating[0].backupCount == 3
    train.LOG.handlers.clear()
