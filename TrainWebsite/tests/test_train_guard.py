"""One trainer at a time: the lock, the heartbeat and the process must agree.

A pid in a status file is not proof that a trainer is alive.  A pid can be gone,
reused by another program, or left behind by an older run.  A run counts as
alive only when its run lock is held, its heartbeat is fresh, and the process
named by its owner file is still our trainer for that run.  A live run must
block a new one and say which run it is and when it started.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))
if str(TRAINWEBSITE / "trainer") not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE / "trainer"))

psutil = pytest.importorskip("psutil")
torch = pytest.importorskip("torch")  # noqa: F841 - the trainer imports it
import train  # noqa: E402  (trainer/train.py, on the path above)

STARTED_AT = "2026-12-12T10:00:00+00:00"


class FakeProcess:
    """A psutil process with a fixed command line, start time and parent."""

    def __init__(
        self,
        pid: int,
        args: list[str],
        create_time: float = 1000.0,
        parent: FakeProcess | None = None,
    ) -> None:
        self.pid = pid
        self.info = {"pid": pid, "cmdline": args}
        self._create_time = create_time
        self._parent = parent

    def create_time(self) -> float:
        return self._create_time

    def cmdline(self) -> list[str]:
        return self.info["cmdline"]

    def parent(self) -> FakeProcess | None:
        return self._parent


def _install(monkeypatch, processes: list[FakeProcess], chain: dict[int, FakeProcess | None]):
    def process_iter(attrs=None):
        return iter(processes)

    def process(pid: int):
        return chain.get(pid) or FakeProcess(pid, [], create_time=0.0)

    monkeypatch.setattr(psutil, "process_iter", process_iter)
    monkeypatch.setattr(psutil, "Process", process)
    return {process.info["pid"]: process for process in processes}


def _trainer_args(run_dir: Path) -> list[str]:
    return [
        "python.exe",
        "-u",
        str(TRAINWEBSITE / "trainer" / "train.py"),
        "--config",
        str(run_dir / "config.json"),
    ]


def _write_run(
    runs: Path,
    run_id: str,
    *,
    state: str = "running",
    owner_pid: int = 999,
    create_time: float = 1000.0,
    heartbeat_age: float = 0.0,
    started_at: str = STARTED_AT,
) -> Path:
    folder = runs / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "status.json").write_text(
        json.dumps({"state": state, "step": 3, "pid": owner_pid}), encoding="utf-8"
    )
    (folder / "owner.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "pid": owner_pid,
                "pid_create_time": create_time,
                "started_at": started_at,
                "config_path": str(folder / "config.json"),
            }
        ),
        encoding="utf-8",
    )
    (folder / "heartbeat.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "pid": owner_pid,
                "epoch": time.time() - heartbeat_age,
                "at": "2026-12-12T10:05:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    return folder


_HOLD_LOCK = """
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from app.lockfile import file_lock
with file_lock(Path(sys.argv[1]), timeout=5):
    print("locked", flush=True)
    time.sleep(60)
"""


@contextmanager
def _held_lock(path: Path):
    """Hold a real OS lock in another process, as a live trainer does."""

    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK, str(path), str(TRAINWEBSITE)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None and proc.stderr is not None
    ready = proc.stdout.readline().strip()
    if ready != "locked":
        error = proc.stderr.read()
        proc.kill()
        proc.wait(timeout=5)
        raise AssertionError(f"lock helper did not start: {ready!r} {error!r}")
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


@pytest.fixture()
def runs(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setattr(train, "ROOT", tmp_path)
    # The old guard builds the status path from the module file.  Point that at
    # the sandbox too, so this test also fails before the rule is fixed.
    monkeypatch.setattr(train, "__file__", str(tmp_path / "trainer" / "train.py"))
    (tmp_path / "trainer").mkdir()
    return root


def _current_process() -> FakeProcess:
    return FakeProcess(os.getpid(), [], create_time=1.0)


def test_a_dead_owner_pid_does_not_block(monkeypatch, runs):
    folder = _write_run(runs, "run-a", owner_pid=424242)
    other = FakeProcess(999, _trainer_args(folder), create_time=1000.0)
    _install(monkeypatch, [other], {os.getpid(): _current_process(), 999: other})

    with _held_lock(folder / "run.lock"):
        assert train.training_processes() == []


def test_a_pid_reused_by_a_different_command_does_not_block(monkeypatch, runs):
    folder = _write_run(runs, "run-a", owner_pid=999, create_time=1000.0)
    # These arguments name train.py, but notepad.exe is not our trainer.
    reused = FakeProcess(
        999,
        ["notepad.exe", str(TRAINWEBSITE / "trainer" / "train.py"), "--config", str(folder / "config.json")],
        create_time=1000.0,
    )
    _install(monkeypatch, [reused], {os.getpid(): _current_process(), 999: reused})

    with _held_lock(folder / "run.lock"):
        assert train.training_processes() == []


def test_a_stale_heartbeat_with_a_held_lock_does_not_block(monkeypatch, runs):
    folder = _write_run(runs, "run-a", owner_pid=999, create_time=1000.0, heartbeat_age=300)
    other = FakeProcess(999, _trainer_args(folder), create_time=1000.0)
    _install(monkeypatch, [other], {os.getpid(): _current_process(), 999: other})

    with _held_lock(folder / "run.lock"):
        assert train.training_processes() == []


def test_a_free_lock_with_a_fresh_heartbeat_does_not_block(monkeypatch, runs):
    folder = _write_run(runs, "run-a", owner_pid=999, create_time=1000.0)
    other = FakeProcess(999, _trainer_args(folder), create_time=1000.0)
    _install(monkeypatch, [other], {os.getpid(): _current_process(), 999: other})

    assert train.training_processes() == []


def test_a_finished_run_does_not_block(monkeypatch, runs):
    folder = _write_run(runs, "run-a", state="completed", owner_pid=999, create_time=1000.0)
    other = FakeProcess(999, _trainer_args(folder), create_time=1000.0)
    _install(monkeypatch, [other], {os.getpid(): _current_process(), 999: other})

    with _held_lock(folder / "run.lock"):
        assert train.training_processes() == []


def test_this_process_is_not_counted_as_another_run(monkeypatch, runs):
    folder = _write_run(runs, "run-a", owner_pid=os.getpid(), create_time=1.0)
    me = FakeProcess(os.getpid(), _trainer_args(folder), create_time=1.0)
    _install(monkeypatch, [me], {os.getpid(): me})

    assert train.training_processes() == []


def test_a_live_run_in_another_root_still_blocks(monkeypatch, runs, tmp_path):
    other_root = tmp_path / "other-runs"
    other_root.mkdir()
    folder = _write_run(other_root, "run-x", owner_pid=999, create_time=1000.0)
    _write_run(runs, "run-b", state="starting", owner_pid=1001, create_time=1001.0)
    other = FakeProcess(999, _trainer_args(folder), create_time=1000.0)
    _install(monkeypatch, [other], {os.getpid(): _current_process(), 999: other})

    with _held_lock(folder / "run.lock"):
        found = train.training_processes(runs / "run-b")
        assert [(item["pid"], item["run_id"]) for item in found] == [(999, "run-x")]


def test_a_live_run_blocks_and_names_the_run_and_start_time(monkeypatch, runs):
    folder = _write_run(runs, "run-a", owner_pid=999, create_time=1000.0)
    _write_run(runs, "run-b", state="starting", owner_pid=1001, create_time=1001.0)
    other = FakeProcess(999, _trainer_args(folder), create_time=1000.0)
    _install(monkeypatch, [other], {os.getpid(): _current_process(), 999: other})

    with _held_lock(folder / "run.lock"):
        found = train.training_processes()
        assert [(item["pid"], item["run_id"]) for item in found] == [(999, "run-a")]
        assert found[0]["started_at"] == STARTED_AT
        assert found[0]["step"] == 3

        with pytest.raises(SystemExit) as caught:
            train.refuse_second_trainer("run-b", runs / "run-b")

    assert caught.value.code == 2
    status = json.loads((runs / "run-b" / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert "another training run is active" in status["message"]
    assert "run-a" in status["message"]
    assert f"since {STARTED_AT}" in status["message"]
    assert "pid 999" in status["message"]
    assert "step 3" in status["message"]
