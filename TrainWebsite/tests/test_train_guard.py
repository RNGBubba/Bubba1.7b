"""One trainer at a time, without counting this run as a second one.

The venv ``python.exe`` on this machine is a launcher: it starts the real
interpreter as a child with the same command line. That pair refused every start
with "another training run is active", so these tests pin the rule: this process
and its launchers are this run, a wrapper left by a finished run is not a
trainer, and a real second trainer is still refused.
"""

from __future__ import annotations

import json
import os
import sys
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


class FakeProcess:
    """A psutil process with a fixed command line and parent."""

    def __init__(self, pid: int, args: list[str], parent: FakeProcess | None = None) -> None:
        self.pid = pid
        self.info = {"pid": pid, "cmdline": args}
        self._parent = parent

    def parent(self) -> FakeProcess | None:
        return self._parent


def _install(monkeypatch, processes: list[FakeProcess], chain: dict[int, FakeProcess | None]):
    by_pid = {process.info["pid"]: process for process in processes}

    def process_iter(attrs=None):
        return iter(processes)

    def process(pid: int):
        return chain.get(pid) or FakeProcess(pid, [])

    monkeypatch.setattr(psutil, "process_iter", process_iter)
    monkeypatch.setattr(psutil, "Process", process)
    return by_pid


def _config(runs: Path, run_id: str, state: str) -> None:
    folder = runs / run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (folder / "status.json").write_text(
        json.dumps({"state": state, "step": 3, "pid": 4242}), encoding="utf-8"
    )


def _trainer(pid: int, run_id: str, parent=None) -> FakeProcess:
    return FakeProcess(
        pid,
        [
            "python.exe",
            "-u",
            str(TRAINWEBSITE / "trainer" / "train.py"),
            "--config",
            str(TRAINWEBSITE / "runs" / run_id / "config.json"),
        ],
        parent,
    )


@pytest.fixture()
def runs(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setattr(train, "ROOT", root)
    # ``training_processes`` builds the status path from the module file, so point
    # that at the same sandbox through the run id lookup.
    monkeypatch.setattr(train, "__file__", str(tmp_path / "trainer" / "train.py"))
    (tmp_path / "trainer").mkdir()
    return root


def test_this_run_and_its_launcher_are_one_trainer(monkeypatch, runs):
    _config(runs, "run-a", "starting")
    launcher = _trainer(8204, "run-a")
    child = _trainer(os.getpid(), "run-a", parent=launcher)
    _install(monkeypatch, [launcher, child], {os.getpid(): child, 8204: launcher})

    assert train.training_processes() == []


def test_a_real_second_trainer_is_still_refused(monkeypatch, runs):
    _config(runs, "run-a", "running")
    _config(runs, "run-b", "starting")
    other = _trainer(999, "run-b")
    _install(monkeypatch, [other], {os.getpid(): FakeProcess(os.getpid(), [])})

    found = train.training_processes()
    assert [(item["pid"], item["run_id"]) for item in found] == [(999, "run-b")]
    assert found[0]["state"] == "starting"


def test_a_wrapper_left_by_a_finished_run_is_not_a_trainer(monkeypatch, runs):
    _config(runs, "run-done", "completed")
    leftover = _trainer(777, "run-done")
    _install(monkeypatch, [leftover], {os.getpid(): FakeProcess(os.getpid(), [])})

    assert train.training_processes() == []


def test_a_command_line_that_merely_mentions_train_py_is_ignored(monkeypatch, runs):
    talker = FakeProcess(555, ["bash.exe", "-c", "echo train.py is slow"])
    _install(monkeypatch, [talker], {os.getpid(): FakeProcess(os.getpid(), [])})

    assert train.training_processes() == []


def test_a_refusal_says_what_it_found_and_fails_the_run(monkeypatch, runs):
    _config(runs, "run-a", "running")
    _config(runs, "run-b", "starting")
    other = _trainer(999, "run-a")
    _install(monkeypatch, [other], {os.getpid(): FakeProcess(os.getpid(), [])})

    with pytest.raises(SystemExit) as caught:
        train.refuse_second_trainer("run-b", runs / "run-b")

    assert caught.value.code == 2
    status = json.loads((runs / "run-b" / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert "another training run is active" in status["message"]
    assert "pid 999" in status["message"]
    assert "step 3" in status["message"]
