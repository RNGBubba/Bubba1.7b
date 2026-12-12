"""A locked JSON file must not lose a write, and must not spin forever.

The bug: on Windows, antivirus, the search indexer, a preview pane or another
thread can hold ``data/jobs/*.json`` (or its temp file) for a few milliseconds,
so ``os.replace`` raises ``WinError 5`` and the job record is lost.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import atomicio, config, datasets, site_store  # noqa: E402


def _access_denied(target: Path) -> PermissionError:
    """The real Windows error: WinError 5 on the destination file."""

    error = PermissionError(13, "Access is denied", str(target))
    error.winerror = 5  # type: ignore[attr-defined]
    return error


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(atomicio.time, "sleep", lambda _seconds: None)


def test_replace_locked_twice_then_writes(tmp_path, monkeypatch, no_sleep):
    target = tmp_path / "dl-20261211-035245-6ff6.json"
    real_replace = os.replace
    attempts = {"count": 0}

    def flaky(src, dst, *args, **kwargs):
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise _access_denied(Path(dst))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(atomicio.os, "replace", flaky)

    atomicio.atomic_write_json(target, {"id": "dl-1", "state": "running"})

    assert attempts["count"] == 3, "the writer must retry the two locks"
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "id": "dl-1",
        "state": "running",
    }
    assert not list(tmp_path.glob("*.tmp-*")), "no temp file is left behind"


def test_gives_up_after_the_last_retry_with_a_clear_error(tmp_path, monkeypatch, no_sleep):
    target = tmp_path / "dl-2.json"
    attempts = {"count": 0}

    def always_locked(src, dst, *args, **kwargs):
        attempts["count"] += 1
        raise _access_denied(Path(dst))

    monkeypatch.setattr(atomicio.os, "replace", always_locked)

    with pytest.raises(atomicio.LockedError) as caught:
        atomicio.atomic_write_json(target, {"id": "dl-2"})

    message = str(caught.value)
    assert attempts["count"] == atomicio.TRIES, "five tries, no more"
    assert str(target) in message
    assert "another program holds the file open" in message
    assert caught.value.path == target
    assert not target.exists()
    assert not list(tmp_path.glob("*.tmp-*")), "the temp file is removed on failure"


def test_two_threads_do_not_clash_on_the_temp_name(tmp_path, monkeypatch):
    names: list[str] = []
    lock = threading.Lock()
    real_temp = atomicio.temp_path

    def recording_temp(path):
        made = real_temp(path)
        with lock:
            names.append(made.name)
        return made

    monkeypatch.setattr(atomicio, "temp_path", recording_temp)
    folder = tmp_path / "jobs"
    errors: list[BaseException] = []

    def write(job_id: str) -> None:
        try:
            for _ in range(10):
                atomicio.atomic_write_json(folder / f"{job_id}.json", {"id": job_id})
        except BaseException as exc:  # noqa: BLE001 - the test reports it
            errors.append(exc)

    first = threading.Thread(target=write, args=("dl-a",))
    second = threading.Thread(target=write, args=("dl-b",))
    first.start()
    second.start()
    first.join()
    second.join()

    assert not errors
    assert len(set(names)) >= 2, "each thread carries its own temp name"
    for job_id in ("dl-a", "dl-b"):
        assert json.loads((folder / f"{job_id}.json").read_text(encoding="utf-8")) == {"id": job_id}
    assert not list(folder.glob("*.tmp-*"))


def test_the_site_job_record_uses_the_same_retry(tmp_path, monkeypatch, no_sleep):
    target = tmp_path / "job.json"
    real_replace = os.replace
    calls = {"count": 0}

    def locked_once(source, destination):
        if Path(destination) == target and calls["count"] == 0:
            calls["count"] += 1
            raise _access_denied(target)
        return real_replace(source, destination)

    monkeypatch.setattr(atomicio.os, "replace", locked_once)
    site_store.write_json(target, {"id": "proof", "state": "running"})

    assert calls["count"] == 1
    assert site_store.read_json(target) == {"id": "proof", "state": "running"}


def test_read_retries_and_then_skips_the_locked_file(tmp_path, monkeypatch):
    target = tmp_path / "dl-3.json"
    target.write_text('{"id": "dl-3"}', encoding="utf-8")
    calls = {"count": 0}
    real_open = Path.open

    def locked_open(self, *args, **kwargs):
        if self == target:
            calls["count"] += 1
            raise _access_denied(self)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", locked_open)
    monkeypatch.setattr(atomicio.time, "sleep", lambda _seconds: None)

    assert atomicio.read_json_retry(target, {"skipped": True}) == {"skipped": True}
    assert calls["count"] == 4, "a few reads, then the one file is skipped"


def test_locked_job_file_keeps_the_job_readable(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_JOBS", tmp_path)

    def always_locked(_path, _payload):
        raise atomicio.LockedError("cannot save: another program holds the file open", Path("x"))

    monkeypatch.setattr(atomicio, "atomic_write_json", always_locked)

    job = {"id": "dl-4", "state": "running", "rows_done": 10, "_staging": "hidden"}
    assert datasets._persist(job) is False
    assert "could not be saved" in job["record_error"]
    # The page reads the in-memory record, so the download is not silent.
    shown = datasets._public(job)
    assert shown["record_error"] == job["record_error"]
    assert "_staging" not in shown
    assert shown["rows_done"] == 10


def test_job_file_shape_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_JOBS", tmp_path)
    job = {"id": "dl-5", "state": "completed", "rows_done": 3, "_staging": "hidden"}

    assert datasets._persist(job) is True
    saved = json.loads((tmp_path / "dl-5.json").read_text(encoding="utf-8"))
    assert saved == {"id": "dl-5", "state": "completed", "rows_done": 3}
    assert "\n" in (tmp_path / "dl-5.json").read_text(encoding="utf-8")
    assert not list(tmp_path.glob("*.tmp-*"))
