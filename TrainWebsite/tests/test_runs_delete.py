"""Deleting a run, and listing a run folder that cannot be read.

Both tests work inside ``tmp_path``: the real ``runs/`` and ``exports/`` are
never touched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, jobs, metrics  # noqa: E402


@pytest.fixture()
def runs_root(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setattr(config, "RUNS", root)
    monkeypatch.setattr(config, "OUT_EXPORTS", tmp_path / "exports")
    (tmp_path / "exports").mkdir()
    return root


def _run(root: Path, run_id: str) -> Path:
    folder = root / run_id
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    (folder / "status.json").write_text(json.dumps({"state": "done"}), encoding="utf-8")
    return folder


def test_delete_run_removes_a_finished_run(runs_root):
    folder = _run(runs_root, "run-1")
    assert jobs.delete_run("run-1") == {"deleted": "run-1"}
    assert not folder.exists()


def test_delete_run_refuses_a_missing_run(runs_root):
    with pytest.raises(HTTPException) as caught:
        jobs.delete_run("nope")
    assert caught.value.status_code == 404


def test_delete_run_refuses_a_run_that_holds_the_lock(runs_root, monkeypatch):
    folder = _run(runs_root, "run-2")
    monkeypatch.setattr(jobs.trainer, "read_active_lock", lambda: {"run_id": "run-2", "pid": 4242})
    with pytest.raises(HTTPException) as caught:
        jobs.delete_run("run-2")
    assert caught.value.status_code == 409
    assert folder.exists(), "a refused delete must leave the folder alone"


def test_delete_run_refuses_a_run_that_is_exporting(runs_root, monkeypatch):
    folder = _run(runs_root, "run-3")
    monkeypatch.setattr(jobs.trainer, "read_active_lock", lambda: {})
    job = config.OUT_EXPORTS / "run-3" / "export_job.json"
    job.parent.mkdir(parents=True)
    job.write_text(json.dumps({"state": "running"}), encoding="utf-8")
    with pytest.raises(HTTPException) as caught:
        jobs.delete_run("run-3")
    assert caught.value.status_code == 409
    assert folder.exists()


def test_an_unreadable_run_is_listed_not_dropped(runs_root, monkeypatch):
    _run(runs_root, "good")
    broken = runs_root / "broken"
    broken.mkdir()
    (broken / "config.json").write_text("{not json", encoding="utf-8")

    def explode(run_id: str):
        if run_id == "broken":
            raise ValueError("config.json is not valid JSON")
        return {"id": run_id, "created_at": "2026-01-01"}

    monkeypatch.setattr(metrics, "summary", explode)
    items = metrics.list_runs()
    by_id = {item["id"]: item for item in items}
    assert "broken" in by_id, "an unreadable run must not vanish from the page"
    assert by_id["broken"]["status"] == "unreadable"
    assert "not valid JSON" in by_id["broken"]["error"]
