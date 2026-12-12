"""Merge safety: one retry, and never a merge without the run lock.

A merge writes the model folder, so a merge that runs twice at once can promote
a half-written model. A merge that fails must never stay in a running state: it
is retried once, then recorded as failed with the reason the run page shows.

Nothing here loads a model: the merge is a fake, so the tests are fast and never
touch the real ``exports/``, ``runs/`` or ``snapshots/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, jobs, serving, snapshots  # noqa: E402

RUN_ID = "20261210-120000-abcd"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture()
def site(tmp_path, monkeypatch):
    exports = tmp_path / "exports"
    model = exports / "bubba-test"
    _write(model / "config.json", '{"model_type": "bubba"}')
    _write(model / "model.safetensors", "old weights" * 40)
    _write(model / "lineage.json", json.dumps({"tokens_total": 4000, "step": 40}))
    out = tmp_path / "TrainWebsite" / "exports"
    out.mkdir(parents=True)
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(config, "PROJECT", tmp_path)
    monkeypatch.setattr(config, "ROOT", tmp_path / "TrainWebsite")
    monkeypatch.setattr(config, "MODEL_ROOTS", [exports])
    monkeypatch.setattr(config, "OUT_EXPORTS", out)
    monkeypatch.setattr(config, "RUNS", runs)
    monkeypatch.setattr(config, "SNAPSHOTS", tmp_path / "snapshots")
    monkeypatch.setattr(config, "DATA", tmp_path / "TrainWebsite" / "data")
    monkeypatch.setattr(config, "LOGS", tmp_path / "TrainWebsite" / "logs")
    monkeypatch.setattr(serving, "STATE_PATH", config.DATA / "serving.json")
    monkeypatch.setattr(serving, "LOG_PATH", config.LOGS / "serving.log")
    config.DATA.mkdir(parents=True, exist_ok=True)
    config.LOGS.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(exports=exports, model=model, out=out, runs=runs, tmp=tmp_path)


def _run(site) -> Path:
    folder = site.runs / RUN_ID
    _write(
        folder / "config.json",
        json.dumps(
            {
                "run_id": RUN_ID,
                "model": "bubba-test",
                "model_folder": "bubba-test",
                "model_path": str(site.model),
            }
        ),
    )
    _write(folder / "status.json", json.dumps({"state": "stopped", "tokens_seen": 500}))
    step = folder / "checkpoints" / "step_000010"
    _write(step / "adapter.json", json.dumps({"step": 10, "disabled_sidecars": []}))
    _write(step / "adapter.safetensors", "adapter")
    _write(step / "state.json", json.dumps({"step": 10, "tokens_seen": 500}))
    return folder


def test_a_merge_that_fails_once_is_retried_and_succeeds(site, monkeypatch):
    folder = _run(site)
    calls: list[str] = []

    def flaky(run_id: str):
        calls.append(run_id)
        if len(calls) == 1:
            raise snapshots.SnapshotError("the GPU was busy")
        return {
            "ok": True,
            "folder": "bubba-test",
            "tokens_total": 4500,
            "message": "bubba-test now holds run x: 4,500 tokens seen",
        }

    monkeypatch.setattr(snapshots, "merge_and_promote", flaky)
    monkeypatch.setattr(jobs.trainer, "read_active_lock", lambda: {"run_id": RUN_ID, "pid": 1})

    jobs.trainer._merge(RUN_ID)

    status = config.read_json(folder / "status.json", {})
    assert calls == [RUN_ID, RUN_ID], "the merge must be tried twice"
    assert status["merge"]["state"] == "done"
    assert status["merge"]["tokens_total"] == 4500


def test_a_merge_refuses_to_run_without_the_run_lock(site, monkeypatch):
    folder = _run(site)
    calls: list[str] = []
    monkeypatch.setattr(snapshots, "merge_and_promote", lambda run_id: calls.append(run_id) or {})
    monkeypatch.setattr(jobs.trainer, "read_active_lock", lambda: {})
    monkeypatch.setattr(
        jobs.trainer,
        "_take_active_lock",
        lambda run_id, pid: (_ for _ in ()).throw(
            HTTPException(status_code=409, detail="run other is still active (pid 99)")
        ),
    )

    jobs.trainer._merge(RUN_ID)

    status = config.read_json(folder / "status.json", {})
    assert calls == [], "a merge must not run while the lock is not held"
    assert status["merge"]["state"] == "failed"
    assert "cannot merge" in status["merge"]["message"]
    assert "other" in status["merge"]["message"]
