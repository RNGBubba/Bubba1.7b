"""Piece C4: the train -> snapshot -> merge -> use loop.

A run that finishes, a run stopped by hand and a run that stops on an error all
keep the work their newest checkpoint holds. A run with no checkpoint leaves the
weights alone and says so. A merge that fails the sidecar check never replaces
the weights. The model list has one entry per name, and a server that started
before a merge is marked stale.

Nothing here loads a model: the merge and the check are fakes, so the tests are
fast and never touch the real ``exports/``, ``runs/`` or ``snapshots/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, jobs, serving, snapshots  # noqa: E402

RUN_ID = "20261210-120000-abcd"


def _utc(text: str) -> float:
    """A UTC timestamp, so the test does not depend on the machine's time zone."""

    from datetime import datetime, timezone

    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture()
def site(tmp_path, monkeypatch):
    """A fake exports root, runs root and snapshot root under tmp_path."""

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


def _run(site, *, state: str, tokens_seen: int = 500, checkpoint: bool = True) -> Path:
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
    _write(folder / "status.json", json.dumps({"state": state, "tokens_seen": tokens_seen}))
    if checkpoint:
        step = folder / "checkpoints" / "step_000010"
        _write(step / "adapter.json", json.dumps({"step": 10, "disabled_sidecars": []}))
        _write(step / "adapter.safetensors", "adapter")
        _write(step / "state.json", json.dumps({"step": 10, "tokens_seen": tokens_seen}))
    return folder


def _stub_merge(monkeypatch, calls: list[str]):
    def fake(run_id: str):
        calls.append(run_id)
        return {
            "ok": True,
            "folder": "bubba-test",
            "tokens_total": 4500,
            "message": "bubba-test now holds run x: 4,500 tokens seen",
        }

    monkeypatch.setattr(snapshots, "merge_and_promote", fake)


# ------------------------------------------------------------------ the merge
@pytest.mark.parametrize("state", ["completed", "stopped", "failed"])
def test_a_run_keeps_its_work_whatever_its_state(site, monkeypatch, state):
    _run(site, state=state)
    calls: list[str] = []
    _stub_merge(monkeypatch, calls)

    jobs.trainer._merge(RUN_ID)

    status = config.read_json(site.runs / RUN_ID / "status.json", {})
    assert calls == [RUN_ID]
    assert status["merge"]["state"] == "done"
    assert status["merge"]["tokens_total"] == 4500
    assert status["tokens_total"] == 4500


def test_a_run_with_no_checkpoint_leaves_the_weights_alone(site, monkeypatch):
    _run(site, state="stopped", checkpoint=False)
    calls: list[str] = []
    _stub_merge(monkeypatch, calls)

    jobs.trainer._merge(RUN_ID)

    status = config.read_json(site.runs / RUN_ID / "status.json", {})
    assert calls == []
    assert status["merge"]["state"] == "skipped"
    assert "no checkpoint" in status["merge"]["message"]
    assert (site.model / "model.safetensors").read_text(encoding="utf-8") == "old weights" * 40


def test_a_run_from_another_folder_is_not_merged_into_exports(site, monkeypatch):
    folder = _run(site, state="completed")
    cfg = config.read_json(folder / "config.json", {})
    cfg["model_path"] = str(site.tmp / "elsewhere")
    config.write_json(folder / "config.json", cfg)
    calls: list[str] = []
    _stub_merge(monkeypatch, calls)

    jobs.trainer._merge(RUN_ID)

    status = config.read_json(folder / "status.json", {})
    assert calls == []
    assert status["merge"]["state"] == "skipped"
    assert "exports/" in status["merge"]["message"]


def test_the_watchdog_merges_a_run_stopped_by_hand(site, monkeypatch):
    folder = _run(site, state="stopping")
    (folder / "STOP").write_text("stop\n", encoding="utf-8")
    merged: list[str] = []
    monkeypatch.setattr(jobs.trainer, "_merge", lambda run_id: merged.append(run_id))
    monkeypatch.setattr(jobs.trainer, "_release_active_lock", lambda run_id: None)

    class Process:
        def wait(self, timeout=None):
            return 0

    jobs.trainer._watch(RUN_ID, Process())

    status = config.read_json(folder / "status.json", {})
    assert status["state"] == "stopped"
    assert merged == [RUN_ID]


def test_the_watchdog_merges_a_run_that_failed(site, monkeypatch):
    folder = _run(site, state="running")
    merged: list[str] = []
    monkeypatch.setattr(jobs.trainer, "_merge", lambda run_id: merged.append(run_id))
    monkeypatch.setattr(jobs.trainer, "_release_active_lock", lambda run_id: None)

    class Process:
        def wait(self, timeout=None):
            return 1

    jobs.trainer._watch(RUN_ID, Process())

    status = config.read_json(folder / "status.json", {})
    assert status["state"] == "failed"
    assert merged == [RUN_ID]


def test_a_merge_that_fails_the_check_keeps_the_old_weights(site, monkeypatch):
    _run(site, state="stopped")
    staging = site.out / RUN_ID / "current"

    def fake_merge(argv, **kwargs):
        _write(staging / "config.json", '{"model_type": "bubba"}')
        _write(staging / "model.safetensors", "merged weights" * 30)
        return 0

    def fake_check(argv, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="mismatch: liquid still open\n")

    monkeypatch.setattr(snapshots.subprocess, "call", fake_merge)
    monkeypatch.setattr(snapshots.subprocess, "run", fake_check)

    with pytest.raises(snapshots.SnapshotError) as caught:
        snapshots.merge_and_promote(RUN_ID)

    assert "sidecars closed" in str(caught.value)
    assert "old weights" * 40 == (site.model / "model.safetensors").read_text(encoding="utf-8")
    assert not staging.exists()
    assert snapshots.base_tokens("bubba-test") == 4000
    assert snapshots.busy() is None


def test_the_merge_carries_the_token_total_forward(site, monkeypatch):
    _run(site, state="stopped", tokens_seen=700)
    staging = site.out / RUN_ID / "current"

    def fake_merge(argv, **kwargs):
        _write(staging / "config.json", '{"model_type": "bubba"}')
        _write(staging / "model.safetensors", "merged weights" * 30)
        return 0

    def fake_check(argv, **kwargs):
        return SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr="")

    monkeypatch.setattr(snapshots.subprocess, "call", fake_merge)
    monkeypatch.setattr(snapshots.subprocess, "run", fake_check)

    result = snapshots.merge_and_promote(RUN_ID)

    assert result["tokens_this_run"] == 700
    assert result["tokens_total"] == 4700
    assert snapshots.base_tokens("bubba-test") == 4700
    assert snapshots.lineage("bubba-test")["check"] == {"ok": True}
    assert result["checkpoint"] == "step_000010"


def test_the_merge_uses_the_run_trust_opt_in(site, monkeypatch):
    folder = _run(site, state="finished")
    _write(
        folder / "job.json",
        json.dumps({"env": {"TRAINWEBSITE_ALLOW_UNVERIFIED": "1"}}),
    )
    staging = site.out / RUN_ID / "current"
    seen = {}

    def fake_merge(argv, **kwargs):
        seen.update(kwargs)
        _write(staging / "config.json", '{"model_type": "bubba"}')
        _write(staging / "model.safetensors", "merged weights" * 30)
        return 0

    def fake_check(argv, **kwargs):
        return SimpleNamespace(returncode=0, stdout='{"ok": true}', stderr="")

    monkeypatch.setattr(snapshots.subprocess, "call", fake_merge)
    monkeypatch.setattr(snapshots.subprocess, "run", fake_check)

    snapshots.merge_and_promote(RUN_ID)

    assert seen["env"]["TRAINWEBSITE_ALLOW_UNVERIFIED"] == "1"
    assert seen["env"]["BUBBA_RUNS"] == str(site.runs)


def test_the_checkpoint_tokens_win_over_a_stale_status(site, monkeypatch):
    folder = _run(site, state="stopped", tokens_seen=900)
    # The status was written at an earlier eval; the checkpoint holds more.
    config.write_json(folder / "status.json", {"state": "stopped", "tokens_seen": 100})
    staging = site.out / RUN_ID / "current"

    def fake_merge(argv, **kwargs):
        _write(staging / "config.json", '{"model_type": "bubba"}')
        _write(staging / "model.safetensors", "merged weights" * 30)
        return 0

    monkeypatch.setattr(snapshots.subprocess, "call", fake_merge)
    monkeypatch.setattr(
        snapshots.subprocess,
        "run",
        lambda argv, **kwargs: SimpleNamespace(returncode=0, stdout="{}", stderr=""),
    )

    result = snapshots.merge_and_promote(RUN_ID)

    assert result["tokens_this_run"] == 900
    assert result["tokens_total"] == 4900


# ------------------------------------------------------------- the model list
def test_the_model_list_has_one_entry_per_name(site):
    run_export = site.out / RUN_ID / "merged"
    _write(run_export / "config.json", '{"model_type": "bubba"}')
    _write(run_export / "model.safetensors", "x" * 100)
    manager = serving.ServingManager()

    body = manager.models()

    folders = [item["folder"] for item in body["models"]]
    assert folders == ["bubba-test"]
    assert body["models"][0]["path"] == "exports/bubba-test"


def test_a_server_started_before_a_merge_is_marked_stale(site, monkeypatch):
    config.write_json(
        serving.STATE_PATH,
        {
            "model": "bubba-test",
            "path": "exports/bubba-test",
            "port": 8000,
            "started_at": "2026-12-10T10:00:00+00:00",
            "pid": 4321,
        },
    )
    manager = serving.ServingManager()
    monkeypatch.setattr(manager, "_pid_alive", lambda: True)
    monkeypatch.setattr(serving, "_probe", lambda port, path: None)
    # The merge wrote the folder after the server started.
    later = _utc("2026-12-10T11:00:00")
    import os

    for name in ("model.safetensors", "lineage.json"):
        os.utime(site.model / name, (later, later))

    status = manager._state_for(8000)

    assert status["stale"] is True
    assert "changed after this server started" in status["stale_line"]
    assert "Restart" in status["stale_line"]


def test_a_server_started_after_the_merge_is_not_stale(site, monkeypatch):
    config.write_json(
        serving.STATE_PATH,
        {
            "model": "bubba-test",
            "path": "exports/bubba-test",
            "port": 8000,
            "started_at": "2026-12-10T12:00:00+00:00",
            "pid": 4321,
        },
    )
    manager = serving.ServingManager()
    monkeypatch.setattr(manager, "_pid_alive", lambda: True)
    monkeypatch.setattr(serving, "_probe", lambda port, path: None)
    import os

    earlier = _utc("2026-12-10T11:00:00")
    for name in ("model.safetensors", "lineage.json"):
        os.utime(site.model / name, (earlier, earlier))

    status = manager._state_for(8000)

    assert status["stale"] is False
    assert status["stale_line"] is None
