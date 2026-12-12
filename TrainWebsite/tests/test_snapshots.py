"""Snapshots, roll back, the merge check and the token carry-forward.

Every test that writes weights runs inside ``tmp_path``: the real ``exports/``,
``snapshots/`` and ``runs/`` are never touched. The two merge tests load the
small export ``exports/bubba-154m-hf`` read-only on the CPU, and skip when it is
not on disk.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
PROJECT = TRAINWEBSITE.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, jobs, snapshots  # noqa: E402
from trainer import export as exporter  # noqa: E402

SMALL_EXPORT = PROJECT / "exports" / "bubba-154m-hf"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """A fake exports root, snapshot root and runs root, all under tmp_path."""

    exports = tmp_path / "exports"
    model = exports / "bubba-test"
    (model / "weights").mkdir(parents=True)
    _write(model / "config.json", '{"model_type": "bubba"}')
    _write(model / "model.safetensors", "old weights" * 40)
    _write(model / "weights" / "part.bin", "more" * 10)
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(config, "MODEL_ROOTS", [exports])
    monkeypatch.setattr(config, "SNAPSHOTS", tmp_path / "snapshots")
    monkeypatch.setattr(config, "RUNS", runs)
    monkeypatch.setattr(config, "OUT_EXPORTS", tmp_path / "out-exports")
    monkeypatch.setattr(snapshots, "LOW_FREE_BYTES", 20 * 1024**3)
    return SimpleNamespace(exports=exports, model=model, runs=runs, tmp=tmp_path)


def _lineage(model: Path, tokens: int, step: int = 7) -> None:
    _write(
        model / "lineage.json",
        json.dumps({"model": model.name, "tokens_total": tokens, "step": step}),
    )


# ------------------------------------------------------------------- snapshots
def test_a_snapshot_copies_the_weights_and_records_them(sandbox):
    _lineage(sandbox.model, 1200, step=12)

    item = snapshots.snapshot_model("bubba-test", note="before run x")

    assert item["model"] == "bubba-test"
    assert item["tokens_total"] == 1200
    assert item["step"] == 12
    assert item["note"] == "before run x"
    assert item["bytes"] > 0
    folder = sandbox.tmp / "snapshots" / item["id"]
    assert folder.is_dir()
    assert (folder / "model.safetensors").read_text(encoding="utf-8") == "old weights" * 40
    assert (folder / "weights" / "part.bin").is_file()
    manifest = json.loads((folder / "snapshot.json").read_text(encoding="utf-8"))
    assert manifest["created_at"]
    assert manifest["kind"] == "before-run"


def test_the_folder_name_has_the_model_and_the_time(sandbox):
    item = snapshots.snapshot_model("bubba-test")
    # bubba-test-20261209-235959
    parts = item["id"].rsplit("-", 2)
    assert parts[0] == "bubba-test"
    assert len(parts[1]) == 8 and parts[1].isdigit()
    assert len(parts[2]) == 6 and parts[2].isdigit()


def test_a_failed_copy_leaves_a_clear_error_and_no_folder(sandbox, monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("disk went away")

    monkeypatch.setattr(snapshots.shutil, "copytree", boom)
    with pytest.raises(snapshots.SnapshotError) as caught:
        snapshots.snapshot_model("bubba-test")
    assert "disk went away" in str(caught.value)
    assert snapshots.list_all() == []


def test_a_stop_during_the_copy_cancels_it_and_removes_the_partial_folder(sandbox):
    """A stop must not leave 9 GB of half-copied weights behind."""

    checks = {"n": 0}

    def cancel() -> bool:
        checks["n"] += 1
        return checks["n"] > 1

    with pytest.raises(snapshots.SnapshotCancelled) as caught:
        snapshots.snapshot_model("bubba-test", cancel=cancel)
    assert "was stopped" in str(caught.value)
    assert "half-copied folder was removed" in str(caught.value)
    assert snapshots.list_all() == []
    assert list((sandbox.tmp / "snapshots").iterdir()) == []


def test_clean_partials_removes_a_dead_half_copy_and_keeps_a_live_one(sandbox):
    base = sandbox.tmp / "snapshots"
    dead = base / "bubba-test-20260101-000000"
    dead.mkdir(parents=True)
    _write(dead / ".copying", json.dumps({"pid": 999_999, "model": "bubba-test"}))
    _write(dead / "model.safetensors", "half")
    live = base / "bubba-test-20260101-000001"
    live.mkdir(parents=True)
    _write(live / ".copying", json.dumps({"pid": os.getpid(), "model": "bubba-test"}))

    item = snapshots.snapshot_model("bubba-test")

    assert snapshots.clean_partials() == ["bubba-test-20260101-000000"]
    assert not dead.exists()
    assert live.exists()
    assert (base / item["id"] / "snapshot.json").is_file()


def _wait_for_status(run_dir: Path, want: set[str], timeout: float = 5.0) -> dict:
    status: dict = {}
    stop = time.monotonic() + timeout
    while time.monotonic() < stop:
        try:
            status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            status = {}
        if status.get("state") in want:
            return status
        time.sleep(0.02)
    return status


def test_a_failed_snapshot_fails_the_run_and_launches_no_trainer(sandbox, monkeypatch):
    monkeypatch.setattr(
        snapshots.shutil, "copytree", lambda *a, **k: (_ for _ in ()).throw(OSError("no space"))
    )
    monkeypatch.setattr(jobs.internals, "running", lambda: None)
    launched: list = []
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *a, **k: launched.append(a))
    config.write_json(config.RUNS / ".keep", {})
    payload = {
        "model": "bubba-test",
        "model_folder": "bubba-test",
        "model_path": str(sandbox.model),
        "dataset_id": "d1",
        "dataset_path": str(sandbox.tmp / "shards"),
    }
    run_id = jobs.trainer.start(payload)
    status = _wait_for_status(sandbox.runs / run_id, {"failed"})
    assert status["state"] == "failed"
    assert "no space" in str(status["message"])
    assert launched == []
    # The one-run rule is free again: nothing holds it after a failed launch.
    assert jobs.trainer.active() is None


def test_a_run_starts_from_a_snapshot_and_carries_the_tokens(sandbox, monkeypatch):
    _lineage(sandbox.model, 4000, step=3)

    class FakeProcess:
        pid = 4242

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *a, **k: FakeProcess())
    monkeypatch.setattr(jobs.internals, "running", lambda: None)
    payload = {
        "model": "bubba-test",
        "model_folder": "bubba-test",
        "model_path": str(sandbox.model),
        "dataset_id": "d1",
        "dataset_path": str(sandbox.tmp / "shards"),
    }
    run_id = jobs.trainer.start(payload)
    for _ in range(200):
        cfg = config.read_json(sandbox.runs / run_id / "config.json", {})
        if cfg.get("snapshot_id"):
            break
        threading.Event().wait(0.02)
    cfg = config.read_json(sandbox.runs / run_id / "config.json", {})
    assert cfg["base_tokens"] == 4000
    assert cfg["base_step"] == 3
    assert cfg["snapshot_id"]
    assert "continued_from" not in cfg
    items = snapshots.list_all()
    assert [item["id"] for item in items] == [cfg["snapshot_id"]]


def test_a_run_from_a_merged_checkpoint_records_the_merge(sandbox, monkeypatch):
    _write(
        sandbox.model / "lineage.json",
        json.dumps(
            {
                "model": "bubba-test",
                "run_id": "run-7",
                "merged": True,
                "continued_from": "run-6",
                "tokens_total": 8000,
                "steps_total": 12,
                "step": 7,
            }
        ),
    )

    class FakeProcess:
        pid = 4242

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *a, **k: FakeProcess())
    monkeypatch.setattr(jobs.internals, "running", lambda: None)
    # The test before this one leaves a fake launch in flight; a real page
    # cannot start a second run until that launch thread clears its flag.
    deadline = time.monotonic() + 5
    while jobs.trainer._launching and time.monotonic() < deadline:
        time.sleep(0.02)
    payload = {
        "model": "bubba-test",
        "model_folder": "bubba-test",
        "model_path": str(sandbox.model),
        "dataset_id": "d1",
        "dataset_path": str(sandbox.tmp / "shards"),
    }
    run_id = jobs.trainer.start(payload)
    for _ in range(200):
        cfg = config.read_json(sandbox.runs / run_id / "config.json", {})
        if cfg.get("snapshot_id"):
            break
        threading.Event().wait(0.02)
    cfg = config.read_json(sandbox.runs / run_id / "config.json", {})
    assert cfg["continued_from"] == "run-7"
    assert cfg["continued_from_merged"] is True
    assert cfg["base_tokens"] == 8000
    assert cfg["base_step"] == 12
    snap = json.loads(
        (sandbox.tmp / "snapshots" / cfg["snapshot_id"] / "snapshot.json").read_text(
            encoding="utf-8"
        )
    )
    assert snap["run_id"] == "run-7"
    assert snap["merged"] is True
    assert snap["continued_from"] == "run-6"


# ------------------------------------------------------------------- promotion
def test_promote_swaps_the_weights_and_records_the_lineage(sandbox):
    merged = sandbox.tmp / "merged"
    (merged / "weights").mkdir(parents=True)
    _write(merged / "config.json", '{"model_type": "bubba"}')
    _write(merged / "model.safetensors", "merged weights" * 30)

    payload = snapshots.promote(
        "bubba-test",
        merged,
        run_id="20261209-120000-abcd",
        tokens_total=9000,
        step=120,
        base="bubba-test",
        note="merged from run 20261209-120000-abcd",
    )

    assert payload["tokens_total"] == 9000
    assert (sandbox.model / "model.safetensors").read_text(
        encoding="utf-8"
    ) == "merged weights" * 30
    assert not (sandbox.model / "weights" / "part.bin").exists()
    assert snapshots.base_tokens("bubba-test") == 9000
    assert snapshots.base_step("bubba-test") == 120
    assert snapshots.lineage("bubba-test")["run_id"] == "20261209-120000-abcd"
    assert payload["merged"] is True
    assert payload["continued_from"] is None
    # The merged folder moved in; nothing is left behind next to the model.
    assert not merged.exists()
    assert not [p for p in sandbox.exports.iterdir() if p.name.startswith(".")]


def test_promote_keeps_the_previous_merge_as_the_continuation(sandbox):
    merged = sandbox.tmp / "merged"
    merged.mkdir(parents=True)
    _write(merged / "config.json", '{"model_type": "bubba"}')
    _write(merged / "model.safetensors", "merged weights" * 30)
    _write(
        sandbox.model / "lineage.json",
        json.dumps({"model": "bubba-test", "run_id": "run-1", "merged": True}),
    )

    payload = snapshots.promote(
        "bubba-test",
        merged,
        run_id="run-2",
        tokens_total=9000,
        step=120,
        steps_total=240,
    )

    assert payload["merged"] is True
    assert payload["continued_from"] == "run-1"
    assert payload["base_step"] == 0
    assert payload["steps_total"] == 240


def test_rollback_to_a_merged_snapshot_keeps_its_run_id(sandbox):
    _write(
        sandbox.model / "lineage.json",
        json.dumps(
            {
                "model": "bubba-test",
                "run_id": "run-1",
                "merged": True,
                "continued_from": "run-0",
                "tokens_total": 1000,
                "steps_total": 10,
            }
        ),
    )
    first = snapshots.snapshot_model("bubba-test", note="merged weights")
    _write(
        sandbox.model / "lineage.json",
        json.dumps(
            {
                "model": "bubba-test",
                "run_id": "run-2",
                "merged": True,
                "continued_from": "run-1",
                "tokens_total": 2000,
                "steps_total": 20,
            }
        ),
    )

    snapshots.rollback(first["id"])

    lineage = snapshots.lineage("bubba-test")
    assert lineage["run_id"] == "run-1"
    assert lineage["merged"] is True
    assert lineage["continued_from"] == "run-0"
    assert lineage["rolled_back_to"] == first["id"]
    assert snapshots.base_tokens("bubba-test") == 1000


def test_promote_refuses_a_folder_that_is_not_a_model(sandbox):
    empty = sandbox.tmp / "empty"
    empty.mkdir()
    with pytest.raises(snapshots.SnapshotError):
        snapshots.promote("bubba-test", empty, run_id="r", tokens_total=1)
    assert snapshots.busy() is None


# -------------------------------------------------------------------- rollback
def test_rollback_snapshots_the_current_weights_first(sandbox):
    _lineage(sandbox.model, 1000)
    first = snapshots.snapshot_model("bubba-test", note="before run one")
    # The run merged new weights into the same folder.
    (sandbox.model / "model.safetensors").write_text("new weights" * 40, encoding="utf-8")
    _lineage(sandbox.model, 2000)

    result = snapshots.rollback(first["id"])

    assert result["ok"] is True
    assert (sandbox.model / "model.safetensors").read_text(encoding="utf-8") == "old weights" * 40
    guard = result["guard_snapshot"]
    guard_dir = sandbox.tmp / "snapshots" / guard / "model.safetensors"
    assert guard_dir.read_text(encoding="utf-8") == "new weights" * 40
    assert snapshots.base_tokens("bubba-test") == 1000
    guard_item = next(item for item in snapshots.list_all() if item["id"] == guard)
    assert "before rolling back" in guard_item["note"]
    assert snapshots.busy() is None


def test_delete_removes_only_the_chosen_snapshot(sandbox):
    one = snapshots.snapshot_model("bubba-test")
    two = snapshots.snapshot_model("bubba-test", note="second")

    result = snapshots.delete(one["id"])

    assert result["ok"] is True
    assert not (sandbox.tmp / "snapshots" / one["id"]).exists()
    assert (sandbox.tmp / "snapshots" / two["id"]).is_dir()
    assert [item["id"] for item in snapshots.list_all()] == [two["id"]]


def test_delete_refuses_the_snapshot_the_current_lineage_depends_on(sandbox):
    _write(
        sandbox.model / "lineage.json",
        json.dumps({"model": "bubba-test", "run_id": "run-1", "merged": True}),
    )
    base = snapshots.snapshot_model("bubba-test", note="before run two")
    snapshots.rollback(base["id"])

    with pytest.raises(snapshots.SnapshotInUse) as caught:
        snapshots.delete(base["id"])

    assert caught.value.run_id == "run-1"
    assert base["id"] in str(caught.value)
    assert (sandbox.tmp / "snapshots" / base["id"]).is_dir()


def test_an_unknown_snapshot_is_a_clear_error(sandbox):
    with pytest.raises(snapshots.SnapshotError):
        snapshots.delete("../../etc")
    with pytest.raises(snapshots.SnapshotError):
        snapshots.rollback("nope")


# ------------------------------------------------------------------------ disk
def test_the_page_warns_when_the_drive_is_below_20_gb(sandbox, monkeypatch):
    snapshots.snapshot_model("bubba-test")
    monkeypatch.setattr(
        snapshots.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=5 * 1024**3, total=200 * 1024**3, used=0),
    )
    state = snapshots.state()
    assert state["disk"]["low"] is True
    assert state["low_warning"]
    assert "5.0 GB" in state["low_warning"]


def test_no_warning_when_the_drive_has_room(sandbox, monkeypatch):
    monkeypatch.setattr(
        snapshots.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=200 * 1024**3, total=500 * 1024**3, used=0),
    )
    state = snapshots.state()
    assert state["disk"]["low"] is False
    assert state["low_warning"] is None


def test_the_percent_uses_the_target(sandbox, monkeypatch):
    _lineage(sandbox.model, 500)
    snapshots.snapshot_model("bubba-test")
    monkeypatch.setattr(config, "target_tokens", lambda: 2000)
    state = snapshots.state()
    assert state["items"][0]["percent"] == 25.0


# ------------------------------------------------------------------- the merge
@pytest.fixture()
def small_base():
    if not (SMALL_EXPORT / "config.json").is_file():
        pytest.skip("exports/bubba-154m-hf is not on disk")
    # The small export was made before the console recorded a weight hash; the
    # owner produced it, so the test loads it without the hash check.
    monkeypatch_ = pytest.MonkeyPatch()
    monkeypatch_.setenv("TRAINWEBSITE_ALLOW_UNVERIFIED", "1")
    model = exporter.load_base_model(SMALL_EXPORT)
    monkeypatch_.undo()
    return model


def test_a_zero_adapter_changes_no_weight(small_base):
    import torch

    module = small_base.get_submodule("model.layers.0.self_attn.q_proj")
    before = module.weight.detach().clone()
    rank = 4
    zeros = {
        "model.layers.0.self_attn.q_proj": {
            "A": torch.zeros(rank, before.shape[1], dtype=torch.float32),
            "B": torch.zeros(before.shape[0], rank, dtype=torch.float32),
        }
    }

    applied = exporter.apply_adapter(small_base, zeros, scaling=2.0)

    assert applied == 1
    after = small_base.get_submodule("model.layers.0.self_attn.q_proj").weight.detach()
    assert torch.equal(before, after)


class _Sidecar:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _Bus:
    def __init__(self, names: list[str]) -> None:
        self.disabled: set[str] = set()
        self.enabled = True
        self.names = list(names)
        self._sidecars = {name: _Sidecar() for name in names}

    def get(self, name: str) -> _Sidecar:
        if name not in self._sidecars:
            raise KeyError(name)
        return self._sidecars[name]


class _Model:
    def __init__(self, names: list[str]) -> None:
        self.model = SimpleNamespace(bus=_Bus(names))


def test_the_check_sees_sidecars_left_open():
    model = _Model(["liquid", "recurrent"])

    report = exporter.check_model_sidecars(model, ["liquid", "recurrent"])

    assert report["ok"] is False
    assert report["open"] == ["liquid", "recurrent"]


def test_the_check_passes_after_the_merge_closes_them():
    model = _Model(["liquid", "recurrent", "moe"])

    closed = exporter.close_sidecars(model, ["liquid", "recurrent"])
    report = exporter.check_model_sidecars(model, ["liquid", "recurrent"])

    assert closed == ["liquid", "recurrent"]
    assert report["ok"] is True
    assert report["open"] == []
    assert report["disabled"] == ["liquid", "recurrent"]
    assert report["open_count"] == 1
    # A third sidecar stays open, as the export says.
    assert exporter.check_model_sidecars(model, ["moe"])["ok"] is False


def test_a_model_with_no_bus_passes_only_when_no_sidecar_is_expected():
    model = SimpleNamespace(model=SimpleNamespace())

    assert exporter.check_model_sidecars(model, [])["ok"] is True
    blocked = exporter.check_model_sidecars(model, ["moe"])
    assert blocked["ok"] is False
    assert blocked["open"] == ["moe"]


def test_a_missing_sidecar_is_a_mismatch():
    report = exporter.check_model_sidecars(_Model(["moe"]), ["liquid"])

    assert report["ok"] is False
    assert report["open"] == ["liquid"]


def test_check_base_reads_the_export_record(sandbox, monkeypatch):
    # The folder's config declares two closed sidecars; the loaded model has
    # them open. The check must say so, and it must report what it read.
    _write(
        sandbox.model / "config.json", json.dumps({"disabled_sidecars": ["liquid", "recurrent"]})
    )
    monkeypatch.setattr(exporter, "load_base_model", lambda path: _Model(["liquid", "recurrent"]))
    report = exporter.check_base_sidecars(sandbox.model)
    assert report["declared"] == ["liquid", "recurrent"]
    assert report["ok"] is False
    assert report["open"] == ["liquid", "recurrent"]

    monkeypatch.setattr(
        exporter,
        "load_base_model",
        lambda path: _closed_model(["liquid", "recurrent"]),
    )
    assert exporter.check_base_sidecars(sandbox.model)["ok"] is True


def _closed_model(names):
    model = _Model(names + ["moe"])
    exporter.close_sidecars(model, names)
    return model


@pytest.mark.skipif(
    not os.environ.get("TRAINWEBSITE_HEAVY"),
    reason="loads the 3.6 GB export; set TRAINWEBSITE_HEAVY=1 to run it",
)
def test_the_real_merged_base_keeps_its_sidecars_closed():
    folder = PROJECT / "exports" / "bubba-1_785b-256k-with-moe"
    if not (folder / "config.json").is_file():
        pytest.skip("the 1.785B MoE export is not on disk")

    report = exporter.check_base_sidecars(folder)

    assert report["declared"] == ["liquid", "recurrent"]
    assert report["ok"] is True, report
