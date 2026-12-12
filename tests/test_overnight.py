"""Tests for a run that must survive overnight.

Checkpoints are written atomically and pruned by count; a killed writer leaves
the previous checkpoint usable; resume restores the optimizer, the scheduler
and the random state; preflight refuses with a number; a dead run is reported
and offered a resume; the base hash is re-recorded only on purpose.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "TrainWebsite" / "trainer"
if str(TRAINER) not in sys.path:
    sys.path.insert(0, str(TRAINER))

import preflight  # noqa: E402
import recordbase  # noqa: E402
import recover  # noqa: E402


def _torch():
    import torch

    return torch


def _complete(folder: Path, step: int = 1) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "adapter.json").write_text(json.dumps({"step": step, "r": 2, "alpha": 4}))
    (folder / "adapter.safetensors").write_bytes(b"adapter")
    (folder / "optimizer.pt").write_bytes(b"optimizer")
    (folder / "state.json").write_text(json.dumps({"step": step}))


def _fake_save_adapter(model, folder, **kwargs):
    step = int(kwargs.get("step") or 0)
    (folder / "adapter.json").write_text(json.dumps({"step": step}))
    (folder / "adapter.safetensors").write_bytes(b"a" * 256)


# --------------------------------------------------------------------- rates
def test_live_rate_comes_from_the_finished_step() -> None:
    line = preflight.live_rate(tokens=4096, seconds=2.0, step_seconds_avg=2.0, remaining=10)
    assert line == {"tok_s": 2048.0, "eta": 20.0}


def test_live_rate_has_no_time_left_at_the_end() -> None:
    line = preflight.live_rate(tokens=100, seconds=1.0, step_seconds_avg=1.0, remaining=0)
    assert line["eta"] == 0.0
    assert line["tok_s"] == 100.0


def test_vram_estimate_matches_the_two_measured_points() -> None:
    assert preflight.estimate_vram_mib(2048) == pytest.approx(3983.0, abs=0.1)
    assert preflight.estimate_vram_mib(8192) == pytest.approx(8475.0, abs=0.1)
    assert 3983 < preflight.estimate_vram_mib(4096) < 8475


# --------------------------------------------------------------- checkpoints
def test_atomic_save_leaves_the_previous_checkpoint_when_the_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = __import__("train")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    previous = run_dir / "checkpoints" / "step_000001"
    _complete(previous, 1)
    before = (previous / "adapter.safetensors").read_bytes()

    def explode(model, folder, **kwargs):
        (folder / "adapter.json").write_text("{}")
        (folder / "adapter.safetensors").write_bytes(b"half")
        raise OSError("the disk is full")

    monkeypatch.setattr(train, "save_adapter", explode)
    torch = _torch()
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=1e-3)
    with pytest.raises(OSError, match="disk is full"):
        train.save_checkpoint(object(), optimizer, 2, run_dir, {}, 0.0, None, None)
    assert not (run_dir / "checkpoints" / "step_000002").exists()
    assert not list((run_dir / "checkpoints").glob(".step_000002.tmp-*"))
    assert (previous / "adapter.safetensors").read_bytes() == before
    assert json.loads((previous / "state.json").read_text())["step"] == 1


def test_a_complete_checkpoint_is_renamed_into_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = __import__("train")
    monkeypatch.setattr(train, "save_adapter", _fake_save_adapter)
    torch = _torch()
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    run_dir = tmp_path / "run"
    folder = train.save_checkpoint(
        object(), optimizer, 5, run_dir, {"keep_checkpoints": 5}, 1.0, None, None, scheduler=scheduler
    )
    assert folder.name == "step_000005"
    for name in ("adapter.json", "adapter.safetensors", "optimizer.pt", "scheduler.pt", "rng.pt", "state.json"):
        assert (folder / name).is_file(), name
    assert not list((run_dir / "checkpoints").glob(".step_*"))


def test_prune_keeps_the_last_n_and_never_touches_incomplete_folders(tmp_path: Path) -> None:
    train = __import__("train")
    run_dir = tmp_path / "run"
    for step in (1, 2, 3, 4):
        _complete(run_dir / "checkpoints" / f"step_{step:06d}", step)
    incomplete = run_dir / "checkpoints" / "step_000005"
    incomplete.mkdir()
    (incomplete / "adapter.json").write_text("{}")
    removed = train.prune_checkpoints(run_dir, 2)
    assert removed == ["step_000001", "step_000002"]
    assert [path.name for path in sorted((run_dir / "checkpoints").glob("step_*"))] == [
        "step_000003",
        "step_000004",
        "step_000005",
    ]
    assert train.prune_checkpoints(run_dir, 0) == []
    assert len(list((run_dir / "checkpoints").glob("step_*"))) == 3


def test_a_killed_writer_leaves_the_previous_checkpoint(tmp_path: Path) -> None:
    train = __import__("train")
    run_dir = tmp_path / "run"
    previous = run_dir / "checkpoints" / "step_000001"
    _complete(previous, 1)
    script = tmp_path / "writer.py"
    script.write_text(
        "\n".join(
            [
                "import json, sys, time",
                "from pathlib import Path",
                f"sys.path.insert(0, {str(TRAINER)!r})",
                "import train",
                "run_dir = Path(sys.argv[1])",
                "def slow(model, folder, **kwargs):",
                "    (folder / 'adapter.json').write_text(json.dumps({'step': 2}))",
                "    with (folder / 'adapter.safetensors').open('wb') as handle:",
                "        for _ in range(400):",
                "            handle.write(b'x' * (1024 * 1024))",
                "            handle.flush()",
                "            time.sleep(0.01)",
                "train.save_adapter = slow",
                "import torch",
                "opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=1e-3)",
                "train.save_checkpoint(object(), opt, 2, run_dir, {'keep_checkpoints': 5}, 1.0, None, None)",
            ]
        ),
        encoding="utf-8",
    )
    process = subprocess.Popen([sys.executable, str(script), str(run_dir)])
    try:
        temp = run_dir / "checkpoints"
        deadline = time.time() + 120
        seen = 0
        while time.time() < deadline:
            folders = list(temp.glob(".step_000002.tmp-*")) if temp.is_dir() else []
            if folders:
                seen = sum(path.stat().st_size for path in folders[0].glob("*") if path.is_file())
                if seen >= 2 * 1024 * 1024:
                    break
            if process.poll() is not None:
                break
            time.sleep(0.1)
        process.kill()
        process.wait(timeout=30)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=30)
    assert seen >= 2 * 1024 * 1024, "the child never started writing a checkpoint"
    assert not (run_dir / "checkpoints" / "step_000002").exists()
    assert json.loads((previous / "state.json").read_text())["step"] == 1
    assert (previous / "adapter.safetensors").read_bytes() == b"adapter"
    removed = train.clean_stale_temps(run_dir)
    assert removed == 1
    assert (previous / "state.json").is_file()


# --------------------------------------------------------------------- resume
def test_resume_restores_optimizer_scheduler_and_random_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import random

    train = __import__("train")
    monkeypatch.setattr(train, "save_adapter", _fake_save_adapter)
    torch = _torch()
    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 - step / 100.0)
    random.seed(11)
    torch.manual_seed(11)
    optimizer.zero_grad()
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    scheduler.step()
    expected_random = random.getstate()
    expected_torch = torch.get_rng_state().clone()
    expected_epoch = scheduler.last_epoch
    run_dir = tmp_path / "run"
    folder = train.save_checkpoint(
        object(), optimizer, 3, run_dir, {}, 0.0, None, None, scheduler=scheduler
    )

    random.random()
    torch.rand(5)
    other = trainable = torch.nn.Parameter(torch.zeros(2))
    optimizer2 = torch.optim.AdamW([other], lr=1e-3)
    optimizer2.step()  # mark it as called; no gradients, so no state changes
    optimizer2.load_state_dict(torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=False))
    scheduler2 = torch.optim.lr_scheduler.LambdaLR(optimizer2, lambda step: 1.0 - step / 100.0)
    payload = torch.load(folder / "scheduler.pt", map_location="cpu", weights_only=False)
    for _ in range(int(payload["last_epoch"])):
        scheduler2.step()
    assert train.restore_rng(folder) is True
    assert scheduler2.last_epoch == expected_epoch
    assert random.getstate() == expected_random
    assert torch.equal(torch.get_rng_state(), expected_torch)
    state = optimizer2.state_dict()["state"][0]
    saved = optimizer.state_dict()["state"][0]
    assert torch.equal(state["exp_avg"], saved["exp_avg"])
    assert torch.equal(state["exp_avg_sq"], saved["exp_avg_sq"])
    assert trainable.shape == (2,)


# ------------------------------------------------------------------ preflight
def _base_folder(tmp_path: Path, contents: bytes = b"real weights") -> Path:
    folder = tmp_path / "models" / "lfm3"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "model.safetensors").write_bytes(contents)
    return folder


def _dataset(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "rows.jsonl").write_text("\n".join(['{"text": "one"}', '{"text": "two"}', '{"text": "three"}']) + "\n")
    (folder / "manifest.json").write_text(json.dumps({"rows": 3, "format": "text"}))
    return folder


def _config(tmp_path: Path, base: Path, dataset: Path, record: Path | None, **extra) -> dict:
    payload = {
        "model_path": str(base),
        "model_folder": "lfm3",
        "dataset_path": str(dataset),
        "dataset_train_tokens": 30,
        "seq_len": 4096,
        "max_steps": 40,
        "keep_checkpoints": 2,
    }
    if record is not None:
        payload["trust_record"] = str(record)
    payload.update(extra)
    return payload


def _run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "20261213-000000-abcd"
    run_dir.mkdir(parents=True)
    return run_dir


def test_preflight_refuses_a_changed_base_and_a_missing_record(tmp_path: Path) -> None:
    base = _base_folder(tmp_path)
    dataset = _dataset(tmp_path)
    run_dir = _run_dir(tmp_path)
    good = hashlib.sha256((base / "model.safetensors").read_bytes()).hexdigest()
    record = tmp_path / "models.d" / "lfm3.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"trusted": True, "model_sha256": good}))
    report = preflight.run_preflight(
        config=_config(tmp_path, base, dataset, record),
        run_dir=run_dir,
        base_hash={"model.safetensors": {"sha256": good, "size": 12}},
        tokenizer=None,
        total_steps=40,
    )
    assert report["rows"] == 3
    assert report["tokens"] == 30
    assert report["trust"]["ok"] is True

    record.write_text(json.dumps({"trusted": True, "model_sha256": "0" * 64}))
    with pytest.raises(preflight.PreflightError, match="does not match the record"):
        preflight.run_preflight(
            config=_config(tmp_path, base, dataset, record),
            run_dir=run_dir,
            base_hash={"model.safetensors": {"sha256": good, "size": 12}},
            tokenizer=None,
            total_steps=40,
        )

    missing = tmp_path / "models.d" / "missing.json"
    with pytest.raises(preflight.PreflightError, match="no trust record"):
        preflight.run_preflight(
            config=_config(tmp_path, base, dataset, missing),
            run_dir=run_dir,
            base_hash={"model.safetensors": {"sha256": good, "size": 12}},
            tokenizer=None,
            total_steps=40,
        )
    allowed = preflight.run_preflight(
        config=_config(tmp_path, base, dataset, missing),
        run_dir=run_dir,
        base_hash={"model.safetensors": {"sha256": good, "size": 12}},
        tokenizer=None,
        total_steps=40,
        allow_unverified=True,
    )
    assert allowed["trust"]["allowed"] == "TRAINWEBSITE_ALLOW_UNVERIFIED=1"


def test_preflight_refuses_when_the_card_or_the_disk_cannot_take_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _base_folder(tmp_path)
    dataset = _dataset(tmp_path)
    run_dir = _run_dir(tmp_path)
    good = hashlib.sha256((base / "model.safetensors").read_bytes()).hexdigest()
    record = tmp_path / "models.d" / "lfm3.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"trusted": True, "model_sha256": good}))
    config = _config(tmp_path, base, dataset, record)
    hash_now = {"model.safetensors": {"sha256": good, "size": 12}}

    import collections

    small = collections.namedtuple("usage", "total used free")(10**12, 10**12 - 10**8, 10**8)
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda path: small)
    with pytest.raises(preflight.PreflightError, match="free on"):
        preflight.run_preflight(
            config=config, run_dir=run_dir, base_hash=hash_now, tokenizer=None, total_steps=40
        )

    import types

    torch = _torch()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda index=0: types.SimpleNamespace(total_memory=4 * 1024**3)
    )
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda path: (10**12, 0, 10**12))
    with pytest.raises(preflight.PreflightError, match="would not fit"):
        preflight.run_preflight(
            config={**config, "seq_len": 8192},
            run_dir=run_dir,
            base_hash=hash_now,
            tokenizer=None,
            total_steps=40,
        )


def test_preflight_refuses_a_resume_checkpoint_at_the_end(tmp_path: Path) -> None:
    base = _base_folder(tmp_path)
    dataset = _dataset(tmp_path)
    run_dir = _run_dir(tmp_path)
    good = hashlib.sha256((base / "model.safetensors").read_bytes()).hexdigest()
    record = tmp_path / "models.d" / "lfm3.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"trusted": True, "model_sha256": good}))
    checkpoint = run_dir / "checkpoints" / "step_000040"
    _complete(checkpoint, 40)
    with pytest.raises(preflight.PreflightError, match="nothing to train"):
        preflight.run_preflight(
            config={**_config(tmp_path, base, dataset, record), "resume_from": str(checkpoint)},
            run_dir=run_dir,
            base_hash={"model.safetensors": {"sha256": good, "size": 12}},
            tokenizer=None,
            total_steps=40,
        )


# ------------------------------------------------------------------- recover
def test_recover_marks_a_dead_run_interrupted_and_offers_resume(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "run"
    checkpoint = run_dir / "checkpoints" / "step_000007"
    _complete(checkpoint, 7)
    (run_dir / "status.json").write_text(
        json.dumps({"state": "running", "pid": 2_000_000_000, "step": 7, "message": "training"})
    )
    (run_dir / "config.json").write_text(json.dumps({"max_steps": 40}))
    code, info = recover.recover(run_dir)
    assert code == 0
    assert info["needs_recovery"] is True
    status = json.loads((run_dir / "status.json").read_text())
    assert status["state"] == "interrupted"
    assert "step 7" in status["message"]
    out = capsys.readouterr().out
    assert "stopped at step 7" in out
    assert "resume with:" in out
    shared = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
    if shared.get("trainer_python"):
        assert str(shared["trainer_python"]) in out
    assert json.loads((run_dir / "config.json").read_text()) == {"max_steps": 40}

    code, _ = recover.recover(run_dir, write=True)
    assert json.loads((run_dir / "config.json").read_text())["resume_from"] == str(checkpoint)

    (run_dir / "status.json").write_text(json.dumps({"state": "running", "pid": os.getpid(), "step": 8}))
    code, info = recover.recover(run_dir)
    assert code == 1
    assert info["needs_recovery"] is False
    assert json.loads((run_dir / "status.json").read_text())["state"] == "running"


def test_recover_keeps_a_failed_verdict_and_its_reason(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "run-failed"
    checkpoint = run_dir / "checkpoints" / "step_000007"
    _complete(checkpoint, 7)
    (run_dir / "status.json").write_text(
        json.dumps({"state": "failed", "pid": 2_000_000_000, "step": 7, "message": "CUDA out of memory"})
    )
    (run_dir / "config.json").write_text(json.dumps({"max_steps": 40}))
    code, info = recover.recover(run_dir, write=True)
    assert code == 0
    status = json.loads((run_dir / "status.json").read_text())
    assert status["state"] == "failed"
    assert status["message"] == "CUDA out of memory"
    assert json.loads((run_dir / "config.json").read_text())["resume_from"] == str(checkpoint)
    assert "reason is kept" in capsys.readouterr().out


# ------------------------------------------------------------------ recordbase
def test_recordbase_refuses_without_confirmation_and_logs_old_and_new(tmp_path: Path, capsys) -> None:
    folder = _base_folder(tmp_path)
    data_root = tmp_path / "data"
    first = recordbase.re_record(
        model_path=folder,
        data_root=data_root,
        model_id="lfm3",
        confirm_updated=False,
        reason="not yet",
    )
    assert first[0] == 2
    assert first[1]["refused"] is True
    assert "Refused" in capsys.readouterr().out
    record_file = data_root / "site" / "models.d" / "lfm3.json"
    assert not record_file.exists()

    code, out = recordbase.re_record(
        model_path=folder,
        data_root=data_root,
        model_id="lfm3",
        confirm_updated=True,
        reason="vendor refresh",
    )
    assert code == 0
    assert out["recorded"] is True
    payload = json.loads(record_file.read_text())
    new = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    assert payload["model_sha256"] == new
    assert payload["previous_sha256"] == ""
    assert payload["recorded_by"]
    log = data_root / "site" / "models.d" / "record-base.log"
    lines = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    assert lines[-1]["old_sha256"] == ""
    assert lines[-1]["new_sha256"] == new
    assert lines[-1]["reason"] == "vendor refresh"

    (folder / "model.safetensors").write_bytes(b"changed weights")
    code, out = recordbase.re_record(
        model_path=folder,
        data_root=data_root,
        model_id="lfm3",
        confirm_updated=True,
        reason="second refresh",
    )
    assert code == 0
    payload = json.loads(record_file.read_text())
    assert payload["previous_sha256"] == new
    assert len(log.read_text().strip().splitlines()) == 2


def test_recordbase_writes_nothing_when_the_record_already_matches(tmp_path: Path, capsys) -> None:
    folder = _base_folder(tmp_path)
    data_root = tmp_path / "data"
    recordbase.re_record(
        model_path=folder, data_root=data_root, model_id="lfm3", confirm_updated=True, reason="first"
    )
    log = data_root / "site" / "models.d" / "record-base.log"
    before = log.read_text()
    code, out = recordbase.re_record(
        model_path=folder, data_root=data_root, model_id="lfm3", confirm_updated=False, reason=""
    )
    assert code == 0
    assert out["changed"] is False
    assert log.read_text() == before
    assert "already matches" in capsys.readouterr().out


def test_preflight_refuses_a_partial_resume_checkpoint(tmp_path: Path) -> None:
    base = _base_folder(tmp_path)
    dataset = _dataset(tmp_path)
    run_dir = _run_dir(tmp_path)
    good = hashlib.sha256((base / "model.safetensors").read_bytes()).hexdigest()
    record = tmp_path / "models.d" / "lfm3.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"trusted": True, "model_sha256": good}))
    checkpoint = run_dir / "checkpoints" / "step_000005"
    _complete(checkpoint, 5)
    (checkpoint / "adapter.safetensors").write_bytes(b"adapter")
    config = {**_config(tmp_path, base, dataset, record), "resume_from": str(checkpoint)}
    with pytest.raises(preflight.PreflightError, match="would not be exact"):
        preflight.run_preflight(
            config=config,
            run_dir=run_dir,
            base_hash={"model.safetensors": {"sha256": good, "size": 12}},
            tokenizer=None,
            total_steps=40,
        )
    allowed = preflight.check_gate(
        config={**config, "allow_partial_resume": True},
        run_dir=run_dir,
        base_hash={"model.safetensors": {"sha256": good, "size": 12}},
        total_steps=40,
    )
    assert allowed["resume_exact"] is False


def test_a_sharded_base_matches_a_record_that_holds_the_index_hash(tmp_path: Path) -> None:
    folder = tmp_path / "models" / "lfm3-sharded"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    (folder / "model-00001-of-00002.safetensors").write_bytes(b"shard one")
    (folder / "model-00002-of-00002.safetensors").write_bytes(b"shard two")
    index = folder / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}}))
    record = tmp_path / "models.d" / "lfm3-sharded.json"
    record.parent.mkdir()
    record.write_text(
        json.dumps(
            {
                "trusted": True,
                "model_file": "model.safetensors.index.json",
                "model_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
            }
        )
    )
    import baseguard

    report = preflight.check_gate(
        config={"model_path": str(folder), "model_folder": "lfm3-sharded", "trust_record": str(record)},
        run_dir=_run_dir(tmp_path),
        base_hash=baseguard.hash_folder(folder),
        total_steps=40,
    )
    assert report["trust"]["ok"] is True
    assert report["trust"]["file"] == "model.safetensors.index.json"


def test_measured_rate_ignores_the_segment_of_a_resumed_run(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    straight = runs / "straight"
    resumed = runs / "resumed"
    straight.mkdir(parents=True)
    resumed.mkdir(parents=True)
    (straight / "result.json").write_text(
        json.dumps(
            {
                "model_path": "F:/models/lfm3",
                "seq_len": 4096,
                "steps_done": 40,
                "tokens_seen": 1130,
                "tokens_per_second": 50.0,
            }
        )
    )
    (resumed / "result.json").write_text(
        json.dumps(
            {
                "model_path": "F:/models/lfm3",
                "seq_len": 4096,
                "steps_done": 40,
                "tokens_seen": 568,
                "tokens_per_second": 50.0,
                "resumed_from": "somewhere/step_000020",
            }
        )
    )
    rate = preflight.measured_rate(runs, "lfm3", 4096)
    assert rate is not None
    assert rate["tokens_per_step"] == pytest.approx(28.2, abs=0.1)


def test_an_existing_complete_checkpoint_is_still_pruned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = __import__("train")
    monkeypatch.setattr(train, "save_adapter", _fake_save_adapter)
    run_dir = tmp_path / "run"
    for step in (1, 2):
        _complete(run_dir / "checkpoints" / f"step_{step:06d}", step)
    torch = _torch()
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=1e-3)
    folder = train.save_checkpoint(object(), optimizer, 2, run_dir, {"keep_checkpoints": 1}, 0.0, None, None)
    assert folder.name == "step_000002"
    assert [path.name for path in sorted((run_dir / "checkpoints").glob("step_*"))] == ["step_000002"]


# ---------------------------------------------------------------------- tools
def test_the_converter_copy_is_pinned_and_the_configs_name_it() -> None:
    shared = json.loads((ROOT / "configs" / "paths.json").read_text(encoding="utf-8"))
    converter = Path(shared["llama_cpp_path"]).resolve()
    assert converter == (ROOT / "tools" / "llama.cpp").resolve()
    assert converter.is_relative_to(ROOT.resolve())
    assert (converter / "convert_hf_to_gguf.py").is_file()
    pin = json.loads((converter / "PIN.json").read_text(encoding="utf-8"))
    assert pin["git_commit"].startswith("aa16847")
    assert pin["modified"] is False
    base = Path(shared["base_model"])
    assert base.is_absolute()
    if base.is_dir():
        assert (base / "config.json").is_file()


def test_both_proof_scripts_share_the_one_harness() -> None:
    # One launch/config/result path for both proof runners. Before the
    # harness, each script carried its own copy and they could drift.
    scripts = ROOT / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import night_plan_run  # noqa: PLC0415
    import overnight_proof  # noqa: PLC0415
    import proof_harness  # noqa: PLC0415

    assert overnight_proof.write_run is proof_harness.write_run
    assert overnight_proof.config_for is proof_harness.config_for
    assert overnight_proof.trainer is proof_harness.trainer
    assert night_plan_run.harness_run_once is proof_harness.run_once


def test_overnight_proof_writes_its_config_through_the_shared_harness(tmp_path: Path) -> None:
    scripts = ROOT / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import overnight_proof  # noqa: PLC0415

    payload = overnight_proof.make_run(tmp_path / "run-x")
    assert payload["run_id"] == "run-x"
    assert payload["max_steps"] == overnight_proof.TOTAL_STEPS
    assert (tmp_path / "run-x" / "config.json").is_file()
