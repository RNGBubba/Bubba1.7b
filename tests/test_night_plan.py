"""The night plan, the disk refusal, the pin, and a dead run from its own state."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT = Path(__file__).resolve().parent.parent
TRAINER = PROJECT / "TrainWebsite" / "trainer"
for entry in (TRAINER,):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import nightplan  # noqa: E402
import preflight  # noqa: E402
import recover  # noqa: E402

SIZE = 197_900_000
MIX = 1_153_355_602


def test_plan_steps_tokens_and_disk_for_eight_hours():
    plan = nightplan.plan_for(
        8,
        tok_s=1000.0,
        tokens_per_step=4096,
        save_steps=50,
        keep=5,
        checkpoint_bytes=SIZE,
        mix_tokens=MIX,
    )
    assert plan["steps"] == 7031
    assert plan["tokens"] == 7031 * 4096
    # 140 periodic saves plus the final checkpoint.
    assert plan["checkpoints_made"] == 141
    assert plan["checkpoints_kept"] == 5
    # Five kept plus the one being written.
    assert plan["checkpoints_peak"] == 6
    assert plan["disk_bytes"] == 6 * SIZE
    assert plan["passes"] == round(7031 * 4096 / MIX, 3)
    assert plan["hours"] == 8


def test_twelve_hours_fits_more_than_eight():
    kwargs = dict(tok_s=1000.0, tokens_per_step=4096, save_steps=50, keep=5, checkpoint_bytes=SIZE, mix_tokens=MIX)
    eight = nightplan.plan_for(8, **kwargs)
    twelve = nightplan.plan_for(12, **kwargs)
    assert twelve["steps"] > eight["steps"]
    assert twelve["tokens"] > eight["tokens"]
    assert twelve["checkpoints_made"] > eight["checkpoints_made"]
    assert twelve["checkpoints_kept"] == 5


def test_short_run_has_one_final_checkpoint():
    plan = nightplan.plan_for_steps(
        20,
        tok_s=1000.0,
        tokens_per_step=4096,
        save_steps=50,
        keep=5,
        checkpoint_bytes=SIZE,
    )
    assert plan["checkpoints_made"] == 1
    assert plan["checkpoints_kept"] == 1
    assert plan["checkpoints_peak"] == 1
    assert plan["disk_bytes"] == SIZE


def test_plan_line_says_time_tokens_checkpoints_and_disk():
    plan = nightplan.plan_for(
        8,
        tok_s=1000.0,
        tokens_per_step=4096,
        save_steps=50,
        keep=5,
        checkpoint_bytes=SIZE,
        mix_tokens=MIX,
    )
    line = nightplan.format_line(
        plan,
        free_bytes=59_000_000_000,
        loss={"loss_first": 1.8, "loss_last": 0.9, "steps_done": 200},
        mix_tokens=MIX,
    )
    for piece in (
        "About 8 h",
        "steps",
        "28.8M tokens",
        "of one pass",
        "full pass would take",
        "checkpoint every",
        "GB free",
        "1.80 -> 0.90",
    ):
        assert piece in line
    assert line.endswith(".")


def test_preflight_refuses_the_plan_against_real_free_space(monkeypatch, tmp_path):
    monkeypatch.setattr(preflight, "checkpoint_bytes", lambda *args, **kwargs: 200_000_000)
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda *args, **kwargs: SimpleNamespace(free=1_500_000_000))
    config = {
        "model_path": str(tmp_path / "model"),
        "save_steps": 50,
        "keep_checkpoints": 5,
    }
    with pytest.raises(preflight.PreflightError) as caught:
        preflight.check_gate(
            config=config,
            run_dir=tmp_path / "runs" / "run-a",
            base_hash={},
            total_steps=500,
            allow_unverified=True,
        )
    message = str(caught.value)
    # Six checkpoints of 200 MB plus 0.5 GB = 1.72 GB, against 1.50 GB free.
    assert "1.72 GB" in message
    assert "1.50 GB is free" in message
    assert "500" in message or "10 checkpoints" in message


def test_preflight_report_carries_the_plan_and_its_line(monkeypatch, tmp_path):
    dataset = tmp_path / "cache"
    dataset.mkdir()
    (dataset / "cache.json").write_text(json.dumps({"rows": 100, "tokens": 1_000_000}), encoding="utf-8")
    monkeypatch.setattr(
        preflight,
        "check_gate",
        lambda **kwargs: {
            "free_bytes": 59_000_000_000,
            "checkpoint_bytes": SIZE,
            "keep_checkpoints": 5,
            "save_steps": 50,
        },
    )
    monkeypatch.setattr(
        preflight,
        "measured_rate",
        lambda *args, **kwargs: {
            "median_tok_s": 1000.0,
            "tokens_per_step": 4096,
            "loss_first": 1.5,
            "loss_last": 1.0,
            "loss_steps": 200,
            "runs": 3,
        },
    )
    config = {
        "model_path": str(tmp_path / "model"),
        "dataset_path": str(dataset),
        "dataset_train_tokens": 1_000_000,
        "mix_tokens": 1_098_000_000,
        "seq_len": 512,
        "save_steps": 50,
        "keep_checkpoints": 5,
    }
    report = preflight.run_preflight(
        config=config,
        run_dir=tmp_path / "runs" / "run-a",
        base_hash={},
        total_steps=200,
        allow_unverified=True,
    )
    assert report["plan_line"].startswith("About 0.23 h: 200 steps")
    assert report["plan"]["8h"]["steps"] == 7031
    assert report["plan"]["12h"]["steps"] > report["plan"]["8h"]["steps"]
    assert "checkpoint every 50 steps" in report["plan_line"]
    assert "1.50 -> 1.00" in report["plan_line"]
    assert "over 200 steps" in report["plan_line"]
    assert "less than 0.01 of one pass" in report["plan_line"]


def test_cache_folder_has_rows_from_its_cache_json(tmp_path):
    (tmp_path / "cache.json").write_text(json.dumps({"rows": 1234}), encoding="utf-8")
    assert preflight._row_count({}, tmp_path) == 1234


def test_dead_run_is_dead_from_its_own_status(monkeypatch, tmp_path):
    run_dir = tmp_path / "runs" / "run-dead"
    checkpoint = run_dir / "checkpoints" / "step_000006"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter.safetensors").write_bytes(b"adapter")
    (checkpoint / "state.json").write_text("{}", encoding="utf-8")
    (run_dir / "status.json").write_text(
        json.dumps({"state": "running", "pid": 999_999, "step": 6, "message": "step 6"}),
        encoding="utf-8",
    )
    (run_dir / "config.json").write_text(json.dumps({"run_id": "run-dead"}), encoding="utf-8")
    monkeypatch.setattr(recover, "process_alive", lambda pid: False)
    info = recover.inspect(run_dir)
    assert info["dead"] is True
    assert info["verdict"] == "dead"
    assert info["needs_recovery"] is True
    assert "--config" in (info["resume_command"] or "")
    assert str(run_dir / "config.json") in (info["resume_command"] or "")
    assert info["resume_ready"] is False
    assert "--write" in info["prepare_command"]

    code, _ = recover.recover(run_dir, write=True)
    assert code == 0
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "interrupted"
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert config["resume_from"] == str(checkpoint)
    assert recover.inspect(run_dir)["resume_ready"] is True


def test_live_run_is_not_dead(monkeypatch, tmp_path):
    run_dir = tmp_path / "run-live"
    run_dir.mkdir()
    (run_dir / "status.json").write_text(json.dumps({"state": "running", "pid": 123, "step": 3}), encoding="utf-8")
    monkeypatch.setattr(recover, "process_alive", lambda pid: True)
    info = recover.inspect(run_dir)
    assert info["dead"] is False
    assert info["verdict"] == "running"


def _result(folder, *, tok_s, steps, tokens, first, last, dataset):
    folder.mkdir(parents=True)
    (folder / "result.json").write_text(
        json.dumps(
            {
                "trainer": {
                    "model_path": "X:/models/lfm3",
                    "seq_len": 4096,
                    "tokens_per_second": tok_s,
                    "steps_done": steps,
                    "tokens_seen": tokens,
                    "loss_first": first,
                    "loss_last": last,
                    "dataset_path": str(dataset),
                }
            }
        ),
        encoding="utf-8",
    )


def test_measured_rate_refuses_a_different_step_size(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _result(tmp_path / "runs" / "chat", tok_s=49.9, steps=20, tokens=564, first=3.0, last=2.9, dataset=tmp_path / "chat-data")
    _result(tmp_path / "runs" / "packed", tok_s=1050.0, steps=200, tokens=819_200, first=2.62, last=1.01, dataset=cache)
    rate = preflight.measured_rate(
        tmp_path / "runs", "lfm3", 4096, tokens_per_step=4096, dataset=str(cache)
    )
    assert rate is not None
    assert rate["runs"] == 1
    assert rate["median_tok_s"] == 1050.0
    assert rate["loss_first"] == 2.62
    assert rate["loss_last"] == 1.01
    assert rate["loss_steps"] == 200
    assert preflight.measured_rate(
        tmp_path / "runs", "lfm3", 4096, tokens_per_step=2048, dataset=str(cache)
    ) is None


def test_calibration_rate_is_used_only_for_its_own_step_size():
    rate = preflight.calibration_rate("lfm3", 4096, tokens_per_step=4096)
    assert rate is not None and rate["median_tok_s"] == 1036.5
    assert preflight.calibration_rate("lfm3", 2048, tokens_per_step=2048) is None
    assert preflight.calibration_rate("other", 4096, tokens_per_step=4096) is None


def test_row_count_reads_a_shards_subfolder(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    (tmp_path / "shards").mkdir()
    pq.write_table(
        pa.table({"text": ["a", "b", "c"]}), tmp_path / "shards" / "area-general-00000.parquet"
    )
    assert preflight._row_count({}, tmp_path) == 3


def test_mix_count_is_the_bubba_estimate(tmp_path):
    (tmp_path / "mix_manifest.json").write_text(
        json.dumps({"rows": 1_518_422}), encoding="utf-8"
    )
    tokens, how = preflight._token_count({}, tmp_path, None, 1_518_422)
    assert tokens == 1_097_990_371
    assert "Bubba estimate" in how


def _fetch_module():
    path = PROJECT / "scripts" / "fetch_llama_cpp.py"
    spec = importlib.util.spec_from_file_location("fetch_llama_cpp", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_pin_verifies_the_converter_and_refuses_a_change(tmp_path):
    if not (PROJECT / "scripts" / "fetch_llama_cpp.py").is_file():
        pytest.skip("the converter fetch script is not in this clean tree")
    source = PROJECT / "tools" / "llama.cpp"
    pin = json.loads((source / "PIN.json").read_text(encoding="utf-8"))
    if not (source / pin["converter"]).is_file():
        pytest.skip("the converter copy is not on this machine (fresh clone)")
    fetch = _fetch_module()
    copy = tmp_path / "llama"
    (copy / "gguf-py" / "gguf").mkdir(parents=True)
    (copy / pin["converter"]).write_bytes((source / pin["converter"]).read_bytes())
    (copy / pin["gguf_marker"]).write_bytes((source / pin["gguf_marker"]).read_bytes())
    assert fetch.verify(copy, pin) == []
    with (copy / pin["converter"]).open("ab") as handle:
        handle.write(b"\n# a change\n")
    problems = fetch.verify(copy, pin)
    assert problems and "sha256" in problems[0]


def test_calibration_is_the_long_200_step_rate():
    payload = json.loads((PROJECT / "configs" / "night-calibration.json").read_text(encoding="utf-8"))
    assert payload["tok_s"] == 1036.5
    assert payload["runs"] == [1036.5]
    rate = preflight.calibration_rate("lfm3", 4096, tokens_per_step=4096)
    assert rate["median_tok_s"] == 1036.5
    assert rate["tokens_per_step"] == 4096
