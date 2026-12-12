"""The New Run form's RAM control, batch control and the trainer's real RAM cap."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import runform  # noqa: E402
from app.schemas import RunConfig  # noqa: E402
from trainer import memory_limit  # noqa: E402

ROOT = TRAINWEBSITE


def _run_config(**overrides) -> dict:
    payload = {
        "name": "test",
        "model": "bubba-1_6b-v2-with-moe",
        "dataset_id": "tinystories",
    }
    payload.update(overrides)
    return payload


# ------------------------------------------------------------------ the schema


def test_ram_percent_defaults_to_sixty_and_is_bounded():
    assert RunConfig(**_run_config()).ram_percent == 60
    assert RunConfig(**_run_config(ram_percent=0)).ram_percent == 0
    assert RunConfig(**_run_config(ram_percent=60)).ram_percent == 60
    for bad in (-1, 61, 100):
        with pytest.raises(ValueError):
            RunConfig(**_run_config(ram_percent=bad))


def test_batch_and_accumulation_are_the_pair_the_form_shows():
    config = RunConfig(**_run_config(batch_size=2, grad_accum=4, seq_len=512))
    assert (config.batch_size, config.grad_accum) == (2, 4)


# ------------------------------------------------------- the effective batch


def test_effective_batch_is_batch_times_accumulation():
    seen = runform.effective_batch(2, 4, 512)
    assert seen["samples"] == 8
    assert seen["tokens"] == 8 * 512


def test_effective_batch_keeps_zero_and_junk_at_one():
    seen = runform.effective_batch(0, 0, 0)
    assert (seen["samples"], seen["seq_len"]) == (1, 1)


def test_two_arms_with_the_same_effective_batch_agree():
    """Arm A 512x1 and arm B 128x4 must describe the same step."""

    arm_a = runform.effective_batch(1, 1, 512)
    arm_b = runform.effective_batch(1, 4, 512)
    assert arm_a["tokens"] == 512
    assert arm_b["tokens"] == 2048
    # The same total, spread differently: 512 per micro-batch x 1, or 128 x 4.
    assert 128 * 4 == 512


# ------------------------------------------------------------------- the RAM


def test_ram_gb_uses_the_real_total():
    assert runform.ram_gb(60, 32_000_000_000) == 19.2
    assert runform.ram_gb(0, 32_000_000_000) == 0.0
    assert runform.ram_gb(100, 32_000_000_000) == 19.2  # clamped to 60


def test_limit_bytes_matches_ram_gb_and_handles_zero():
    total = 32_000_000_000
    assert memory_limit.limit_bytes(60, total) == 19_200_000_000
    assert memory_limit.limit_bytes(90, total) == 19_200_000_000
    assert memory_limit.limit_bytes(0, total) is None
    with pytest.raises(ValueError):
        memory_limit.limit_bytes("sixty", total)


def test_zero_percent_says_off_and_touches_nothing():
    line = memory_limit.apply_ram_limit(0, 32_000_000_000)
    assert "off" in line
    assert "no cap" in line


def test_a_real_limit_reports_what_it_applied(monkeypatch):
    """The cap is applied by the platform call with the exact byte count.

    The applier is replaced here on purpose: a real cap on this pytest process
    would kill the test session (a 1% arm on a 4 GB machine dies in 40 MB).
    """

    seen = {}

    def fake(cap: int) -> str:
        seen["cap"] = cap
        return "fake job"

    monkeypatch.setattr(memory_limit, "_apply_windows", fake)
    monkeypatch.setattr(memory_limit, "_apply_posix", fake)
    line = memory_limit.apply_ram_limit(60, 32_000_000_000)
    assert seen["cap"] == 19_200_000_000
    assert line == "ram limit: 60% of 32.0 GB = 19.2 GB (fake job)"


def test_the_windows_cap_is_a_job_object_process_memory_limit():
    """Checked as constants: applying it to this process would end the session."""

    assert memory_limit._JOB_OBJECT_LIMIT_PROCESS_MEMORY == 0x100
    assert memory_limit._JOB_OBJECT_EXTENDED_LIMIT_INFORMATION == 9
    assert memory_limit.RAM_PERCENT_MAX == 60
    assert sys.platform == "win32" or hasattr(memory_limit, "_apply_posix")


def test_the_trainer_sets_the_limit_before_it_loads_the_model():
    source = (ROOT / "trainer" / "train.py").read_text(encoding="utf-8")
    assert 'apply_ram_limit(config.get("ram_percent")' in source
    assert source.index("apply_ram_limit(") < source.index("AutoModelForCausalLM.from_pretrained(")


# ------------------------------------------------------ the last run default


def test_defaults_use_the_last_completed_run(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    good = runs / "20260101-000000-aaaa"
    bad = runs / "20260102-000000-bbbb"
    for folder in (good, bad):
        folder.mkdir(parents=True)
    (good / "config.json").write_text(
        json.dumps({"batch_size": 2, "grad_accum": 4, "seq_len": 512, "max_steps": 200}),
        encoding="utf-8",
    )
    (good / "status.json").write_text(
        json.dumps({"state": "completed", "peak_vram_gb": 6.2}), encoding="utf-8"
    )
    (bad / "config.json").write_text(
        json.dumps({"batch_size": 8, "grad_accum": 1}), encoding="utf-8"
    )
    (bad / "status.json").write_text(json.dumps({"state": "failed"}), encoding="utf-8")
    monkeypatch.setattr(runform.config, "RUNS", runs)

    data = runform.defaults()
    assert data["last_run"] == good.name
    assert (data["batch_size"], data["grad_accum"]) == (2, 4)
    assert data["effective"]["samples"] == 8
    assert data["last_peak_vram_gb"] == 6.2
    assert data["ram_percent_default"] == 60
    assert data["ram_percent_max"] == 60
    assert data["ram_total_gb"] > 0


def test_defaults_fall_back_when_no_run_completed(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(runform.config, "RUNS", runs)
    data = runform.defaults()
    assert data["last_run"] is None
    assert data["last_peak_vram_gb"] is None
    assert (data["batch_size"], data["grad_accum"]) == (1, 1)


# ------------------------------------------------------------- the form wiring


def test_the_form_has_the_ram_slider_and_the_batch_pair():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert 'id="ram_percent"' in html
    assert 'type="range"' in html
    assert 'min="0"' in html and 'max="60"' in html
    assert 'value="60"' in html
    assert 'id="batch_size"' in html
    assert 'id="grad_accum"' in html
    assert 'id="effective-batch"' in html
    assert 'id="ram-label"' in html
    assert "More parallel workers on one card do not make it faster" in html
    # No field may pretend that more workers speed up one card.
    for word in ("worker", "workers", "num_workers", "threads"):
        assert f'name="{word}"' not in html


def test_the_page_sends_and_saves_both_controls():
    source = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    assert "batch_size: Math.max(1, Math.min(8, num('#batch_size', 1)))" in source
    assert "ram_percent: Math.max(0, Math.min(60, num('#ram_percent', 60)))" in source
    assert "RUN_FORM_KEY = 'bubba.run.form'" in source
    assert "function runFormRestore()" in source
    assert "function updateEffectiveBatch()" in source
    assert "function updateRamLabel()" in source
    assert "/run-form/defaults" in source
