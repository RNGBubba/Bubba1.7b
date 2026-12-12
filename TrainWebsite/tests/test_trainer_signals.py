"""The trainer's step signals: update size, stability and areas.

Nothing here needs a GPU: the summaries take plain CPU tensors, and the loop's
decisions are pure functions. The expert-load signal went with the expert arm
in the Phase 2b cut; this trainer has no expert path to measure.
"""

from __future__ import annotations

import math

import pytest
import torch
from trainer import train


# ------------------------------------------------------------------ stability
def test_a_non_finite_loss_is_not_writable():
    assert train.step_is_writable(1.5, 0.9) is True
    assert train.step_is_writable(float("nan"), 0.9) is False
    assert train.step_is_writable(1.5, float("inf")) is False
    assert train.step_is_writable(None, 0.9) is False


def test_a_nan_step_writes_nothing_and_counts_the_skip():
    """The loop's rule, applied to a short stream with one bad step."""

    written: list[dict[str, float]] = []
    skipped = 0
    for loss, grad in ((1.5, 0.4), (float("nan"), 0.4), (1.4, 0.4)):
        if not train.step_is_writable(loss, grad):
            skipped += 1
            continue
        written.append({"loss": loss})

    assert skipped == 1
    assert len(written) == 2
    assert all(math.isfinite(row["loss"]) for row in written)


def test_a_missing_weight_stops_the_run_with_a_failed_status(tmp_path):
    import json

    model = tmp_path / "model"
    model.mkdir()
    weights = model / "model.safetensors"
    weights.write_text("weights\n", encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    weights.unlink()
    assert train.stop_if_base_missing(run, model, 2, "run-1", 3) is True
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["step"] == 2
    assert "model.safetensors" in status["message"]
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert metrics[-1]["state"] == "failed"


def test_a_removed_weight_file_is_named_before_the_next_step(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}\n", encoding="utf-8")
    weights = model / "model.safetensors"
    weights.write_text("weights\n", encoding="utf-8")
    assert train.missing_base_file(model) is None
    weights.unlink()
    missing = train.missing_base_file(model)
    assert missing is not None and missing.endswith("model.safetensors")


def test_a_missing_shard_is_named(tmp_path):
    import json

    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "shard-a.safetensors", "b": "shard-b.safetensors"}}),
        encoding="utf-8",
    )
    (model / "shard-a.safetensors").write_text("a\n", encoding="utf-8")
    (model / "shard-b.safetensors").write_text("b\n", encoding="utf-8")
    assert train.missing_base_file(model) is None
    (model / "shard-b.safetensors").unlink()
    missing = train.missing_base_file(model)
    assert missing is not None and missing.endswith("shard-b.safetensors")


def test_a_spike_is_flagged_against_the_average():
    assert train.is_loss_spike(9.0, 2.0, 10) is True
    assert train.is_loss_spike(3.0, 2.0, 10) is False
    # Too early to call anything a spike, and no average yet.
    assert train.is_loss_spike(9.0, 2.0, 3) is False
    assert train.is_loss_spike(9.0, None, 10) is False


# ------------------------------------------------------------------ update size
def test_update_size_reads_the_change_not_the_gradient():
    before = torch.zeros(3, dtype=torch.float32)
    now = torch.tensor([3.0, 4.0, 0.0])

    snapshot = train.adapter_snapshot([("adapter", before)])
    size = train.update_size(snapshot, [("adapter", now)])

    assert size is not None
    assert size[0] == pytest.approx(5.0)
    assert size[1] == 2


def test_update_size_is_absent_without_a_snapshot():
    assert train.update_size(None, [("adapter", torch.zeros(2))]) is None
    assert train.update_size({}, []) is None
    assert train.adapter_snapshot([]) is None


# ------------------------------------------------------------------ loss per area
def test_a_batch_without_an_area_adds_nothing():
    seen: dict[str, dict[str, float]] = {}

    train.note_areas(seen, train.areas_of({"input_ids": torch.zeros(1)}), 1.2, 128)

    assert seen == {}
    assert train.areas_of({"area": ""}) is None


def test_areas_are_read_as_a_string_or_a_list():
    assert train.areas_of({"area": "cooking"}) == ["cooking"]
    assert train.areas_of({"area": ["cooking", "code"]}) == ["cooking", "code"]
    assert train.areas_of({"area": [1, 2]}) is None


def test_loss_per_area_is_weighted_by_the_tokens_it_carried():
    seen: dict[str, dict[str, float]] = {}
    train.note_areas(seen, ["cooking"], 2.0, 100)
    train.note_areas(seen, ["cooking", "code"], 4.0, 200)

    summary = train.area_summary(seen)

    assert summary["cooking"]["tokens"] == 200
    assert summary["cooking"]["loss"] == pytest.approx((2.0 * 100 + 4.0 * 100) / 200)
    assert summary["code"]["tokens"] == 100
    assert summary["code"]["loss"] == pytest.approx(4.0)
