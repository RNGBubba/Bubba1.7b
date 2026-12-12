"""The trainer's step signals: expert load, update size, stability, areas.

Nothing here needs a GPU: the accumulator and the summaries take plain CPU
tensors, and the loop's decisions are pure functions.
"""

from __future__ import annotations

import math

import pytest
import torch
from trainer import expert_kernel, train


@pytest.fixture(autouse=True)
def _clean_accumulator():
    """Each test starts with an empty expert accumulator."""

    expert_kernel._EXPERT_COUNTS.clear()
    yield
    expert_kernel._EXPERT_COUNTS.clear()


# ------------------------------------------------------------------ expert load
def test_the_expert_accumulator_sums_layers_and_normalises():
    expert_kernel.note_expert_counts("layer-0", torch.tensor([1, 3, 0, 4], dtype=torch.int64))
    expert_kernel.note_expert_counts("layer-1", torch.tensor([2, 1, 0, 5], dtype=torch.int64))

    share = expert_kernel.take_expert_counts()

    assert share is not None
    assert len(share) == 4
    assert sum(share) == pytest.approx(1.0, abs=1e-4)
    # 3 + 1 = 4 of 16 routed slots for expert 1.
    assert share[1] == pytest.approx(0.25, abs=1e-4)
    assert share[2] == pytest.approx(0.0)


def test_taking_the_counts_clears_them():
    expert_kernel.note_expert_counts("layer-0", torch.tensor([1, 1], dtype=torch.int64))
    assert expert_kernel.take_expert_counts() is not None
    assert expert_kernel.take_expert_counts() is None


def test_no_route_means_no_field():
    assert expert_kernel.take_expert_counts() is None


def test_expert_summary_says_how_uneven_the_load_is():
    share = [0.5, 0.3, 0.001, 0.0]

    summary = expert_kernel.expert_summary(share, near_zero=0.002)

    assert summary is not None
    assert summary["experts"] == 4
    assert summary["max_share"] == pytest.approx(0.5)
    assert summary["max_ratio"] == pytest.approx(2.0)
    # 0.001 and 0.0 are both under the near-zero share.
    assert summary["near_zero"] == 2
    assert summary["zero"] == 1
    assert expert_kernel.expert_summary(None) is None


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
