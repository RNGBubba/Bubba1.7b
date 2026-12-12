"""The model note is generated from real numbers, and no record reads untrained."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parents[1]
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import config, modelnotes  # noqa: E402


# ------------------------------------------------------------------ the bands
def test_no_record_reads_as_untrained() -> None:
    note = modelnotes.build_note(tokens=0, has_record=True, base="Qwen2.5-1.5B")
    assert note.startswith("Test model. Not trained for quality.")
    assert "pretrained: not recorded" in note


def test_the_bands_switch_at_their_edges() -> None:
    cases = {
        0: "Test model.",
        999_999: "Test model.",
        1_000_000: "Early training. 1,000,000 tokens so far.",
        99_999_999: "Early training. 99,999,999 tokens so far.",
        100_000_000: "Partly trained. 100,000,000 tokens so far.",
        999_999_999: "Partly trained. 999,999,999 tokens so far.",
        1_000_000_000: "Trained on 1,000,000,000 tokens.",
    }
    for tokens, opening in cases.items():
        note = modelnotes.build_note(tokens=tokens)
        assert note.startswith(opening), (tokens, note)
        if tokens == 0:
            assert "tokens so far" not in note
        elif tokens < 1_000_000:
            # The test band says no count, so the real count stands next to it.
            assert f"{tokens:,} tokens so far" in note


def test_tokens_have_thousands_separators() -> None:
    assert modelnotes.tokens_text(102400) == "102,400 tokens"
    assert "102,400 tokens" in modelnotes.build_note(tokens=102_400)


def test_a_known_run_puts_steps_date_and_loss_in_the_sentence() -> None:
    note = modelnotes.build_note(
        tokens=102_400,
        steps=200,
        last_run_at="2026-12-10T11:10:18+00:00",
        last_loss=1.84059,
        base="bubba-3b-v3-moe-allmoe",
        base_pretrained=False,
    )
    assert "200 steps" in note
    assert "last run 2026-12-10" in note
    assert "loss 1.84" in note
    assert "Base bubba-3b-v3-moe-allmoe, not pretrained." in note


def test_an_moe_shows_total_and_active() -> None:
    note = modelnotes.build_note(tokens=0, params=3_044_170_765, active_params=1_544_402_432)
    assert "3.04B total / 1.54B active." in note


def test_a_dense_model_shows_only_its_total() -> None:
    note = modelnotes.build_note(tokens=0, params=2_989_471_680)
    assert "2.98B total." in note
    assert "active" not in note


# --------------------------------------------------------------- the registry
def _write_export(root: Path, folder: str, config_payload: dict, record: dict | None) -> Path:
    path = root / "exports" / folder
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config_payload), encoding="utf-8")
    (path / "model.safetensors").write_text("", encoding="utf-8")
    if record is not None:
        (path / "export.json").write_text(json.dumps(record), encoding="utf-8")
    return path


def test_the_registry_sends_a_generated_note_for_every_row(tmp_path, monkeypatch) -> None:
    exports = tmp_path / "exports"
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_export(
        tmp_path,
        "bubba-demo",
        {"bubba_untrained": True, "num_hidden_layers": 4},
        {"parameter_count": 1_500_000_000, "tokens_total": 0, "steps_total": 0},
    )
    monkeypatch.setattr(config, "MODEL_ROOTS", [exports])
    monkeypatch.setattr(config, "PROJECT", tmp_path)
    monkeypatch.setattr(config, "RUNS", runs)
    monkeypatch.setattr(config, "modelnames", config.modelnames)

    rows = config.model_registry()
    assert rows, "the registry must list the export"
    row = rows[0]
    assert row["note"].startswith("Test model.")
    assert row["params"] == 1_500_000_000
    assert row["note_facts"]["tokens"] == 0


def test_a_merged_export_with_no_manifest_still_has_a_record(tmp_path, monkeypatch) -> None:
    exports = tmp_path / "exports"
    runs = tmp_path / "runs"
    runs.mkdir()
    _write_export(
        tmp_path,
        "bubba-merged",
        {"bubba_fine_tuned": True},
        {
            "kind": "merged",
            "parameter_count": 2_989_471_680,
            "own_tokens": 102_400,
            "steps_total": 200,
            "created_at": "2026-12-10T11:24:53+00:00",
            "base_model": str(tmp_path / "exports" / "bubba-base"),
        },
    )
    monkeypatch.setattr(config, "MODEL_ROOTS", [exports])
    monkeypatch.setattr(config, "PROJECT", tmp_path)
    monkeypatch.setattr(config, "RUNS", runs)

    row = config.model_registry()[0]
    assert row["params"] == 2_989_471_680
    assert row["note_facts"]["tokens"] == 102_400
    assert row["note_facts"]["steps"] == 200
    assert "last run 2026-12-10" in row["note"]
    assert row["note_facts"]["base"] == "bubba-base"


@pytest.mark.parametrize("tokens", [0, 1_000_000])
def test_the_page_never_hides_the_note(monkeypatch, tokens) -> None:
    # The form always renders ``model.note``; a model without a note still gets
    # a sentence, and the sentence for no training says so.
    note = modelnotes.build_note(tokens=tokens)
    assert note
    assert note[0].isupper()


# ------------------------------------------- the first band must fit its base
def test_a_pretrained_base_that_can_answer_is_not_told_it_cannot() -> None:
    note = modelnotes.build_note(
        tokens=0,
        base="Qwen/Qwen2.5-1.5B",
        base_pretrained=True,
        params=1_624_373_777,
        active_params=1_543_714_304,
    )
    assert note.startswith("Can answer now, on its base Qwen/Qwen2.5-1.5B alone.")
    assert "It cannot answer" not in note
    assert "None of our training is in it yet." in note


def test_a_pretrained_base_with_a_small_count_states_the_real_count() -> None:
    note = modelnotes.build_note(tokens=102_400, base="Qwen2.5-1.5B", base_pretrained=True)
    assert "Only 102,400 tokens of our training so far." in note
    # Under 1M the model is still not ours: the base is named, once.
    assert note.count("Qwen2.5-1.5B") == 1
    assert "not ours" not in note


def test_an_unrecorded_base_falls_back_to_the_plain_words() -> None:
    # base_pretrained=None means we do not know it can answer, so we may not say so.
    note = modelnotes.build_note(tokens=0, base="something", base_pretrained=None)
    assert note.startswith("Test model. Not trained for quality. It cannot answer new prompts yet.")
    assert "Can answer now" not in note


def test_a_base_that_was_not_pretrained_keeps_the_plain_words() -> None:
    note = modelnotes.build_note(tokens=500_000, base="bubba-base", base_pretrained=False)
    assert note.startswith("Test model. Not trained for quality. It cannot answer new prompts yet.")
    assert "500,000 tokens so far" in note
    assert "Base bubba-base, not pretrained." in note


@pytest.mark.parametrize("tokens", [1_000_000, 100_000_000, 1_000_000_000])
def test_later_bands_ignore_the_base_variant(tokens: int) -> None:
    # Once our tokens are the story, the pretrained-base wording must not appear.
    note = modelnotes.build_note(tokens=tokens, base="x", base_pretrained=True)
    assert "Can answer now" not in note
    assert "Base x, pretrained." in note
