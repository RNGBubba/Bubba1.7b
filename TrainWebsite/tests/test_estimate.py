"""The memory estimate for the Server page, checked against hand arithmetic.

Every test builds a fake model folder in ``tmp_path`` with the real geometry of
``exports/bubba-1_785b-256k-with-moe`` and a weight file of a known size, so no
GPU and no model load is needed. One test reads the real folder read-only and
skips when it is not on disk.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRAINWEBSITE = Path(__file__).resolve().parent.parent
PROJECT = TRAINWEBSITE.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import estimate as est  # noqa: E402

REAL = PROJECT / "exports" / "bubba-1_785b-256k-with-moe"
CARD = 12 * 10**9
WEIGHTS = 3_400_000
# 2 (K and V) x 36 layers x 256 (2 KV heads x 128) x 2 bytes.
PER_TOKEN = 36_864


def _model(tmp_path: Path, *, window: int = 262144, weights: int = WEIGHTS) -> Path:
    folder = tmp_path / "bubba-fake"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": 36,
                "num_attention_heads": 12,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "hidden_size": 1536,
                "vocab_size": 65536,
                "dtype": "bfloat16",
                "architectures": ["BubbaForCausalLM"],
                "max_position_embeddings": window,
            }
        ),
        encoding="utf-8",
    )
    with (folder / "model.safetensors").open("wb") as handle:
        handle.truncate(weights)
    return folder


@pytest.fixture()
def model(tmp_path, monkeypatch):
    monkeypatch.setattr(est, "card_bytes", lambda: CARD)
    return _model(tmp_path)


def test_per_token_is_36_kib(model):
    payload = est.estimate(model, 100_000)
    assert payload["cache"]["per_token"] == PER_TOKEN
    assert payload["geometry"]["kv_dim"] == 256
    assert payload["geometry"]["layers"] == 36


@pytest.mark.parametrize("limit", [4096, 100_000, 262_144])
def test_cache_bytes_are_exact_at_three_limits(model, limit):
    payload = est.estimate(model, limit)
    assert payload["cache"]["bytes"] == PER_TOKEN * limit
    # Query, key, value and output blocks of one layer.
    assert payload["attention"]["bytes"] == 4 * 12 * limit * 128 * 2
    # The last position only: one row of vocabulary, whatever the limit is.
    assert payload["logits"]["bytes"] == 65536 * 2
    # Hidden states that are live for the prompt (the fake has no MLP width).
    assert payload["activations"]["bytes"] == 2 * limit * 1536 * 2
    # The total is the six lines on the page, including the runtime reserve.
    assert payload["total"]["bytes"] == (
        WEIGHTS
        + PER_TOKEN * limit
        + 4 * 12 * limit * 128 * 2
        + 65536 * 2
        + 2 * limit * 1536 * 2
        + est.RESERVE_BYTES
    )
    assert payload["overhead"]["bytes"] == est.RESERVE_BYTES


def test_weights_are_the_file_size(model):
    payload = est.estimate(model, 100_000)
    assert payload["weights"]["bytes"] == WEIGHTS
    assert payload["weights"]["measured"] is True
    assert payload["weights"]["label"] == "3 MB"


def test_verdicts_follow_the_card(model, monkeypatch):
    # An 8 GB card: 4k is easy, 100k is tight (the reserve is counted now),
    # 256k is over the top.
    monkeypatch.setattr(est, "card_bytes", lambda: 8 * 10**9)
    assert est.estimate(model, 4096)["verdict"] == "fits easily"
    assert est.estimate(model, 100_000)["verdict"] == "tight"
    assert est.estimate(model, 262_144)["verdict"] == "will not fit"
    assert "more than the 8.0 GB" in est.estimate(model, 262_144)["verdict_text"]


def test_a_limit_above_the_window_is_refused(model):
    with pytest.raises(ValueError, match="262,144"):
        est.estimate(model, 1_000_000)
    with pytest.raises(ValueError):
        est.estimate(model, 0)


def test_the_offered_steps_go_all_the_way_to_256k(tmp_path, monkeypatch):
    # A card that holds 176k still offers 256k: the setting is never blocked.
    monkeypatch.setattr(est, "card_bytes", lambda: CARD)
    folder = _model(tmp_path, window=262_144)
    steps = est.limits_for(folder)
    assert steps == [4096, 8192, 16384, 32768, 65536, 100_000, 131_072, 176_128, 262_144]
    assert est.max_limit(folder) == 262_144
    assert est.fit_limit(folder) == 176_128
    assert all(step <= est.max_limit(folder) for step in steps)
    # 256k is on the list even though this card cannot hold its cache: the
    # setting is allowed and the estimate says what it costs.
    assert 262_144 in steps
    assert est.estimate(folder, 262_144)["fits"] is False


def test_a_window_between_steps_is_offered_once(tmp_path, monkeypatch):
    monkeypatch.setattr(est, "card_bytes", lambda: CARD)
    folder = _model(tmp_path, window=100_000)
    steps = est.limits_for(folder)
    # The window is a step, once, and 256k is still offered: the setting is his
    # to make, and the note says what a limit past the trained window costs.
    assert steps == [4096, 8192, 16384, 32768, 65536, 100_000, 131_072, 176_128, 262_144]
    assert steps.count(100_000) == 1
    assert est.max_limit(folder) == 262_144
    assert est.estimate(folder, 100_000)["note"].startswith(
        "The model was trained at 100,000 tokens."
    )


def test_no_cuda_has_no_verdict(model, monkeypatch):
    monkeypatch.setattr(est, "card_bytes", lambda: 0)
    payload = est.estimate(model, 100_000)
    assert payload["verdict"] == "unknown"
    assert payload["card"]["bytes"] == 0
    assert "could not be read" in payload["verdict_text"]


def test_formula_names_the_layers_and_the_limit(model):
    payload = est.estimate(model, 100_000)
    assert "36 layers" in payload["formula"]
    assert "100,000 tokens" in payload["formula"]
    assert "256" in payload["formula"]
    assert "256k" in payload["note"]
    assert "grow with the limit" in payload["grows"]


def test_attention_full_matrix_is_reported_but_not_counted(model):
    payload = est.estimate(model, 100_000)
    assert payload["attention"]["full_bytes"] == 12 * 100_000 * 100_000 * 2
    assert payload["attention"]["full_bytes"] > payload["total"]["bytes"]


def test_activations_cover_the_mlp_and_the_hidden_states(tmp_path, monkeypatch):
    monkeypatch.setattr(est, "card_bytes", lambda: CARD)
    folder = _model(tmp_path / "wide")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["intermediate_size"] = 8960
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")

    payload = est.estimate(folder, 100_000)
    assert payload["activations"]["mlp_bytes"] == 2 * 100_000 * 8960 * 2
    assert payload["activations"]["hidden_bytes"] == 2 * 100_000 * 1536 * 2
    assert payload["activations"]["bytes"] == 2 * 100_000 * 8960 * 2 + 2 * 100_000 * 1536 * 2


def test_logits_are_one_position_and_the_old_figure_is_kept(model):
    payload = est.estimate(model, 100_000)
    assert payload["logits"]["vocab"] == 65536
    # One row of vocabulary: 65,536 x 2 bytes.
    assert payload["logits"]["bytes"] == 131_072
    # The figure the old path held, kept on the record for the record.
    assert payload["logits"]["full_bytes"] == 13_107_200_000
    # The note describes the path that runs now, not the old one.
    assert "131 KB" in payload["logits"]["note"]
    assert "does not grow" in payload["logits"]["note"]
    assert "13.1 GB" not in payload["logits"]["note"]
    assert "logits are one position" in payload["grows"]
    assert payload["total"]["bytes"] < payload["attention"]["full_bytes"]


def test_the_half_size_cache_halves_only_the_cache(model):
    plain = est.estimate(model, 100_000)
    half = est.estimate(model, 100_000, "fp8")

    assert plain["cache"]["store"] == "bf16"
    assert plain["cache"]["bytes_per_value"] == 2
    assert half["cache"]["store"] == "fp8"
    assert half["cache"]["bytes_per_value"] == 1
    assert half["cache"]["per_token"] == PER_TOKEN // 2
    assert half["cache"]["bytes"] == plain["cache"]["bytes"] // 2
    # Every other line is untouched.
    for key in ("weights", "attention", "activations", "logits"):
        assert half[key]["bytes"] == plain[key]["bytes"], key
    assert half["total"]["bytes"] == plain["total"]["bytes"] - plain["cache"]["bytes"] // 2
    assert half["headroom"]["bytes"] > plain["headroom"]["bytes"]


def test_the_half_size_cache_says_it_is_not_exact(model):
    half = est.estimate(model, 100_000, "fp8")
    assert "no longer exact" in half["cache"]["note"]
    assert "full width" in est.estimate(model, 100_000)["cache"]["note"]
    # It is a choice, not the default: no limit changes the store on its own.
    assert est.estimate(model, 262_144)["cache"]["store"] == "bf16"
    assert est.cache_mode("nonsense") == "bf16"
    assert est.cache_mode(None) == "bf16"
    assert est.cache_mode("FP8") == "fp8"


@pytest.mark.skipif(not REAL.is_dir(), reason="the real 1.785B export is not on disk")
def test_the_real_export_has_a_256k_window():
    assert est.window(REAL) == 262_144
    payload = est.estimate(REAL, 100_000)
    assert payload["weights"]["bytes"] > 3 * 10**9
    assert payload["geometry"]["layers"] == 36
    assert payload["geometry"]["kv_dim"] == 256
    # The window is 256k; the card is not. The step is offered only if it fits.
    assert est.max_limit(REAL) < 262_144
    assert 262_144 not in payload["limits"]


# --- the 7B on this 12 GB card: the numbers the page now shows ----------------
# exports/bubba-7b-a1b as it is on disk: 16 layers, 16 KV heads of 128, bf16.
SEVEN_B = {
    "num_hidden_layers": 16,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "hidden_size": 2048,
    "intermediate_size": 1024,
    "vocab_size": 50304,
    "dtype": "bfloat16",
    "architectures": ["BubbaMoEForCausalLM"],
    "max_position_embeddings": 4096,
}
SEVEN_B_WEIGHTS = 13_838_323_712
CARD_3060 = 12_884_901_888
# reports/serve_7b_measured_2026-12-11.json: the 4-bit load allocated this.
MEASURED_FOUR_BIT = 4_183_036_416


def _seven_b(tmp_path: Path) -> Path:
    """The 7B folder's shape, with its index and no 13.8 GB of shards on disk.

    The real folder is sharded, and its index records the total size, so this
    is the same read path without writing a huge file into a temp folder.
    """

    folder = tmp_path / "bubba-7b-a1b"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(SEVEN_B), encoding="utf-8")
    (folder / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": SEVEN_B_WEIGHTS},
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
                    "lm_head.weight": "model-00003-of-00003.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    return folder


def test_a_sharded_folder_counts_every_shard(tmp_path, monkeypatch):
    # The old estimate read only model.safetensors, so this folder weighed 0 and
    # the page showed 654 MB: the cache and activations with no weights at all.
    monkeypatch.setattr(est, "card_bytes", lambda: CARD_3060)
    folder = _seven_b(tmp_path)
    assert est.weights_bytes(folder) == (SEVEN_B_WEIGHTS, True)
    payload = est.estimate(folder, 4096)
    assert payload["weights"]["bytes"] > 4 * 10**9
    assert payload["total"]["bytes"] > 5 * 10**9
    assert payload["weights"]["measured"] is True


def test_the_four_bit_load_matches_the_measured_figure(tmp_path, monkeypatch):
    monkeypatch.setattr(est, "card_bytes", lambda: CARD_3060)
    payload = est.estimate(_seven_b(tmp_path), 4096)
    assert payload["mode"] == "4bit"
    assert payload["weights"]["on_disk_bytes"] == SEVEN_B_WEIGHTS
    # Within 5% of what the served load allocated on the card.
    assert abs(payload["weights"]["bytes"] - MEASURED_FOUR_BIT) / MEASURED_FOUR_BIT < 0.05
    assert "packs the experts into 4 bits" in payload["verdict_text"]
    assert "12.9 GB" in payload["verdict_text"]


def test_the_kv_cache_table_of_the_7b(tmp_path):
    # 2 x 16 layers x 2048 (16 KV heads x 128) x 2 bytes = 128 KiB a token.
    folder = _seven_b(tmp_path)
    table = {
        4096: 536_870_912,
        32768: 4_294_967_296,
        131_072: 17_179_869_184,
        262_144: 34_359_738_368,
    }
    for limit, expected in table.items():
        payload = est.estimate(folder, limit)
        assert payload["cache"]["per_token"] == 131_072
        assert payload["cache"]["bytes"] == expected, limit
    assert est.estimate(folder, 262_144)["cache"]["label"] == "34.4 GB"


def test_the_default_limit_of_the_7b_is_4096(tmp_path):
    # 4096 is the window the checkpoint was trained at, so it is the default.
    assert est.default_limit(_seven_b(tmp_path)) == 4096


def test_the_box_allows_256k_and_the_card_holds_32k(tmp_path, monkeypatch):
    monkeypatch.setattr(est, "card_bytes", lambda: CARD_3060)
    folder = _seven_b(tmp_path)
    # The setting is allowed up to 256k, whatever this card can hold.
    assert est.max_limit(folder) == 262_144
    assert est.fit_limit(folder) == 32768
    payload = est.estimate(folder, 4096)
    assert payload["max_limit"] == 262_144
    assert payload["fit_limit"] == 32768
    assert payload["fits"] is True
    assert payload["warning"] is None
    # 256k is offered, with its cost in the owner's own terms.
    assert "256k is offered" in payload["note"]
    assert "34.4 GB of cache alone" in payload["note"]
    assert payload["verdict"] != "will not fit"


def test_a_bf16_model_above_the_card_is_served_4bit():
    assert est.weight_mode(SEVEN_B_WEIGHTS, CARD_3060) == "4bit"
    assert est.weight_mode(3_400_000_000, CARD_3060) == "bf16"
    # No card to fit: nothing to pack for.
    assert est.weight_mode(SEVEN_B_WEIGHTS, 0) == "bf16"


def test_256k_warns_with_the_real_number_and_is_still_allowed(tmp_path, monkeypatch):
    monkeypatch.setattr(est, "card_bytes", lambda: CARD_3060)
    folder = _seven_b(tmp_path)
    payload = est.estimate(folder, 262_144)
    assert payload["verdict"] == "will not fit"
    assert payload["fits"] is False
    # The exact sentence the owner asked for, with the measured numbers.
    assert payload["warning"] == (
        "262,144 needs 34.4 GB of cache alone, your card has 12.9 GB, "
        "this will not fit and start will fail."
    )
    assert "start will fail at this limit" in payload["verdict_text"]
    assert "The setting can still be saved" in payload["verdict_text"]
    # It is a step the page may offer, not a value it refuses.
    assert 262_144 in payload["limits"]
    assert payload["max_limit"] == 262_144
