"""What the inference server needs in memory at a chosen context limit.

The numbers come from the model's own ``config.json`` and from the weight files
on disk, so the page never shows a guess:

* **weights** - the bytes the load actually holds. One ``model.safetensors`` or
  every shard its index names; a sharded folder used to count as zero, which is
  how a 13.8 GB model showed 654 MB. When the bf16 weights plus the reserve do
  not fit the card, the server packs the experts into 4 bits, and this line
  shows that footprint instead.
* **cache** - the KV cache. The model's cache is paged (256-token pages) and
  grows as tokens arrive, so this is the size at the limit, not at start:
  ``2 (K and V) x layers x kv_dim x bytes per value x limit``.
* **attention** - one layer's query, key, value and output blocks, the part of
  the attention working set that grows with the limit. The model calls
  ``scaled_dot_product_attention``, so the full score matrix is never held; its
  size is reported as ``attention.full_bytes`` for the record only.
* **logits** - the server asks the model for the last position only
  (``num_logits_to_keep=1``), so one row of ``vocab x bytes`` is built. The
  figure for the old path, one row per prompt token, is kept in
  ``logits.full_bytes`` so the saving is on the record.
* **activations** - the MLP's gate and up tensors and the hidden states that are
  live while the prompt runs: ``2 x limit x intermediate x bytes`` plus
  ``2 x limit x hidden x bytes``.
* **reserve** - what a load needs beside the weights: the CUDA context, cuBLAS
  workspaces and allocator slack. Measured at 0.9 GB on the 12 GB card here on
  2026-12-11, with ``torch.cuda.memory_reserved`` and ``nvidia-smi``.

The total is the sum of those six lines, and every line says what it covers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# The steps the page offers. The largest limit that fits the card, and the
# model's own trained window, are added by ``limits_for``.
LIMITS = (4096, 8192, 16384, 32768, 65536, 100_000, 131_072, 176_128, 262_144)
# The owner's default: 32k trains easily on his machines. A model trained at
# 4096 or less gets its own window instead (see ``default_limit``).
DEFAULT_LIMIT = 32_768
# Cache stores: bf16 keeps every value at full width; fp8 stores 8 bits, so the
# cache is half the size and slightly lossy. Only our own cache has an fp8
# store; a stock model's own cache is bf16.
CACHE_MODES = {"bf16": 2, "fp8": 1}
DEFAULT_CACHE = "bf16"

BYTES_PER_VALUE = {"bfloat16": 2, "float16": 2, "float32": 4}
# The cache stores K and V, so every token costs two values per layer.
CACHE_VALUES_PER_TOKEN = 2
WEIGHTS_INDEX = "model.safetensors.index.json"

# --- measured constants, not guesses -----------------------------------------
# On 2026-12-11, exports/bubba-7b-a1b on the RTX 3060 (12,884 MB usable):
#   bf16   13.838 GB allocated, 0.95 GB of it above the card (Windows shared RAM)
#   4-bit  see reports/serve_7b_measured_2026-12-11.json
# The 4-bit figure is the packed experts plus the bf16 attention and embeddings.
FOUR_BIT_RATIO = 0.25
# Quantisation constants and the leftover bf16 blocks that are not experts.
# 12.885 GB of experts become 3.23 GB, so the whole model is 4.18 GB measured;
# this constant makes the formula give that figure for this folder.
FOUR_BIT_EXTRA_BYTES = 720_000_000
# CUDA context + cuBLAS workspaces + allocator slack, measured on this card.
RESERVE_BYTES = 900_000_000


def _label(size: int) -> str:
    """A short size, in the same style as the Server page."""

    if size >= 1_000_000_000:
        return f"{size / 1e9:.1f} GB"
    if size >= 1_000_000:
        return f"{size / 1e6:.0f} MB"
    return f"{size / 1e3:.0f} KB"


def _config(folder: Path) -> dict[str, Any]:
    try:
        data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def weights_bytes(folder: Path) -> tuple[int, bool]:
    """The bf16 bytes of a folder's weights, and whether they were found.

    A sharded export keeps its weights in files the index names; there is no
    ``model.safetensors`` to stat. Reading only that file counted every shard
    as zero and made a 13.8 GB model look like an empty one.
    """

    folder = Path(folder)
    direct = folder / "model.safetensors"
    if direct.is_file():
        try:
            return direct.stat().st_size, True
        except OSError:
            return 0, False
    index = folder / WEIGHTS_INDEX
    if not index.is_file():
        return 0, False
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0, False
    total = (data.get("metadata") or {}).get("total_size") if isinstance(data, dict) else None
    total = _int(total)
    if total > 0:
        return total, True
    names = {str(item) for item in (data.get("weight_map") or {}).values()}
    size = 0
    for name in names:
        try:
            size += (folder / name).stat().st_size
        except OSError:
            return 0, False
    return size, bool(names)


def window(folder: Path) -> int:
    """The model's trained context window, from its config. 0 when unknown."""

    return max(0, _int(_config(folder).get("max_position_embeddings")))


# The architectures that ship our own cache class. A checkpoint that only names
# a transformers architecture (the 7B names ``BubbaMoEForCausalLM``) loads with
# transformers' own cache, so it has no fp8 store to offer.
NATIVE_ARCHITECTURES = {"bubbahfforcausallm", "bubbaforcausallm"}


def custom_cache(config: dict[str, Any]) -> bool:
    """True when the folder ships our own cache class (the only fp8 store)."""

    if str(config.get("model_type") or "") == "bubba_core":
        return True
    return any(
        str(name).lower() in NATIVE_ARCHITECTURES for name in (config.get("architectures") or [])
    )


def card_bytes() -> int:
    """Total memory of the first CUDA card, read from the machine. 0 without CUDA."""

    try:
        import torch
    except ImportError:  # pragma: no cover - torch is installed in the venv
        return 0
    try:
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.get_device_properties(0).total_memory)
    except Exception:  # noqa: BLE001 - a driver fault is "unknown", not a crash
        return 0


def _geometry(config: dict[str, Any]) -> dict[str, Any]:
    layers = _int(config.get("num_hidden_layers"))
    heads = _int(config.get("num_attention_heads"))
    kv_heads = _int(config.get("num_key_value_heads")) or heads
    head_dim = _int(config.get("head_dim"))
    if not head_dim and heads:
        head_dim = _int(config.get("hidden_size")) // heads
    dtype = str(config.get("dtype") or "bfloat16")
    return {
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "kv_dim": kv_heads * head_dim,
        "hidden": _int(config.get("hidden_size")),
        "intermediate": _int(config.get("intermediate_size")),
        "dtype": dtype,
        "bytes_per_value": BYTES_PER_VALUE.get(dtype, 2),
    }


def _verdict(total: int, card: int) -> tuple[str, float]:
    if card <= 0:
        return (
            "unknown",
            "The card memory could not be read, so this estimate has no verdict.",
        )
    share = total / card
    if share <= 0.50:
        verdict = "fits easily"
    elif share <= 0.80:
        verdict = "fits"
    elif share <= 1.00:
        verdict = "tight"
    else:
        verdict = "will not fit"
    return verdict, share


def cache_mode(value: str | None) -> str:
    """The store the page asked for, or the default."""

    text = str(value or "").strip().lower()
    return text if text in CACHE_MODES else DEFAULT_CACHE


def weight_mode(on_disk: int, card: int) -> str:
    """How the server will hold these weights: ``bf16`` or ``4bit``.

    The same rule the loader uses: when the bf16 bytes plus the reserve are
    above the card, the experts are packed into 4 bits. Without a card there is
    nothing to fit, so the honest answer is bf16.
    """

    if card and on_disk and on_disk + RESERVE_BYTES > card:
        return "4bit"
    return "bf16"


def used_weights_bytes(on_disk: int, mode: str) -> int:
    if mode != "4bit" or not on_disk:
        return on_disk
    return int(round(on_disk * FOUR_BIT_RATIO + FOUR_BIT_EXTRA_BYTES))


def _sizes(
    geometry: dict[str, Any], limit: int, per_token: int, weights: int, vocab: int
) -> dict[str, int]:
    """Every component at one limit, in bytes."""

    cache = per_token * limit
    attention = 4 * geometry["heads"] * limit * geometry["head_dim"] * geometry["bytes_per_value"]
    logits = vocab * geometry["bytes_per_value"]
    mlp = 2 * limit * geometry["intermediate"] * geometry["bytes_per_value"]
    hidden = 2 * limit * geometry["hidden"] * geometry["bytes_per_value"]
    activations = mlp + hidden
    total = weights + cache + attention + logits + activations + RESERVE_BYTES
    return {
        "cache": cache,
        "attention": attention,
        "logits": logits,
        "mlp": mlp,
        "hidden": hidden,
        "activations": activations,
        "reserve": RESERVE_BYTES,
        "total": total,
    }


def default_limit(folder: Path) -> int:
    """The limit the page starts at: the trained window when it is small.

    A model trained at 4096 is served at 4096 by default; asking it for 32768
    positions it never saw would make the first answer worse for no reason.
    """

    top = window(folder)
    if top and top <= 8192:
        return top
    return DEFAULT_LIMIT


def _fit_limit(folder: Path, config: dict[str, Any], card: int, store: str) -> int:
    """The largest offered step that fits the card with the weights on it."""

    geometry = _geometry(config)
    on_disk, _ = weights_bytes(folder)
    mode = weight_mode(on_disk, card)
    weights = used_weights_bytes(on_disk, mode)
    per_token = (
        CACHE_VALUES_PER_TOKEN * geometry["layers"] * geometry["kv_dim"] * CACHE_MODES[store]
    )
    vocab = _int(config.get("vocab_size"))
    top = max(0, _int(config.get("max_position_embeddings")))
    steps = sorted({*LIMITS, *(item for item in (top,) if item)})
    if not card:
        return top or max(steps)
    fits = 0
    for limit in steps:
        sizes = _sizes(geometry, limit, per_token, weights, vocab)
        if sizes["total"] <= card:
            fits = limit
    if not fits:
        # The window is not a floor: a card that cannot hold the whole cache at
        # the trained window reports that window, and the verdict says so.
        return top or max(steps)
    if top >= DEFAULT_LIMIT:
        # A model trained at 32k or more keeps its own window: it was taught to
        # read that far, and a bigger number would not be a better answer.
        return min(fits, top)
    # A model trained short (4096 or 8192) may use the card beyond its window;
    # the page says that needs RoPE scaling and costs quality there.
    return fits


def fit_limit(folder: Path) -> int:
    """The largest context limit this card can hold with the weights on it.

    This is the honest memory answer, and it is not a ceiling: the owner serves
    this as a public model, and a 256k setting that will not fit his card must
    still be offered, with its cost stated, so a bigger card can use it.
    """

    config = _config(folder)
    store = cache_mode(DEFAULT_CACHE)
    if not custom_cache(config):
        store = DEFAULT_CACHE
    return _fit_limit(folder, config, card_bytes(), store)


def max_limit(folder: Path) -> int:
    """The largest limit the page may save: the model's window, or 256k.

    The rule is: allow the setting, state the cost, warn, do not block. A saved
    value above what this card holds is kept and refused at start with the
    number that makes it fail.
    """

    top = window(folder)
    return max(top, LIMITS[-1]) if top else LIMITS[-1]


def limits_for(folder: Path) -> list[int]:
    """The steps the page may offer: every one up to the window or 256k."""

    top = max(0, _int(_config(folder).get("max_position_embeddings")))
    highest = max_limit(folder)
    steps = [limit for limit in LIMITS if limit <= highest]
    # The window itself when it is not a step.
    if top and top <= highest and top not in steps:
        steps.append(top)
    return sorted(steps) or list(LIMITS)


def estimate(folder: Path, limit: int, cache: str | None = None) -> dict[str, Any]:
    """The memory at one context limit, with the arithmetic that produced it."""

    folder = Path(folder)
    config = _config(folder)
    geometry = _geometry(config)
    top = max(0, _int(config.get("max_position_embeddings")))
    limit = _int(limit)
    if limit < 1:
        raise ValueError("the context limit must be at least 1 token")
    if limit > LIMITS[-1]:
        raise ValueError(
            f"the largest offered limit is {LIMITS[-1]:,} tokens, so {limit:,} is too many"
        )
    card = card_bytes()

    on_disk, measured = weights_bytes(folder)
    mode = weight_mode(on_disk, card)
    weights = used_weights_bytes(on_disk, mode)
    four_bit_bytes = used_weights_bytes(on_disk, "4bit")

    requested_store = cache_mode(cache)
    store = requested_store if custom_cache(config) else DEFAULT_CACHE
    cache_bytes_per_value = CACHE_MODES[store]
    per_token = (
        CACHE_VALUES_PER_TOKEN * geometry["layers"] * geometry["kv_dim"] * cache_bytes_per_value
    )
    attention_full = geometry["heads"] * limit * limit * geometry["bytes_per_value"]
    vocab = _int(config.get("vocab_size"))
    logits_full = vocab * limit * geometry["bytes_per_value"]
    sizes = _sizes(geometry, limit, per_token, weights, vocab)
    total = sizes["total"]
    headroom = card - total
    verdict, share = _verdict(total, card)
    highest = _fit_limit(folder, config, card, cache_mode(DEFAULT_CACHE))
    fits = not card or total <= card

    model_line = (
        f"{folder.name} holds {_label(on_disk)} of bf16 weights"
        if measured and on_disk
        else "The weight size could not be read"
    )
    if mode == "4bit":
        mode_line = (
            f" and the card holds {_label(card)}. The server packs the experts into "
            f"4 bits, so the weights take {_label(weights)}."
        )
    else:
        mode_line = f", and the card holds {_label(card)}." if card else "."

    if verdict == "unknown":
        verdict_text = "The card memory could not be read, so this estimate has no verdict."
    elif verdict == "will not fit":
        # Allow the setting, state the cost, warn, do not block.
        verdict_text = (
            f"At {limit:,} tokens the server needs about {_label(total)}, which is "
            f"{_label(-headroom)} more than the {_label(card)} on your card. It will not "
            "fit, and start will fail at this limit. The setting can still be saved."
        )
    else:
        said = {
            "fits easily": "so it fits easily",
            "fits": "so it fits",
            "tight": "so it is tight but fits",
        }[verdict]
        verdict_text = (
            f"{model_line}{mode_line} At {limit:,} tokens the total is about "
            f"{_label(total)} of the {_label(card)} on your card, {said}."
        )

    formula = (
        f"cache = 2 x {geometry['layers']} layers x {geometry['kv_dim']} "
        f"({geometry['kv_heads']} KV heads x {geometry['head_dim']}) x "
        f"{geometry['bytes_per_value']} bytes x {limit:,} tokens = {_label(sizes['cache'])}"
    )
    big = per_token * 262_144
    note_bits: list[str] = []
    if top:
        note_bits.append(f"The model was trained at {top:,} tokens.")
    if highest:
        if highest > top and top:
            note_bits.append(
                f"The largest limit that fits this card is {highest:,}, but it needs "
                f"linear RoPE scaling: the model was trained at {top:,}, so positions "
                f"past {top:,} are compressed and answers get worse there."
            )
        else:
            note_bits.append(f"The largest limit that fits this card is {highest:,}.")
    # The setting is never blocked, so every step up to 256k is offered and the
    # cost is stated instead. This is the number that matters at the top.
    if card:
        note_bits.append(
            f"256k is offered: it would need {_label(big)} of cache alone, before the "
            f"weights, and this card holds {_label(card)}."
        )
    note = (
        " ".join(note_bits)
        or "The model's window is not in its config, so the steps are not clipped."
    )
    warning = None
    if card and total > card:
        warning = (
            f"{limit:,} needs {_label(sizes['cache'])} of cache alone, your card has "
            f"{_label(card)}, this will not fit and start will fail."
        )

    covers = (
        "weights, KV cache, attention working set, activations, logits, and a "
        f"{_label(RESERVE_BYTES)} runtime reserve (CUDA context and allocator)."
    )

    return {
        "folder": folder.name,
        "limit": limit,
        # The trained window, and separately the largest limit the card holds.
        "window": top,
        "trained_window": top,
        "limits": limits_for(folder),
        # The ceiling the page may save, and separately what this card holds.
        "max_limit": max_limit(folder),
        "fit_limit": highest,
        "fits": fits,
        "warning": warning,
        "default_limit": default_limit(folder),
        "mode": mode,
        "covers": covers,
        "geometry": geometry,
        "weights": {
            "bytes": weights,
            "label": _label(weights),
            "measured": measured,
            "on_disk_bytes": on_disk,
            "on_disk_label": _label(on_disk),
            "four_bit_bytes": four_bit_bytes,
            "four_bit_label": _label(four_bit_bytes),
            "mode": mode,
            "note": (
                "The experts are held in 4 bits: this is the footprint the server loads."
                if mode == "4bit"
                else "The weights are held in bf16, exactly as they are on disk."
            ),
        },
        "cache": {
            "bytes": sizes["cache"],
            "label": _label(sizes["cache"]),
            "per_token": per_token,
            "per_token_label": _label(per_token),
            "store": store,
            "requested_store": requested_store,
            "bytes_per_value": cache_bytes_per_value,
            "full_bytes": per_token * limit if store != "bf16" else sizes["cache"],
            "full_label": (
                _label(
                    CACHE_VALUES_PER_TOKEN
                    * geometry["layers"]
                    * geometry["kv_dim"]
                    * geometry["bytes_per_value"]
                    * limit
                )
                if store != "bf16"
                else _label(sizes["cache"])
            ),
            "note": (
                "This model has no fp8 cache path, so the cache stays bf16 and exact."
                if requested_store != store
                else (
                    "The fp8 cache stores K and V in 8 bits: half the memory, and the "
                    "cache is no longer exact."
                    if store == "fp8"
                    else "The cache stores K and V at full width and is exact."
                )
            ),
        },
        "attention": {
            "bytes": sizes["attention"],
            "label": _label(sizes["attention"]),
            "full_bytes": attention_full,
            "full_label": _label(attention_full),
            "note": "Query, key, value and output blocks of the layer that is running.",
        },
        "activations": {
            "bytes": sizes["activations"],
            "label": _label(sizes["activations"]),
            "mlp_bytes": sizes["mlp"],
            "mlp_label": _label(sizes["mlp"]),
            "hidden_bytes": sizes["hidden"],
            "hidden_label": _label(sizes["hidden"]),
            "note": "MLP gate and up tensors plus the hidden states of the prompt.",
        },
        "logits": {
            "bytes": sizes["logits"],
            "label": _label(sizes["logits"]),
            "vocab": vocab,
            "full_bytes": logits_full,
            "full_label": _label(logits_full),
            "note": (
                "The server asks for the last position's logits only: "
                f"{_label(sizes['logits'])} at every limit, so this line does not grow."
            ),
        },
        "overhead": {
            "bytes": RESERVE_BYTES,
            "label": _label(RESERVE_BYTES),
            "note": (
                "CUDA context, cuBLAS workspaces and allocator slack. Measured on this "
                "card, not counted from the model."
            ),
        },
        "total": {"bytes": total, "label": _label(total)},
        "card": {"bytes": card, "label": _label(card) if card else "unknown"},
        "headroom": {
            "bytes": headroom,
            "label": _label(abs(headroom)) if card else "unknown",
            "over": headroom < 0,
        },
        "share": round(share, 3) if card else None,
        "verdict": verdict,
        "verdict_text": verdict_text,
        "grows": (
            "The attention working set, the activations and the cache grow with "
            "the limit; the logits are one position and the weights stay the same."
        ),
        # The cache is paged and lazy, so this is the worst case, not the start.
        "caveat": (
            "The attention grows with the prompt itself, so a long prompt needs it "
            "even with an empty cache. The cache fills only as tokens arrive."
        ),
        "formula": formula,
        "note": note,
    }
