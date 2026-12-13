"""Read the model geometry the trainer wraps, and refuse a different base.

Everything about layer types, depth and width comes from the model folder's
``config.json``. No count is hard-coded: a base with a different mix of conv,
full-attention and sliding-attention layers is wrapped as it is, and a layer
type that receives no adapter stops the run before the first step.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ATTENTION_TYPES = ("full_attention", "sliding_attention")
KNOWN_TYPES = ("conv",) + ATTENTION_TYPES
SUPPORTED_MODEL_TYPES = ("lfm3",)

# Keys that only an old base has. They are matched against the lower-cased
# config text, so a nested block (``"moe": {...}``) is caught too.
OLD_BASE_MARKERS = (
    "olmoe",
    "moe_intermediate_size",
    "num_local_experts",
    "num_experts_per_tok",
    "router_aux_loss_coef",
    "norm_topk_prob",
    "shared_expert_intermediate_size",
    "moe_layer_freq",
    "expert_layer_freq",
)

_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class ModelMismatch(RuntimeError):
    """The model folder is not the base this trainer is built for."""


class AdapterCoverageError(RuntimeError):
    """A layer type would train with no adapter at all."""


@dataclass(frozen=True)
class ModelProfile:
    """The geometry the trainer needs, read from ``config.json``."""

    path: Path
    model_type: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    max_position_embeddings: int
    sliding_window: int | None
    vocab_size: int
    tie_word_embeddings: bool
    layer_types: tuple[str, ...] = field(default_factory=tuple)

    def counts_by_type(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for layer_type in self.layer_types:
            counts[layer_type] = counts.get(layer_type, 0) + 1
        return counts

    def type_of_layer(self, index: int) -> str:
        if 0 <= index < len(self.layer_types):
            return self.layer_types[index]
        return "unknown"


def read_config(model_path: Path) -> dict[str, Any]:
    path = Path(model_path) / "config.json"
    if not path.is_file():
        raise ModelMismatch(f"the model folder has no config.json: {Path(model_path)}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelMismatch(f"config.json is not valid JSON: {path} ({exc})") from exc


def stale_markers(config: dict[str, Any]) -> list[str]:
    """The old-base markers present in this config, lower-cased."""

    text = json.dumps(config).lower()
    return [marker for marker in OLD_BASE_MARKERS if marker in text]


def read_profile(model_path: Path) -> ModelProfile:
    """Read and check the geometry, or raise :class:`ModelMismatch` with a reason."""

    folder = Path(model_path).resolve()
    config = read_config(folder)

    markers = stale_markers(config)
    if markers:
        raise ModelMismatch(
            f"this model is not the Bubba1.7b base (LFM3-1.7B): config.json carries "
            f"the old-base key(s) {', '.join(markers)}. Point model_path at the "
            f"Bubba1.7b export."
        )
    model_type = str(config.get("model_type") or "")
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ModelMismatch(
            f"model_type is {model_type!r}; this trainer wraps {' or '.join(SUPPORTED_MODEL_TYPES)} only."
        )

    layer_types = config.get("layer_types")
    if not isinstance(layer_types, list) or not layer_types:
        raise ModelMismatch(
            "config.json has no layer_types list. The trainer reads the layer types from it and "
            "will not guess a hybrid pattern."
        )
    types = tuple(str(item) for item in layer_types)
    unknown = sorted({item for item in types if item not in KNOWN_TYPES})
    if unknown:
        raise ModelMismatch(
            f"layer_types has unknown type(s) {', '.join(unknown)}; this trainer knows "
            f"{', '.join(KNOWN_TYPES)}. A new layer type needs its adapter path and a test."
        )

    try:
        layers = int(config["num_hidden_layers"])
        hidden = int(config["hidden_size"])
        heads = int(config["num_attention_heads"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelMismatch(f"config.json is missing a geometry key: {exc}") from exc
    if len(types) != layers:
        raise ModelMismatch(
            f"layer_types names {len(types)} layers but num_hidden_layers is {layers}."
        )
    head_dim = int(config.get("head_dim") or (hidden // max(1, heads)))
    if heads * head_dim != hidden:
        raise ModelMismatch(
            f"geometry does not add up: {heads} heads x {head_dim} is not hidden_size {hidden}."
        )

    return ModelProfile(
        path=folder,
        model_type=model_type,
        hidden_size=hidden,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=int(config.get("num_key_value_heads") or heads),
        head_dim=head_dim,
        intermediate_size=int(config.get("intermediate_size") or 0),
        max_position_embeddings=int(config.get("max_position_embeddings") or 0),
        sliding_window=(
            int(config["sliding_window"]) if config.get("sliding_window") is not None else None
        ),
        vocab_size=int(config.get("vocab_size") or 0),
        tie_word_embeddings=bool(config.get("tie_word_embeddings", True)),
        layer_types=types,
    )


# ------------------------------------------------------------------- adapter
def layer_group(name: str, profile: ModelProfile) -> str:
    """``conv``, ``attention``, ``ffn`` or ``other`` for one parameter name."""

    match = _LAYER.search(name)
    if match is None:
        return "other"
    index = int(match.group(1))
    if ".feed_forward." in name:
        return "ffn"
    layer_type = profile.type_of_layer(index)
    if layer_type == "conv":
        return "conv"
    if layer_type in ATTENTION_TYPES:
        return "attention"
    return "other"


def adapter_coverage(model: Any, profile: ModelProfile) -> dict[str, Any]:
    """Count wrapped modules per layer type and refuse an uncovered type.

    Returns the counts, the modules that carry no adapter, and the layer types
    that got none. Raises :class:`AdapterCoverageError` when a type got none:
    a run that trains two of three block types silently is worse than no run.
    """

    from lora import LoRALinear  # local: keeps the config reader importable without torch

    per_layer = {index: 0 for index in range(profile.num_hidden_layers)}
    outside = 0
    modules = 0
    unwrapped: dict[str, int] = {}

    def visit(parent: Any, prefix: str) -> None:
        # A LoRALinear is counted and not entered: its children are the frozen
        # 4-bit base and the two low-rank matrices, and they are not "unwrapped".
        nonlocal modules, outside
        for name, child in parent.named_children():
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, LoRALinear):
                modules += 1
                match = _LAYER.search(full)
                index = int(match.group(1)) if match else -1
                if index in per_layer:
                    per_layer[index] += 1
                else:
                    outside += 1
                continue
            if not any(True for _ in child.children()):
                leaf = f"{layer_group(full, profile)}|{type(child).__name__}"
                unwrapped[leaf] = unwrapped.get(leaf, 0) + 1
            visit(child, full)

    visit(model, "")

    by_type: dict[str, int] = {}
    for index, count in per_layer.items():
        layer_type = profile.type_of_layer(index)
        by_type[layer_type] = by_type.get(layer_type, 0) + count

    missing = [
        layer_type
        for layer_type in dict.fromkeys(profile.layer_types)
        if by_type.get(layer_type, 0) == 0
    ]
    report = {
        "modules": modules,
        "outside_layers": outside,
        "per_layer": per_layer,
        "by_type": by_type,
        "missing_types": missing,
        "unwrapped_leaves": unwrapped,
    }
    if missing:
        example_layers = {
            layer_type: [
                index
                for index, value in enumerate(profile.layer_types[: profile.num_hidden_layers])
                if value == layer_type
            ][:3]
            for layer_type in missing
        }
        raise AdapterCoverageError(
            "no adapter would train these layer types: "
            + ", ".join(f"{name} (layers {indexes})" for name, indexes in example_layers.items())
            + ". Every earlier layer type is covered, so the run would train a partial adapter. "
            "Fix the wrap pattern in lora.py for this model before starting."
        )
    return report


def per_type_groups(model: Any, profile: ModelProfile, config: dict[str, Any]) -> tuple[list[dict], dict[str, float]]:
    """Optimiser parameter groups: one learning rate per block type.

    ``lr_conv``, ``lr_attention`` and ``lr_ffn`` fall back to ``lr``, so a config
    with one rate behaves exactly as before and a config with three rates is
    recorded in the result file.
    """

    def rate(key: str, fallback: float) -> float:
        value = config.get(key)
        if value is None or value == "":
            return fallback
        return float(value)

    base = rate("lr", 2e-4)
    rates = {
        "conv": rate("lr_conv", base),
        "attention": rate("lr_attention", base),
        "ffn": rate("lr_ffn", base),
        "other": base,
    }
    for name, value in rates.items():
        if value <= 0:
            raise ValueError(f"learning rate for {name} must be above zero, got {value}")

    buckets: dict[str, list[Any]] = {key: [] for key in rates}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        buckets[layer_group(name, profile)].append(param)

    groups = [
        {"params": buckets[key], "lr": rates[key], "name": f"lora_{key}"}
        for key in ("conv", "attention", "ffn", "other")
        if buckets[key]
    ]
    empty = [key for key in ("conv", "attention", "ffn") if not buckets[key]]
    if empty:
        raise AdapterCoverageError(
            "no trainable parameters in these block groups: "
            + ", ".join(empty)
            + ". The adapter path did not reach them."
        )
    return groups, {key: value for key, value in rates.items() if key != "other"}
