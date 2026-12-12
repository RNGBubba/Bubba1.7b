"""One batched multiply over all experts, instead of a Python loop per expert.

The routed block in a stock MoE keeps every expert in one 3-D tensor. The trainer
used to walk the experts it hit one at a time: 64 Python iterations per layer,
each with its own launch and its own int8 dequant cast. This module does the same
maths with ``torch._grouped_mm``: the (token, slot) pairs are sorted by expert,
then one grouped multiply covers every expert at once, forward and backward.

Memory is why the int8 store stays. The experts in bf16 are 14.09 GB for 16
layers, which does not fit a 12 GB card, and ``_scaled_grouped_mm`` (int8 tensor
cores) needs compute capability 9.0, so it is not available on the 3060. Each
layer therefore dequantises its own expert slice to bf16 for the length of one
call — about 0.59 GB at a time — and the 6.4 GB int8 store is what is held
between steps.
"""

from __future__ import annotations

import atexit
import itertools
import os
from pathlib import Path
from typing import Any

import torch

# How often each expert is routed to, kept between steps.
#
# The sort already builds ``counts`` for every layer; this keeps that number
# instead of dropping it. The add happens on the card, so a step pays one
# elementwise add per layer and no synchronise. The one read to the CPU happens
# in ``take_expert_counts``, which the trainer calls every N steps, not every
# step.
_EXPERT_COUNTS: dict[str, torch.Tensor] = {}
_ROUTE_KEYS = itertools.count()


def _route_key(module: Any) -> str:
    """A stable name for one routed block, assigned on its first forward pass.

    Nothing names the block today, so the first sight of it takes the next
    number. The first forward pass runs the layers in order, so the keys are
    the same on every step of a run.
    """

    key = getattr(module, "bubba_route_key", None)
    if isinstance(key, str):
        return key
    key = f"route-{next(_ROUTE_KEYS)}"
    try:
        module.bubba_route_key = key
    except (AttributeError, TypeError):  # a scripted module may refuse it
        pass
    return key


def note_expert_counts(layer_name: str, counts: torch.Tensor) -> None:
    """Add one layer's per-expert counts to the step total. No sync, no copy."""

    value = counts.detach()
    entry = _EXPERT_COUNTS.get(layer_name)
    if entry is None or entry.numel() != value.numel():
        _EXPERT_COUNTS[layer_name] = value.to(dtype=torch.float32).clone()
        return
    entry.add_(value)


def take_expert_counts() -> list[float] | None:
    """The share of routed tokens per expert since the last call, or None.

    One read to the CPU per call, and the accumulator is cleared, so the next
    window starts from zero. The shares sum to 1.0 (bar rounding).
    """

    if not _EXPERT_COUNTS:
        return None
    total: torch.Tensor | None = None
    for value in _EXPERT_COUNTS.values():
        total = value.clone() if total is None else total + value
    _EXPERT_COUNTS.clear()
    if total is None or total.numel() == 0:
        return None
    summed = float(total.sum().item())
    if not summed > 0:
        return None
    share = (total / summed).tolist()
    return [round(float(item), 5) for item in share]


def expert_summary(counts: list[float] | None, near_zero: float = 0.002) -> dict[str, Any] | None:
    """Balance numbers a page can read: the busiest, the quietest, the spread.

    ``near_zero`` is a share below which an expert is called close to never: at
    64 experts an even share is 1/64 = 0.0156, so 0.002 is one eighth of that.
    """

    if not counts:
        return None
    values = [float(item) for item in counts]
    if not values:
        return None
    even = 1.0 / len(values)
    busiest = max(values)
    return {
        "experts": len(values),
        "even_share": round(even, 5),
        "max_share": round(busiest, 5),
        "max_ratio": round(busiest / even, 3) if even else None,
        "near_zero": sum(1 for item in values if item < near_zero),
        "zero": sum(1 for item in values if item <= 0),
        "counts": values,
    }


def kernel_available() -> bool:
    """True when this torch build has the grouped multiply and a CUDA card."""

    return bool(torch.cuda.is_available() and hasattr(torch, "_grouped_mm"))


def _dequant(name: str, base: Any) -> torch.Tensor:
    """The frozen expert weights as bf16, laid out (experts, in, out) for grouped_mm."""

    stored = getattr(base, f"{name}_int8", None)
    if stored is None:
        return getattr(base, name).transpose(1, 2).contiguous()
    scales = getattr(base, f"{name}_scale")
    # The int8 store is (experts, out, in); grouped_mm wants (experts, in, out).
    return (stored.to(torch.bfloat16) * scales.to(torch.bfloat16)).transpose(1, 2).contiguous()


def _grouped_lora(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    """``x @ A[e].T @ B[e].T`` for every expert. A is (E, r, in), B is (E, out, r)."""

    low = torch._grouped_mm(x, a.transpose(1, 2).contiguous(), offs=offs)
    return torch._grouped_mm(low, b.transpose(1, 2).contiguous(), offs=offs)


def expert_forward(
    module: Any,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """The whole routed block for one layer, in a handful of grouped multiplies."""

    experts = int(module.num_experts)
    top_k = int(top_k_index.shape[-1])
    flat_tokens, hidden = hidden_states.reshape(-1, hidden_states.shape[-1]).shape
    rows = top_k_index.reshape(-1)

    with mark("sort"):
        order = torch.argsort(rows, stable=True)
        sorted_experts = rows[order]
        counts = torch.bincount(sorted_experts, minlength=experts)[:experts]
        # Kept for the load report: this is the only place the trainer knows
        # which expert each token went to.
        note_expert_counts(_route_key(module), counts)
        offs = torch.cumsum(counts, dim=0).to(torch.int32)
        token_of_row = order // top_k
        x = hidden_states.reshape(-1, hidden).index_select(0, token_of_row).to(torch.bfloat16)

    with mark("gate_up"):
        gate_up = _dequant("gate_up_proj", module.base)
        gate_up_out = torch._grouped_mm(x, gate_up, offs=offs)
        del gate_up

    if module.adapts_gate_up:
        with mark("lora_gate_up"):
            delta = _grouped_lora(
                x,
                module.lora_A_gate_up.to(torch.bfloat16),
                module.lora_B_gate_up.to(torch.bfloat16),
                offs,
            )
            gate_up_out = gate_up_out + (delta * module.scaling).to(gate_up_out.dtype)
    del x

    with mark("activation"):
        gate, up = gate_up_out.chunk(2, dim=-1)
        act_fn = getattr(module.base, "act_fn", None)
        rows_out = (act_fn(gate) if act_fn is not None else gate) * up
        rows_out = rows_out.to(torch.bfloat16)
        del gate_up_out, gate, up

    with mark("down"):
        down = _dequant("down_proj", module.base)
        out = torch._grouped_mm(rows_out, down, offs=offs)
        del down

    if module.adapts_down:
        with mark("lora_down"):
            delta = _grouped_lora(
                rows_out,
                module.lora_A_down.to(torch.bfloat16),
                module.lora_B_down.to(torch.bfloat16),
                offs,
            )
            out = out + (delta * module.scaling).to(out.dtype)
    del rows_out

    with mark("scatter"):
        weights = top_k_weights.reshape(-1).index_select(0, order).to(out.dtype).unsqueeze(-1)
        out = out * weights
        shaped = torch.zeros((flat_tokens, out.shape[-1]), dtype=out.dtype, device=out.device)
        shaped = shaped.index_add(0, token_of_row, out)
    return shaped.reshape(hidden_states.shape)


# ------------------------------------------------------------------- the split
# CUDA-event totals per section, printed when BUBBA_SPLIT=1. The router lives in
# the checkpoint's own block, so this file measures only what it owns.
SPLIT: dict[str, float] = {}
_PENDING: list[tuple[str, Any, Any]] = []
_SPLIT_ON = os.environ.get("BUBBA_SPLIT") == "1"


class mark:
    """Time one section with CUDA events when BUBBA_SPLIT=1."""

    __slots__ = ("name", "begin", "end")

    def __init__(self, name: str) -> None:
        self.name = name
        self.begin = None
        self.end = None

    def __enter__(self) -> mark:
        if _SPLIT_ON:
            self.begin = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)
            self.begin.record()
        return self

    def __exit__(self, *args: object) -> None:
        if not _SPLIT_ON or self.begin is None or self.end is None:
            return
        # No sync here: one synchronise at the end costs far less than one per
        # section per layer, and the events stay in stream order.
        self.end.record()
        _PENDING.append((self.name, self.begin, self.end))


@atexit.register
def _print_split_at_exit() -> None:
    if _SPLIT_ON and _PENDING:
        report_split()


def report_split(path: str | None = None) -> dict[str, float]:
    """Print and return the section totals gathered so far."""

    if _PENDING:
        torch.cuda.synchronize()
        for name, begin, end in _PENDING:
            SPLIT[name] = SPLIT.get(name, 0.0) + begin.elapsed_time(end) / 1000.0
        _PENDING.clear()
    total = sum(SPLIT.values())
    lines = [f"{name:>14}: {seconds:8.3f} s" for name, seconds in sorted(SPLIT.items())]
    lines.append(f"{'total':>14}: {total:8.3f} s")
    text = "\n".join(lines)
    print(text, flush=True)
    if path:
        Path(path).write_text(text + "\n", encoding="utf-8")
    return dict(SPLIT)
