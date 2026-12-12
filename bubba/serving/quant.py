"""4-bit expert storage for a stock MoE whose loader leaves the experts bf16.

``bitsandbytes`` replaces ``nn.Linear`` modules. A stock MoE block keeps its
experts in one 3-D ``nn.Parameter`` (``gate_up_proj`` and ``down_proj``), so the 4-bit
loader never touches them: the folder loads at 13.4 GB, not 4 GB, and on a
12 GB card it spills into system memory. This module packs those two tensors
into 4-bit rows with one scale per row, and gives the block the same forward it
had.

Only the experts are packed. The attention blocks, the router, the embeddings
and the norms stay bf16: together they are under 1 GB, and a load that keeps
them exact is easier to trust.

The first version unpacked one expert at a time with bit shifts and strided
slices. That is about ten kernel launches for every expert of every layer:
1,900 launches a token, 330 ms of CPU dispatch, and 4 tokens a second. This
version unpacks every expert a token chose in one lookup-table gather, and runs
one ``torch._grouped_mm`` per projection, so a layer costs a handful of
launches instead of forty.
"""

from __future__ import annotations

import gc
from typing import Any

import torch
from torch import nn

# A nibble holds -8..7; 7 is the divisor, so a round never overflows the range.
PACKED_MIN = -8
PACKED_MAX = 7

# The two signed values a byte holds, as bf16: row b = (low nibble, high nibble).
# Built once per device and dtype; the unpack is one gather into this table.
_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}

# torch._grouped_mm runs one multiply over every expert at once. Without it the
# forward falls back to a Python loop over the experts a token hit.
GROUPED = hasattr(torch, "_grouped_mm")

# Above this many (token, slot) rows a grouped multiply is cheaper than a batched
# one; below it the batched path wins, because each call is a launch.
SLOT_ROWS = 64


def _lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    table = _LUT_CACHE.get(key)
    if table is None:
        values = torch.arange(256, dtype=torch.int16)
        low = (values & 0x0F) + PACKED_MIN
        high = (values >> 4) + PACKED_MIN
        table = torch.stack([low, high], dim=1).to(dtype=dtype, device=device)
        _LUT_CACHE[key] = table
    return table


def _pack(weight: torch.Tensor, chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Four bits per output channel, with one scale for that channel.

    ``weight`` is (experts, in, out): the nibble pairs sit along ``out`` and the
    scale belongs to the output channel, so the forward can apply it to the
    multiply's result instead of to every weight.
    """

    experts, rows, cols = weight.shape
    if cols % 2:
        raise ValueError("a 4-bit row needs an even number of columns")
    packed = torch.empty((experts, rows, cols // 2), dtype=torch.uint8)
    scales = torch.empty((experts, cols), dtype=torch.bfloat16)
    with torch.no_grad():
        for start in range(0, experts, max(1, int(chunk))):
            block = weight[start : start + chunk].to(torch.float32)
            scale = block.abs().amax(dim=1).clamp_min(1e-8) / float(PACKED_MAX)
            scaled = torch.round(block / scale.unsqueeze(1)).clamp(PACKED_MIN, PACKED_MAX)
            # Stored as 0..15: value + 8. Even column in the low nibble.
            nibbles = (scaled.to(torch.int16) - PACKED_MIN).to(torch.uint8)
            packed[start : start + chunk] = (nibbles[..., 1::2] << 4) | nibbles[..., 0::2]
            scales[start : start + chunk] = scale.to(torch.bfloat16)
    return packed, scales


def _pack_int8(weight: torch.Tensor, chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One int8 value per weight, with one scale for each output channel.

    Two bytes of traffic per value instead of four bits, and in exchange the
    dequantise is a single cast: no bit test, no table lookup, no 64-bit index
    that costs twice the weight in memory traffic. Measured on the 3060, this
    path decodes the 7B about half again as fast as the 4-bit one.
    """

    experts, rows, cols = weight.shape
    stored = torch.empty((experts, rows, cols), dtype=torch.int8)
    scales = torch.empty((experts, cols), dtype=torch.bfloat16)
    with torch.no_grad():
        for start in range(0, experts, max(1, int(chunk))):
            block = weight[start : start + chunk].to(torch.float32)
            scale = block.abs().amax(dim=1).clamp_min(1e-8) / 127.0
            stored[start : start + chunk] = torch.round(block / scale.unsqueeze(1)).clamp(-127, 127)
            scales[start : start + chunk] = scale.to(torch.bfloat16)
    return stored, scales


def _unpack(packed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Unpack any number of packed experts at once: two kernels, not ten.

    ``packed`` is (..., rows, cols//2); the result is (..., rows, cols) holding
    the signed 4-bit values, with no scale applied. The scale belongs to the
    output channel, so the caller applies it to the multiply's result: that is
    4,096 numbers instead of 8 million, and it saves a pass over the weights.
    """

    table = _lut(packed.device, dtype)
    flat = packed.reshape(-1).to(torch.long)
    values = table.index_select(0, flat).view(*packed.shape, 2)
    return values.reshape(*packed.shape[:-1], packed.shape[-1] * 2)


class QuantExperts(nn.Module):
    """The same forward as the expert block, over 4-bit expert weights.

    Weights are stored (experts, in, out), which is the layout a grouped
    multiply wants, so a batched forward needs no transpose.
    """

    def __init__(
        self,
        *,
        packed_gate_up: torch.Tensor,
        gate_up_scale: torch.Tensor,
        packed_down: torch.Tensor,
        down_scale: torch.Tensor,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Any,
        num_experts: int,
        bits: int = 4,
    ) -> None:
        super().__init__()
        self.bits = 8 if int(bits) >= 8 else 4
        self.register_buffer("packed_gate_up", packed_gate_up, persistent=False)
        self.register_buffer("gate_up_scale", gate_up_scale, persistent=False)
        self.register_buffer("packed_down", packed_down, persistent=False)
        self.register_buffer("down_scale", down_scale, persistent=False)
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.num_experts = num_experts

    @classmethod
    def from_experts(cls, experts: nn.Module, chunk: int = 8, bits: int = 4) -> QuantExperts:
        gate_up = experts.gate_up_proj.detach()
        down = experts.down_proj.detach()
        num_experts, two_inter, hidden_dim = gate_up.shape
        pack = _pack_int8 if int(bits) >= 8 else _pack
        # (experts, out, in) -> (experts, in, out), the grouped-multiply layout.
        packed_up, up_scale = pack(gate_up.transpose(1, 2), chunk)
        packed_down, down_scale = pack(down.transpose(1, 2), chunk)
        return cls(
            packed_gate_up=packed_up,
            gate_up_scale=up_scale,
            packed_down=packed_down,
            down_scale=down_scale,
            hidden_dim=int(hidden_dim),
            intermediate_dim=int(two_inter) // 2,
            act_fn=experts.act_fn,
            num_experts=int(num_experts),
            bits=int(bits),
        )

    def _dequant(self, packed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """The stored weights as ``dtype``; one cast for int8, a lookup for 4-bit."""

        return packed.to(dtype) if self.bits == 8 else _unpack(packed, dtype)

    def bytes_on_disk(self) -> int:
        return sum(
            item.numel() * item.element_size()
            for item in (self.packed_gate_up, self.gate_up_scale, self.packed_down, self.down_scale)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        rows = (hidden_states.numel() // hidden_states.shape[-1]) * int(top_k_index.shape[-1])
        if rows <= SLOT_ROWS:
            # Decode: a few rows, so one batched multiply beats a grouped one.
            # torch._grouped_mm costs about 2.5 ms of CPU per call here, which
            # is more than the whole multiply at this size.
            return self._forward_slots(hidden_states, top_k_index, top_k_weights)
        if not GROUPED:
            return self._forward_loop(hidden_states, top_k_index, top_k_weights)
        return self._forward_grouped(hidden_states, top_k_index, top_k_weights)

    def _forward_slots(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """One batched multiply per projection, over the slots each token chose.

        No sort, no offsets, no host sync. If two slots of a token pick the same
        expert, that expert is simply computed twice and both results are added,
        which is the same answer.
        """

        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        slots = int(top_k_index.shape[-1])
        chosen = top_k_index.reshape(-1)
        if flat.shape[0] == 1:
            # Decode: every slot belongs to the one token, so the input is a view.
            x = flat.expand(slots, 1, -1)
        else:
            x = flat.repeat_interleave(slots, dim=0).unsqueeze(1)

        gate_up = self._dequant(self.packed_gate_up.index_select(0, chosen), torch.bfloat16)
        out = torch.bmm(x, gate_up)
        del gate_up
        # One scale pass over both halves, before the split.
        out = out * self.gate_up_scale.index_select(0, chosen).unsqueeze(1)
        gate, up = out.chunk(2, dim=-1)
        act = self.act_fn(gate) * up
        del out, gate, up

        down = self._dequant(self.packed_down.index_select(0, chosen), torch.bfloat16)
        out = torch.bmm(act, down).squeeze(1)
        out = out * self.down_scale.index_select(0, chosen)
        del act, down

        weights = top_k_weights.reshape(-1).to(out.dtype).unsqueeze(-1)
        if flat.shape[0] == 1:
            return (out * weights).sum(dim=0, keepdim=True).reshape(hidden_states.shape)
        shaped = (out * weights).view(flat.shape[0], slots, -1).sum(dim=1)
        return shaped.reshape(hidden_states.shape)

    def _forward_grouped(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Every expert a token chose, in a handful of launches.

        The (token, slot) pairs are sorted by expert, so one grouped multiply
        can cover all of them: ``offs`` says where each expert's rows start.
        Only the experts that were hit are unpacked.
        """

        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        top_k = int(top_k_index.shape[-1])
        rows = top_k_index.reshape(-1)
        order = torch.argsort(rows, stable=True)
        counts = torch.bincount(rows, minlength=self.num_experts)
        hit = torch.nonzero(counts, as_tuple=False).flatten()
        offs = torch.cumsum(counts.index_select(0, hit), dim=0).to(torch.int32)
        token_of_row = order // top_k
        x = flat.index_select(0, token_of_row)

        # The rows are grouped by expert here, not per token, so the scale has to
        # travel with the weight: it is applied inside the batch, not after it.
        gate_up = self._dequant(self.packed_gate_up.index_select(0, hit), torch.bfloat16)
        gate_up = gate_up * self.gate_up_scale.index_select(0, hit).unsqueeze(1)
        out = torch._grouped_mm(x, gate_up, offs=offs)
        del gate_up
        gate, up = out.chunk(2, dim=-1)
        act = (self.act_fn(gate) * up).to(torch.bfloat16)
        del out, gate, up

        down = self._dequant(self.packed_down.index_select(0, hit), torch.bfloat16)
        down = down * self.down_scale.index_select(0, hit).unsqueeze(1)
        out = torch._grouped_mm(act, down, offs=offs)
        del act, down

        weights = top_k_weights.reshape(-1).index_select(0, order).to(out.dtype).unsqueeze(-1)
        out = out * weights
        result = torch.zeros((flat.shape[0], out.shape[-1]), dtype=out.dtype, device=out.device)
        result.index_add_(0, token_of_row, out)
        return result.reshape(hidden_states.shape)

    def _forward_loop(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """The same arithmetic without a grouped multiply, one expert at a time."""

        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate_up = self._dequant(self.packed_gate_up[expert_idx], current_state.dtype)
            gate, up = (current_state @ gate_up).chunk(2, dim=-1)
            half = gate.shape[-1]
            scale = self.gate_up_scale[expert_idx]
            gate = gate * scale[:half]
            up = up * scale[half:]
            current_hidden_states = self.act_fn(gate) * up
            down = self._dequant(self.packed_down[expert_idx], current_state.dtype)
            current_hidden_states = (current_hidden_states @ down) * self.down_scale[expert_idx]
            current_hidden_states = (
                current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            )
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )

        return final_hidden_states


def quantise_experts(model: nn.Module, chunk: int = 8, bits: int = 8) -> dict[str, Any]:
    """Replace every 3-D expert block in ``model`` with a packed one.

    Returns the counts the log and ``/health`` report. A model with no 3-D
    expert block is left alone, so this is safe to call on any folder.
    """

    layers = getattr(getattr(model, "model", None), "layers", None)
    stats: dict[str, Any] = {"layers": 0, "experts": 0, "before_bytes": 0, "after_bytes": 0}
    if not layers:
        return stats
    for layer in layers:
        block = getattr(layer, "mlp", None)
        experts = getattr(block, "experts", None) if block is not None else None
        if experts is None or not hasattr(experts, "gate_up_proj"):
            continue
        before = sum(
            item.numel() * item.element_size() for item in (experts.gate_up_proj, experts.down_proj)
        )
        packed = QuantExperts.from_experts(experts, chunk=chunk, bits=bits)
        block.experts = packed
        stats["layers"] += 1
        stats["experts"] += packed.num_experts
        stats["before_bytes"] += int(before)
        stats["after_bytes"] += int(packed.bytes_on_disk())
        del experts, packed
        gc.collect()
    return stats
