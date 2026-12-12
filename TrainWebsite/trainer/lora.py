"""Hand-rolled LoRA for the Bubba exports.

No PEFT, no Unsloth. Each targeted ``nn.Linear`` (including bitsandbytes
``Linear4bit``) is wrapped in a module that keeps the frozen base and adds a
rank-r update. The update starts at zero, so an untrained adapter is exactly
the base model.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

try:  # the trainer is run as a script, the tests import it as a package
    from . import expert_kernel as expert_kernel_mod
except ImportError:
    import expert_kernel as expert_kernel_mod
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn


class LoRALinear(nn.Module):
    """Frozen base projection plus a trainable low-rank delta."""

    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()
        device = base.weight.device
        # The adapter keeps the base model's dtype. Forcing fp32 here cost two
        # casts per call and bought nothing at 12 GB: bf16 has the range the
        # residual stream already uses.
        adapter_dtype = base.weight.dtype
        if adapter_dtype not in {torch.float16, torch.bfloat16, torch.float32}:
            adapter_dtype = torch.float32
        self.lora_A = nn.Parameter(
            torch.empty(self.r, base.in_features, dtype=adapter_dtype, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, self.r, dtype=adapter_dtype, device=device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        dropped = self.dropout(x)
        # The low-rank path runs in the adapter's dtype, which is the base
        # model's, so no fp32 round trip happens per call.
        delta = F.linear(F.linear(dropped.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return out + (delta * self.scaling).to(out.dtype)


class _Int8Linear(torch.autograd.Function):
    """A frozen int8 weight times a trainable input, without keeping the float copy.

    A plain ``F.linear`` on a dequantised weight saves that bf16 weight for the
    backward pass, which is 2x the int8 size and, for a 16-layer MoE with 64
    experts, 13 GB of saved tensors. This keeps the int8 slice and the scale and
    rebuilds the float weight in backward instead.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight_q: torch.Tensor, scale: torch.Tensor):
        weight = weight_q.to(x.dtype) * scale.to(x.dtype)
        ctx.save_for_backward(x, weight_q, scale)
        return nn.functional.linear(x, weight)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight_q, scale = ctx.saved_tensors
        weight = weight_q.to(grad_output.dtype) * scale.to(grad_output.dtype)
        return nn.functional.linear(grad_output, weight.t()), None, None


class ExpertLoRA(nn.Module):
    """Low-rank adapters on a routed-expert block whose experts are 3-D tensors.

    This MoE checkpoint keeps the experts as one parameter ``gate_up_proj`` of
    shape ``(experts, 2*inter, hidden)`` and
    one ``down_proj`` of shape ``(experts, hidden, inter)``. There is no
    ``nn.Linear`` to wrap, so the adapter lives here and mirrors the block's own
    forward loop, adding one rank-r update per expert.

    ``int8=True`` stores the frozen expert tensors as int8 with one scale per
    expert and dequantises the experts a token actually uses. That is what lets
    a 7B-total MoE fit a 12 GB card.
    """

    def __init__(
        self,
        base: nn.Module,
        r: int,
        alpha: int,
        dropout: float,
        int8: bool = False,
        skip_gate_up: bool = False,
        skip_down: bool = False,
    ) -> None:
        super().__init__()
        if r < 0:
            raise ValueError("expert LoRA rank must be zero or positive")
        self.base = base
        gate_up = base.gate_up_proj
        down = base.down_proj
        self.num_experts = int(gate_up.shape[0])
        self.out_gate_up = int(gate_up.shape[1])
        self.hidden = int(gate_up.shape[2])
        self.inter = int(down.shape[2])
        self.r = int(r)
        self.alpha = int(alpha)
        # r = 0 is the attention-only arm: the block still stores its experts as
        # int8, because the bf16 experts do not fit, but it carries no adapter.
        self.scaling = float(alpha) / float(r) if r > 0 else 1.0
        self.dropout = nn.Dropout(float(dropout)) if dropout and dropout > 0 else nn.Identity()
        device = gate_up.device
        self._compute_dtype = gate_up.dtype
        # Same rule as the attention adapter: the low-rank math follows the
        # block's dtype instead of forcing fp32 casts on every expert call.
        adapter_dtype = gate_up.dtype
        if adapter_dtype not in {torch.float16, torch.bfloat16, torch.float32}:
            adapter_dtype = torch.float32
        self.adapts_gate_up = not skip_gate_up and self.r > 0
        self.adapts_down = not skip_down and self.r > 0
        if self.adapts_gate_up:
            self.lora_A_gate_up = nn.Parameter(
                torch.empty(
                    self.num_experts, self.r, self.hidden, dtype=adapter_dtype, device=device
                )
            )
            self.lora_B_gate_up = nn.Parameter(
                torch.zeros(
                    self.num_experts, self.out_gate_up, self.r, dtype=adapter_dtype, device=device
                )
            )
            nn.init.kaiming_uniform_(self.lora_A_gate_up, a=math.sqrt(5))
        if self.adapts_down:
            self.lora_A_down = nn.Parameter(
                torch.empty(
                    self.num_experts, self.r, self.inter, dtype=adapter_dtype, device=device
                )
            )
            self.lora_B_down = nn.Parameter(
                torch.zeros(
                    self.num_experts, self.hidden, self.r, dtype=adapter_dtype, device=device
                )
            )
            nn.init.kaiming_uniform_(self.lora_A_down, a=math.sqrt(5))
        self.int8 = False
        # Set by inject_lora: run the batched grouped multiply instead of this
        # Python loop. Off means the loop above, which is the reference path.
        self.use_kernel = False
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        if int8:
            self.store_int8()

    # ---------------------------------------------------------------- storage
    def store_int8(self) -> dict[str, float]:
        """Replace the frozen expert tensors with int8 plus one scale per expert."""

        stats: dict[str, float] = {}
        with torch.no_grad():
            for name in ("gate_up_proj", "down_proj"):
                weight = getattr(self.base, name, None)
                if weight is None:
                    continue
                # Quantise on the card, one expert at a time. An fp32 copy of the
                # whole expert block on the host is 27 GB of commit charge and
                # fails to allocate on a machine with a 45 GB limit.
                device = weight.device
                experts = int(weight.shape[0])
                scales = torch.empty((experts, 1, 1), dtype=torch.float32)
                quantised = torch.empty(weight.shape, dtype=torch.int8, device=device)
                for expert in range(experts):
                    slice_ = weight[expert].detach()
                    scale = slice_.float().abs().amax().clamp_min(1e-8) / 127.0
                    scales[expert] = scale
                    quantised[expert] = (
                        torch.round(slice_.float() / scale).clamp_(-127, 127).to(torch.int8)
                    )
                stats[name] = float(quantised.numel() + scales.numel() * 4)
                delattr(self.base, name)
                self.base.register_buffer(f"{name}_int8", quantised, persistent=False)
                self.base.register_buffer(
                    f"{name}_scale", scales.to(device=device, dtype=weight.dtype), persistent=False
                )
                del weight
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        self.int8 = True
        return stats

    def _weight(self, name: str, expert: int) -> torch.Tensor:
        stored = getattr(self.base, f"{name}_int8", None)
        if stored is None:
            return getattr(self.base, name)[expert]
        scale = getattr(self.base, f"{name}_scale")[expert]
        dtype = self._compute_dtype
        return stored[expert].to(dtype) * scale.to(dtype)

    def _linear(self, x: torch.Tensor, name: str, expert: int) -> torch.Tensor:
        """``x @ w.T`` for a frozen expert; int8 weights stay int8 in the graph."""

        stored = getattr(self.base, f"{name}_int8", None)
        if stored is None:
            return nn.functional.linear(x, getattr(self.base, name)[expert])
        scale = getattr(self.base, f"{name}_scale")[expert]
        return _Int8Linear.apply(x, stored[expert], scale)

    # ---------------------------------------------------------------- forward
    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        if self.use_kernel:
            return expert_kernel_mod.expert_forward(self, hidden_states, top_k_index, top_k_weights)
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            with expert_kernel_mod.mark("sort"):
                expert_mask = nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
                expert_mask = expert_mask.permute(2, 1, 0)
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        act_fn = getattr(self.base, "act_fn", None)
        for expert_idx_tensor in expert_hit:
            expert_idx = int(expert_idx_tensor[0])
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            with expert_kernel_mod.mark("gate_up"):
                gate_up = self._linear(current_state, "gate_up_proj", expert_idx)
            if self.adapts_gate_up:
                with expert_kernel_mod.mark("lora_gate_up"):
                    dropped = self.dropout(current_state)
                    delta = nn.functional.linear(
                        nn.functional.linear(
                            dropped.to(self.lora_A_gate_up.dtype), self.lora_A_gate_up[expert_idx]
                        ),
                        self.lora_B_gate_up[expert_idx],
                    )
                    gate_up = gate_up + (delta * self.scaling).to(gate_up.dtype)
            with expert_kernel_mod.mark("activation"):
                gate, up = gate_up.chunk(2, dim=-1)
                current_state = (act_fn(gate) if act_fn is not None else gate) * up
            if self.adapts_down:
                with expert_kernel_mod.mark("lora_down"):
                    dropped = self.dropout(current_state)
                    delta = nn.functional.linear(
                        nn.functional.linear(
                            dropped.to(self.lora_A_down.dtype), self.lora_A_down[expert_idx]
                        ),
                        self.lora_B_down[expert_idx],
                    )
                    delta = (delta * self.scaling).to(current_state.dtype)
            else:
                delta = None
            with expert_kernel_mod.mark("down"):
                out = self._linear(current_state, "down_proj", expert_idx)
            if delta is not None:
                out = out + delta
            out = out * top_k_weights[token_idx, top_k_pos, None]
            with expert_kernel_mod.mark("scatter"):
                final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
        return final_hidden_states.reshape(hidden_states.shape)

    def adapter_pairs(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """``{"gate_up": (A, B), "down": (A, B)}`` for saving and merging."""

        pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.adapts_gate_up:
            pairs["gate_up"] = (self.lora_A_gate_up, self.lora_B_gate_up)
        if self.adapts_down:
            pairs["down"] = (self.lora_A_down, self.lora_B_down)
        return pairs


def expert_modules(model: nn.Module) -> list[tuple[str, ExpertLoRA]]:
    return [
        (name, module) for name, module in model.named_modules() if isinstance(module, ExpertLoRA)
    ]


def _is_expert_block(module: nn.Module) -> bool:
    gate_up = getattr(module, "gate_up_proj", None)
    down = getattr(module, "down_proj", None)
    return (
        isinstance(gate_up, torch.Tensor)
        and isinstance(down, torch.Tensor)
        and gate_up.dim() == 3
        and down.dim() == 3
    )


def _parent(model: nn.Module, name: str) -> tuple[nn.Module, str]:
    parent_name, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    return parent, leaf


def inject_lora(
    model: nn.Module,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    skip: tuple[str, ...] = ("lm_head",),
    expert_r: int | None = None,
    expert_alpha: int | None = None,
    expert_int8: bool = False,
    expert_kernel: bool = False,
) -> dict[str, Any]:
    """Wrap every ``nn.Linear`` leaf except the tied top-level LM head.

    The export's LM head is the embedding matrix, so ``lm_head`` normally does
    not exist as a Linear. The diffusion refiner's own ``lm_head`` Linear is
    intentionally adapted.
    """

    targets: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if not name or not isinstance(module, nn.Linear):
            continue
        if isinstance(module, LoRALinear) or name in skip:
            continue
        targets.append((name, module))

    for name, module in targets:
        parent, leaf = _parent(model, name)
        setattr(parent, leaf, LoRALinear(module, r, alpha, dropout))

    # A routed-expert block is not an nn.Linear, so it needs its own adapter.
    expert_targets: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if not name or isinstance(module, ExpertLoRA):
            continue
        if _is_expert_block(module):
            expert_targets.append((name, module))
    expert_rank = int(expert_r if expert_r is not None else r)
    expert_alpha_value = int(expert_alpha if expert_alpha is not None else expert_rank * 2)
    # expert_r=0 is the attention-only arm: the block is wrapped only to store
    # its experts as int8, and carries no adapter. A missing key means the
    # block is left alone entirely, which is the old attention-only behaviour.
    if expert_r is not None:
        for name, module in expert_targets:
            parent, leaf = _parent(model, name)
            setattr(
                parent,
                leaf,
                ExpertLoRA(module, expert_rank, expert_alpha_value, dropout, int8=expert_int8),
            )
        wrapped = parent.get_submodule(leaf)
        if isinstance(wrapped, ExpertLoRA) and expert_kernel:
            wrapped.use_kernel = expert_kernel_mod.kernel_available()

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = []
    for _name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)
            trainable.extend([module.lora_A, module.lora_B])
        elif isinstance(module, ExpertLoRA):
            for _pair_name, (a, b) in module.adapter_pairs().items():
                a.requires_grad_(True)
                b.requires_grad_(True)
                trainable.extend([a, b])
    if not trainable:
        raise RuntimeError("no Linear modules were found to adapt")
    total = sum(parameter.numel() for parameter in trainable)
    expert_params = sum(
        a.numel() + b.numel()
        for _name, module in expert_modules(model)
        for a, b in module.adapter_pairs().values()
    )
    return {
        "modules": len(targets),
        "parameters": total,
        "r": int(r),
        "alpha": int(alpha),
        "scaling": float(alpha) / float(r),
        "dropout": float(dropout),
        "expert_modules": len(expert_targets),
        "expert_parameters": expert_params,
        "attention_parameters": total - expert_params,
        "expert_r": expert_rank if expert_targets else 0,
        "expert_names": [name for name, _module in expert_targets],
        "expert_int8": bool(expert_int8),
    }


def lora_modules(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    return [
        (name, module) for name, module in model.named_modules() if isinstance(module, LoRALinear)
    ]


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def lora_pairs(model: nn.Module) -> list[tuple[str, nn.Module, str]]:
    """Every saved pair: ``(name, module, suffix)``; suffix is empty for attention."""

    found: list[tuple[str, nn.Module, str]] = []
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            found.append((name, module, ""))
        elif isinstance(module, ExpertLoRA):
            for suffix in module.adapter_pairs():
                found.append((name, module, suffix))
    return found


_PAIR_ATTRS = {
    "": ("lora_A", "lora_B"),
    "gate_up": ("lora_A_gate_up", "lora_B_gate_up"),
    "down": ("lora_A_down", "lora_B_down"),
}


def split_pair_key(key: str) -> tuple[str, str]:
    """``model.layers.3.mlp.experts::down`` -> ``(name, "down")``."""

    if "::" in key:
        name, _, suffix = key.rpartition("::")
        return name, suffix
    return key, ""


def save_adapter(
    model: nn.Module,
    folder: str | Path,
    base_model: str,
    step: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``adapter.safetensors`` + ``adapter.json`` in the export contract."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    modules: list[str] = []
    for name, module in lora_modules(model):
        modules.append(name)
        tensors[f"A::{name}"] = module.lora_A.detach().cpu().contiguous()
        tensors[f"B::{name}"] = module.lora_B.detach().cpu().contiguous()
    for name, module in expert_modules(model):
        modules.append(name)
        for suffix, (a, b) in module.adapter_pairs().items():
            tensors[f"A::{name}::{suffix}"] = a.detach().cpu().contiguous()
            tensors[f"B::{name}::{suffix}"] = b.detach().cpu().contiguous()
    if not tensors:
        raise RuntimeError("adapter has no LoRA modules")
    save_file(tensors, str(folder / "adapter.safetensors"))
    first = lora_modules(model)[0][1] if lora_modules(model) else expert_modules(model)[0][1]
    meta: dict[str, Any] = {
        "format": "bubba-lora-v1",
        "r": first.r,
        "alpha": first.alpha,
        "scaling": first.scaling,
        "dropout": float(first.dropout.p) if isinstance(first.dropout, nn.Dropout) else 0.0,
        "base_model": str(base_model),
        "step": int(step),
        "modules": modules,
        "parameters": sum(t.numel() for t in tensors.values()),
    }
    experts = expert_modules(model)
    if experts:
        first_expert = experts[0][1]
        meta["expert_modules"] = [name for name, _module in experts]
        meta["expert_r"] = int(first_expert.r)
        meta["expert_alpha"] = int(first_expert.alpha)
        meta["expert_scaling"] = float(first_expert.scaling)
        meta["expert_int8"] = bool(first_expert.int8)
    if extra:
        meta.update(extra)
    (folder / "adapter.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_adapter_into(model: nn.Module, folder: str | Path) -> dict[str, Any]:
    """Load A/B tensors from a checkpoint into an already-injected model."""

    folder = Path(folder)
    meta = json.loads((folder / "adapter.json").read_text(encoding="utf-8"))
    tensors = load_file(str(folder / "adapter.safetensors"), device="cpu")
    wanted: dict[str, tuple[nn.Module, str]] = {
        name: (module, "") for name, module in lora_modules(model)
    }
    for name, module in expert_modules(model):
        for suffix in module.adapter_pairs():
            wanted[f"{name}::{suffix}"] = (module, suffix)
    loaded = 0
    missing: list[str] = []
    for key, value in tensors.items():
        if key.startswith("A::"):
            name, attr, suffix = key[3:], "A", ""
        elif key.startswith("B::"):
            name, attr, suffix = key[3:], "B", ""
        else:
            continue
        if "::" in name:
            name, _, suffix = name.rpartition("::")
        entry = wanted.get(f"{name}::{suffix}" if suffix else name)
        if entry is None:
            missing.append(name)
            continue
        module, _suffix = entry
        if suffix:
            attr_name = _PAIR_ATTRS[suffix][0 if attr == "A" else 1]
        else:
            attr_name = "lora_A" if attr == "A" else "lora_B"
        target = getattr(module, attr_name)
        if tuple(value.shape) != tuple(target.shape):
            raise RuntimeError(
                f"adapter shape mismatch for {name}.{attr}: {tuple(value.shape)} vs {tuple(target.shape)}"
            )
        with torch.no_grad():
            target.copy_(value.to(device=target.device, dtype=target.dtype))
        loaded += 1
    if missing:
        raise RuntimeError(f"adapter targets modules the model does not have: {missing[:5]}")
    if loaded == 0:
        raise RuntimeError("adapter.safetensors contained no usable A::/B:: tensors")
    return meta
