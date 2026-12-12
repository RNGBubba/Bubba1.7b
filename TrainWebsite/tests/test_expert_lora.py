"""Expert LoRA: a routed-expert block with 3-D tensors gets its own adapters."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

TRAINWEBSITE = Path(__file__).resolve().parents[1]
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from trainer import export as export_mod  # noqa: E402
from trainer import lora as lora_mod  # noqa: E402


class _Experts(nn.Module):
    """The shape a stock MoE uses: experts stay one 3-D parameter each."""

    def __init__(self, experts: int = 8, hidden: int = 32, inter: int = 16) -> None:
        super().__init__()
        self.num_experts = experts
        self.gate_up_proj = nn.Parameter(torch.randn(experts, 2 * inter, hidden) * 0.05)
        self.down_proj = nn.Parameter(torch.randn(experts, hidden, inter) * 0.05)
        self.act_fn = nn.SiLU()

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        for expert in range(self.num_experts):
            mask = top_k_index == expert
            if not bool(mask.any()):
                continue
            tokens = mask.any(dim=-1).nonzero().flatten()
            states = hidden_states[tokens]
            gate_up = nn.functional.linear(states, self.gate_up_proj[expert])
            gate, up = gate_up.chunk(2, dim=-1)
            value = nn.functional.linear(self.act_fn(gate) * up, self.down_proj[expert])
            weight = top_k_weights[tokens][mask[tokens]].mean(dim=-1, keepdim=True)
            out.index_add_(0, tokens, value * weight)
        return out


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.experts = _Experts()
        self.gate = nn.Linear(32, 8, bias=False)
        self.proj = nn.Linear(32, 32, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.gate(hidden_states), dim=-1)
        top_value, top_index = torch.topk(probs, 2, dim=-1)
        top_value = top_value / top_value.sum(dim=-1, keepdim=True)
        return self.proj(hidden_states) + self.experts(hidden_states, top_index, top_value)


def _model() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(_Block(), _Block())


def test_inject_lora_adapts_the_experts_not_only_the_linears() -> None:
    model = _model()
    info = lora_mod.inject_lora(model, r=4, alpha=8, expert_r=2, expert_alpha=4)
    assert info["modules"] == 4  # two Linears per block
    assert info["expert_modules"] == 2
    assert info["expert_parameters"] > 0
    assert info["expert_parameters"] + info["attention_parameters"] == info["parameters"]
    assert info["expert_names"] == ["0.experts", "1.experts"]


def test_the_expert_adapters_get_gradients_and_the_b_matrices_grow() -> None:
    model = _model()
    lora_mod.inject_lora(model, r=4, alpha=8, expert_r=2, expert_alpha=4)
    x = torch.randn(6, 32)
    model(x).pow(2).mean().backward()
    expert = lora_mod.expert_modules(model)[0][1]
    # A starts random, so only B carries the first gradient; both must be finite.
    assert float(expert.lora_B_down.grad.norm()) > 0
    assert float(expert.lora_B_gate_up.grad.norm()) > 0
    assert float(expert.lora_A_down.grad.norm()) == 0
    before = float(expert.lora_B_down.detach().norm())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        model(x).pow(2).mean().backward()
        opt.step()
    assert float(expert.lora_B_down.detach().norm()) > before


def test_int8_storage_keeps_the_expert_weights_close_and_frees_the_float_copy() -> None:
    model = _model()
    reference = model[0].experts.gate_up_proj.detach().clone()
    lora_mod.inject_lora(model, r=4, alpha=8, expert_r=2, expert_alpha=4, expert_int8=True)
    base = lora_mod.expert_modules(model)[0][1].base
    assert getattr(base, "gate_up_proj", None) is None  # the bf16 parameter is gone
    restored = base.gate_up_proj_int8.to(torch.float32) * base.gate_up_proj_scale
    assert torch.allclose(restored, reference, atol=0.01)


def test_an_expert_adapter_round_trips_and_merges_into_the_three_d_weight(tmp_path) -> None:
    model = _model()
    lora_mod.inject_lora(model, r=4, alpha=8, expert_r=2, expert_alpha=4)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x = torch.randn(6, 32)
    for _ in range(2):
        opt.zero_grad()
        model(x).pow(2).mean().backward()
        opt.step()
    meta = lora_mod.save_adapter(model, tmp_path, base_model="smoke", step=2)
    assert meta["expert_modules"] == ["0.experts", "1.experts"]
    assert meta["expert_r"] == 2

    reloaded = _model()
    lora_mod.inject_lora(reloaded, r=4, alpha=8, expert_r=2, expert_alpha=4)
    lora_mod.load_adapter_into(reloaded, tmp_path)
    assert torch.equal(
        lora_mod.expert_modules(reloaded)[0][1].lora_B_down,
        lora_mod.expert_modules(model)[0][1].lora_B_down,
    )

    merged_meta, modules, scaling = export_mod.load_adapter(tmp_path)
    assert any("::down" in name for name in modules)
    before = reloaded[0].experts.base.down_proj.detach().clone()
    applied = export_mod.apply_adapter(
        reloaded, modules, scaling, merged_meta.get("expert_scaling")
    )
    assert applied == len(modules)
    moved = (reloaded[0].experts.base.down_proj.detach() - before).norm()
    assert float(moved) > 0


def test_load_adapter_rejects_an_expert_pair_with_the_wrong_rank(tmp_path) -> None:
    model = _model()
    lora_mod.inject_lora(model, r=4, alpha=8, expert_r=2, expert_alpha=4)
    meta = lora_mod.save_adapter(model, tmp_path, base_model="smoke", step=1)
    meta["expert_r"] = 5
    (tmp_path / "adapter.json").write_text(__import__("json").dumps(meta), encoding="utf-8")
    with pytest.raises(export_mod.ExportError, match="rank mismatch"):
        export_mod.load_adapter(tmp_path)


def test_a_sharded_base_counts_as_a_base_folder(tmp_path) -> None:
    folder = tmp_path / "base"
    folder.mkdir()
    (folder / "model-00001-of-00002.safetensors").write_bytes(b"shard-one")
    (folder / "model-00002-of-00002.safetensors").write_bytes(b"shard-two")
    (folder / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    assert export_mod.base_weights_hash(folder)
    with pytest.raises(export_mod.ExportError):
        export_mod.base_weights_hash(tmp_path / "empty")
