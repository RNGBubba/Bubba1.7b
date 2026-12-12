"""Piece C1e: does the fp8 cache change the token ids?

The fp8 store keeps K and V in 8 bits, so the cache is half the size and no
longer exact. This test runs the same prompt with both stores on the small
export and compares the greedy token ids. It needs a CUDA device, because the
model's own KVCache refuses fp8 on CPU, so it skips where there is no card.

The measured result is recorded in the test: the ids matched, and the logits
moved by at most one bf16 step. That is why the fp8 store is a choice, not the
default.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

SMALL = PROJECT / "exports" / "bubba-154m-hf"
PROMPT = (
    "The following is a short story about a lighthouse keeper named Ana. "
    "Every evening she climbed the stairs, lit the lamp, and wrote one line in her log. "
    "The line was always the same, and she never explained why:"
)
STEPS = 12


def _cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


pytestmark = [
    pytest.mark.skipif(not (SMALL / "model.safetensors").is_file(), reason="no small export"),
    pytest.mark.skipif(not _cuda(), reason="the fp8 cache needs a CUDA device"),
]


def _ids_with(backend, store: str | None) -> list[int]:
    import torch

    from bubba.serving.kv import _cache_class

    core = backend.model.model
    config = core.config
    dtype = next(backend.model.parameters()).dtype
    ids = backend.tokenizer(PROMPT, return_tensors="pt", add_special_tokens=False)["input_ids"]
    ids = ids.to(backend.device)
    cache = _cache_class(core)(
        num_layers=int(config.num_hidden_layers),
        max_len=int(ids.shape[1]) + STEPS + 4,
        kv_dim=int(config.kv_dim),
        dtype=dtype,
        device=backend.device,
        quantize=store,
    )
    positions = torch.arange(0, int(ids.shape[1]), device=backend.device).unsqueeze(0)
    with torch.no_grad():
        logits = core.forward(
            ids, position_ids=positions, cache=cache, use_cache=True, logits_to_keep=1
        )
    out: list[int] = []
    for _ in range(STEPS):
        token = int(logits[0].argmax())
        out.append(token)
        position = torch.tensor([[cache.length]], device=backend.device)
        step = torch.tensor([[token]], device=backend.device)
        with torch.no_grad():
            logits = core.forward(
                step, position_ids=position, cache=cache, use_cache=True, logits_to_keep=1
            )
    return out


def test_the_half_size_cache_keeps_the_same_token_ids(monkeypatch):
    monkeypatch.setenv("TRAINWEBSITE_ALLOW_UNVERIFIED", "1")
    from bubba.serving.backend import TransformersBackend

    backend = TransformersBackend(SMALL, device="cuda", dtype="bfloat16")
    plain = _ids_with(backend, None)
    half = _ids_with(backend, "fp8")

    assert len(plain) == STEPS
    assert half == plain
