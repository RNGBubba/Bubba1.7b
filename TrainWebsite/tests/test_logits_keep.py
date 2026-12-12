"""Piece C1d: the answer asks for the last token's logits, not the whole prompt.

Two checks. A fake model proves the serving path passes ``num_logits_to_keep=1``
and that the single row is the same row the full tensor ends with. A real run on
the small ``bubba-154m-hf`` export proves the token ids are identical on the new
path and on the old one (full logits, then ``[:, -1, :]``).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

TRAINWEBSITE = Path(__file__).resolve().parent.parent
PROJECT = TRAINWEBSITE.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from bubba.serving.backend import _Session  # noqa: E402

SMALL = PROJECT / "exports" / "bubba-154m-hf"
PROMPT = "The quick brown fox jumps over the lazy dog. Count to five:"
STEPS = 6
VOCAB = 8


class _Out:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _FakeModel:
    """A model that honours ``num_logits_to_keep`` and records every call."""

    def __init__(self) -> None:
        self.calls: list[int | None] = []

    def __call__(self, input_ids, num_logits_to_keep=None, **kwargs) -> _Out:
        self.calls.append(num_logits_to_keep)
        seq = int(input_ids.shape[1])
        # Position p, vocabulary v -> p * 100 + v, so the rows differ.
        rows = torch.arange(seq, dtype=torch.float32).unsqueeze(1) * 100 + torch.arange(VOCAB)
        full = rows.unsqueeze(0)
        if num_logits_to_keep:
            return _Out(full[:, -int(num_logits_to_keep) :, :])
        return _Out(full)


def test_prefill_asks_for_one_position_only():
    model = _FakeModel()
    backend = SimpleNamespace(model=model, cache_support=None)
    ids = torch.tensor([[1, 2, 3, 4, 5]])

    logits = _Session(backend, ids, max_tokens=4).prefill()

    assert model.calls == [1]
    assert tuple(logits.shape) == (1, VOCAB)
    # The one row is the row the full tensor ends with.
    full = model(ids).logits
    assert torch.equal(logits, full[:, -1, :])


def test_the_cache_path_asks_for_one_position_too():
    """``CachedDecoder.prefill`` passes the same request to the core."""

    from bubba.serving.kv import CachedDecoder

    seen: list[int | None] = []

    class _Core:
        config = SimpleNamespace(num_hidden_layers=2, kv_dim=4)

        def forward(self, input_ids, position_ids=None, cache=None, use_cache=True, **kwargs):
            seen.append(kwargs.get("logits_to_keep"))
            cache.commit(int(input_ids.shape[1]))
            return torch.zeros(1, 1, VOCAB)

    class _Cache:
        length = 1

        def __init__(self, **kwargs) -> None:
            pass

        def commit(self, steps: int) -> None:
            self.length = steps

    decoder = CachedDecoder(
        _Core(),
        max_len=16,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        cache_class=lambda **kwargs: _Cache(**kwargs),
    )
    decoder.prefill(torch.tensor([[1, 2, 3]]), logits_to_keep=1)
    assert seen == [1]
    decoder.close()


def _old_token_ids(backend, ids: torch.Tensor, steps: int) -> list[int]:
    """The path before the change: full logits for the prompt, then the last row."""

    current = ids
    logits = backend.model(input_ids=current).logits[:, -1, :]
    out: list[int] = []
    for _ in range(steps):
        token = int(logits[0].argmax())
        out.append(token)
        current = torch.cat([current, torch.tensor([[token]])], dim=1)
        logits = backend.model(input_ids=current).logits[:, -1, :]
    return out


def _new_token_ids(backend, ids: torch.Tensor, steps: int) -> list[int]:
    """The path after the change: one row from the model, one per step."""

    session = _Session(backend, ids, max_tokens=steps)
    try:
        logits = session.prefill()
        out: list[int] = []
        for _ in range(steps):
            token = int(logits[0].argmax())
            out.append(token)
            logits = session.advance(token)
        return out
    finally:
        session.close()


@pytest.mark.skipif(not (SMALL / "model.safetensors").is_file(), reason="no small export")
def test_the_real_export_gives_the_same_token_ids(monkeypatch):
    monkeypatch.setenv("TRAINWEBSITE_ALLOW_UNVERIFIED", "1")
    from bubba.serving.backend import TransformersBackend

    backend = TransformersBackend(SMALL, device="cpu", dtype="bfloat16")
    ids = backend.tokenizer(PROMPT, return_tensors="pt", add_special_tokens=False)["input_ids"]
    assert int(ids.shape[1]) > 1

    old = _old_token_ids(backend, ids, STEPS)
    new = _new_token_ids(backend, ids, STEPS)

    assert new == old
    # Greedy on this fixed prompt: the same ids every run. The ids themselves
    # move when the export is fine-tuned (a merge writes this folder), so the
    # check is that the path is deterministic, not that it names one token.
    assert len(new) == STEPS
    assert all(0 <= token < backend.tokenizer.vocab_size for token in new)
    assert _new_token_ids(backend, ids, STEPS) == new
