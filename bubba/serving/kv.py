"""A per-request KV cache for the served model, used only where it is exact.

The export carries its own model code. That code decides whether chunked
decoding is allowed: some sidecars read the whole chunk, so a cache would change
their output. This module asks the model, refuses with a reason when the answer
is no, and otherwise hands out one cache for one request. Nothing here allocates
a cache at import time, and nothing here keeps a cache after ``close()``.
"""

from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass
from typing import Any

# The core forward parameter that takes a cache. Its presence is the fastest
# honest proof that this model code supports a cache at all.
_CACHE_PARAMETER = "cache"


@dataclass(frozen=True)
class CacheSupport:
    """Whether this model can decode with a cache, and why."""

    supported: bool
    reason: str


def _core_of(model: Any) -> Any:
    """The inner ``BubbaModel``; a bare core is returned unchanged."""

    return getattr(model, "model", model)


def cache_support(model: Any) -> CacheSupport:
    """Say whether a cache is exact for this model, without touching the weights.

    A refusal is information, not a failure: the caller keeps the full-prefix
    loop, which always matches the model's own output.
    """

    core = _core_of(model)
    forward = getattr(core, "forward", None)
    if forward is None:
        return CacheSupport(False, "this object has no forward method to cache.")
    try:
        parameters = inspect.signature(forward).parameters
    except (TypeError, ValueError):
        parameters = {}
    if _CACHE_PARAMETER not in parameters:
        return CacheSupport(False, "this model code has no KV cache parameter.")

    config = getattr(core, "config", None)
    if config is None:
        return CacheSupport(False, "the model has no config to read the layout from.")

    if tuple(getattr(config, "hybrid_layers", ()) or ()):
        return CacheSupport(False, "the hybrid layout does not support a KV cache yet.")
    loops = tuple(getattr(config, "loop_layers", ()) or ())
    if loops and int(getattr(config, "loop_repeats", 1) or 1) > 1:
        return CacheSupport(False, "looped layers do not support a KV cache yet.")
    mode = str(getattr(config, "attention_mode", "causal") or "causal")
    if mode != "causal":
        return CacheSupport(False, f"only causal attention can use a KV cache, not {mode!r}.")

    bus = getattr(core, "bus", None)
    blockers_of = getattr(bus, "streaming_blockers", None)
    if callable(blockers_of):
        try:
            blockers = [str(name) for name in blockers_of()]
        except Exception as exc:  # noqa: BLE001 - a broken registry is a refusal
            return CacheSupport(
                False, f"the sidecar registry could not name its blockers ({type(exc).__name__})."
            )
        if blockers:
            return CacheSupport(
                False,
                "these sidecars read the whole chunk, so a cache would change the answer: "
                + ", ".join(blockers)
                + ".",
            )

    if not hasattr(config, "kv_dim") or not hasattr(config, "num_hidden_layers"):
        return CacheSupport(False, "the config has no KV geometry (kv_dim, num_hidden_layers).")
    return CacheSupport(
        True, "the cache is exact for this model: no sidecar reads the whole chunk."
    )


def _cache_class(core: Any) -> Any:
    """The ``KVCache`` the model itself uses.

    The export bundles its own copy next to the code that reads it, so the class
    is looked up in that package first. A mismatched class would hand the model
    pages it cannot read.
    """

    module_name = getattr(type(core), "__module__", "") or ""
    candidates: list[str] = []
    if "." in module_name:
        candidates.append(module_name.rsplit(".", 1)[0] + ".kv")
    if module_name:
        candidates.append(module_name)
    for name in candidates:
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "KVCache"):
            return module.KVCache
    try:
        from ..modeling.kv import KVCache
    except Exception as exc:  # noqa: BLE001 - reported as a wiring fault
        raise ValueError(f"cannot find a KVCache class for {type(core).__name__}: {exc}") from exc
    return KVCache


class CachedDecoder:
    """One request's cache: built at prefill, dropped at ``close()``.

    A decoder is used by one answer and then thrown away, so a later request
    cannot read an earlier one's keys or values. ``step`` passes the absolute
    position of the new token, which keeps the 256K position range honest.

    Only used after ``TransformersBackend(allow_cache=True)``. The model's own
    Hugging Face cache is never used: on this base it repeats one token after
    the first (see ``vault/20 Trainer/The Base Cache Defect.md``).
    """

    def __init__(
        self,
        core: Any,
        *,
        max_len: int,
        device: Any,
        dtype: Any,
        cache_class: Any | None = None,
        quantize: str | None = None,
    ) -> None:
        if int(max_len) < 1:
            raise ValueError("max_len must be positive")
        if quantize not in (None, "fp8"):
            raise ValueError(f"unsupported cache store {quantize!r}; use fp8 or nothing")
        self._core = core
        self._max_len = int(max_len)
        self._device = device
        self._dtype = dtype
        self._cache_class = cache_class if cache_class is not None else _cache_class(core)
        # ``fp8`` stores K and V in 8 bits: half the memory, a lossy cache.
        self._quantize = quantize
        self._cache: Any | None = None
        self._length = 0

    @classmethod
    def for_model(
        cls,
        model: Any,
        *,
        max_len: int,
        device: Any,
        dtype: Any,
        quantize: str | None = None,
    ) -> CachedDecoder:
        return cls(_core_of(model), max_len=max_len, device=device, dtype=dtype, quantize=quantize)

    @property
    def length(self) -> int:
        """Tokens held by the cache; 0 before ``prefill`` and after ``close``."""

        return self._length

    def prefill(self, input_ids: Any, logits_to_keep: int | None = None) -> Any:
        """Encode the prompt once and return its logits.

        ``logits_to_keep=1`` asks the model for the last position only, so the
        answer holds one row of vocabulary, not one row per prompt token.
        """

        if self._cache is not None:
            raise RuntimeError("this decoder already prefilled; one cache serves one request")
        import torch

        config = self._core.config
        store: dict[str, Any] = {
            "num_layers": int(config.num_hidden_layers),
            "max_len": self._max_len,
            "kv_dim": int(config.kv_dim),
            "dtype": self._dtype,
            "device": self._device,
        }
        # Only ask for the store type when one was chosen, so a plain cache
        # class with the old signature keeps working.
        if self._quantize:
            store["quantize"] = self._quantize
        cache = self._cache_class(**store)
        self._cache = cache
        positions = torch.arange(0, int(input_ids.shape[1]), device=self._device).unsqueeze(0)
        logits = self._core.forward(
            input_ids,
            position_ids=positions,
            cache=cache,
            use_cache=True,
            logits_to_keep=logits_to_keep,
        )
        self._length = int(cache.length)
        return logits

    def step(self, token: int) -> Any:
        """Decode one token on top of the cache; logits shape ``(1, 1, vocab)``."""

        if self._cache is None:
            raise RuntimeError("prefill must run before step")
        import torch

        positions = torch.tensor([[self._length]], device=self._device)
        token_ids = torch.tensor([[int(token)]], device=self._device)
        logits = self._core.forward(
            token_ids, position_ids=positions, cache=self._cache, use_cache=True
        )
        self._length = int(self._cache.length)
        return logits

    def close(self) -> None:
        """Drop the pages. Safe to call twice, and safe after a failure."""

        cache, self._cache = self._cache, None
        self._length = 0
        if cache is None:
            return
        reset = getattr(cache, "reset", None)
        if callable(reset):
            try:
                reset()
            except Exception:  # noqa: BLE001 - dropping the reference is enough
                pass
