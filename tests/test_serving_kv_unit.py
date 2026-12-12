"""The KV cache gate and one request's cache, with fakes only.

No model is loaded and no GPU is needed: the fakes answer the small questions
the real core answers (is chunked decoding exact, where does the position go,
who owns the cache), so a broken wiring fails here in seconds.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from bubba.serving.backend import TransformersBackend  # noqa: E402
from bubba.serving.kv import CachedDecoder, CacheSupport, cache_support
from bubba.serving.stream import CancelToken

VOCAB = 8


class FakeCache:
    """Stands in for ``KVCache``: counts tokens, remembers that it was closed."""

    def __init__(self, *, num_layers, max_len, kv_dim, dtype=None, device=None) -> None:
        self.num_layers = num_layers
        self.max_len = max_len
        self.kv_dim = kv_dim
        self.length = 0
        self.closed = False

    def reset(self) -> None:
        self.length = 0
        self.closed = True


# The decoder looks for the cache class on the model's own module first. Making
# the fake visible here exercises that lookup instead of the repo fallback.
KVCache = FakeCache


class FakeCore:
    """The inner model: records every call, moves the cache length forward."""

    def __init__(self, blockers=(), *, fail_on_cache=False) -> None:
        self.config = SimpleNamespace(
            num_hidden_layers=2,
            kv_dim=4,
            hybrid_layers=(),
            loop_layers=(),
            loop_repeats=1,
            attention_mode="causal",
        )
        self.blockers = list(blockers)
        self.bus = SimpleNamespace(streaming_blockers=lambda: list(self.blockers))
        self.fail_on_cache = fail_on_cache
        self.calls: list[tuple[int, list[list[int]] | None, bool]] = []
        self.caches: list[FakeCache] = []

    def forward(self, input_ids, *, position_ids=None, cache=None, use_cache=True, **kwargs):
        seq = int(input_ids.shape[1])
        positions = None if position_ids is None else position_ids.tolist()
        self.calls.append((seq, positions, use_cache))
        if cache is not None:
            self.caches.append(cache)
            if self.fail_on_cache:
                raise RuntimeError("cache exploded")
            cache.length += seq
        return torch.zeros(1, seq, VOCAB)


class FakeHF:
    """The exported wrapper: ``.model`` is the core, ``.parameters()`` has a dtype."""

    def __init__(self, core: FakeCore) -> None:
        self.model = core
        self._weight = torch.zeros(1, dtype=torch.float32)

    def parameters(self):
        return iter([self._weight])

    def __call__(self, input_ids, num_logits_to_keep=None, **kwargs):
        # The full-prefix path goes through the wrapper; it must still record.
        # The fake core defaults to use_cache=True, like the real base's config,
        # so a backend call that forgets use_cache=False is recorded as a cache
        # call and the prefix-loop test fails.
        logits = self.model.forward(input_ids, **kwargs)
        if num_logits_to_keep:
            logits = logits[:, -int(num_logits_to_keep) :, :]
        return SimpleNamespace(logits=logits)


class FakeTokenizer:
    eos_token_id = 4000  # never sampled: the fake logits always pick token 0

    def __call__(self, prompt, return_tensors=None, add_special_tokens=True):
        return {"input_ids": torch.tensor([[10, 11, 12]])}

    def encode(self, text, add_special_tokens=True):
        return [10, 11, 12]

    def decode(self, ids, skip_special_tokens=True):
        return " tok" * len(ids)


def _backend(core: FakeCore, support: CacheSupport | None = None) -> TransformersBackend:
    backend = object.__new__(TransformersBackend)
    backend._torch = torch
    backend.device = torch.device("cpu")
    backend.model = FakeHF(core)
    backend.tokenizer = FakeTokenizer()
    backend.max_model_len = 64
    backend.model_max_len = 64
    # The project's own cache is an opt-in (the model's HF cache is never used),
    # so these tests take the opt-in that a measured caller would take.
    backend.allow_cache = True
    backend.cache_support = support or cache_support(backend.model)
    backend._cache_verified = None
    return backend


# -- the gate ---------------------------------------------------------------


def test_cache_is_accepted_when_no_sidecar_reads_the_chunk():
    support = cache_support(FakeHF(FakeCore()))
    assert support.supported is True
    assert "exact" in support.reason


def test_a_blocking_sidecar_is_named_in_the_refusal():
    support = cache_support(FakeHF(FakeCore(["engram"])))
    assert support.supported is False
    assert "engram" in support.reason


def test_hybrid_layout_is_refused():
    core = FakeCore()
    core.config.hybrid_layers = (3,)
    assert cache_support(FakeHF(core)).supported is False


def test_looped_layers_are_refused_only_when_they_repeat():
    core = FakeCore()
    core.config.loop_layers = (5,)
    core.config.loop_repeats = 1
    assert cache_support(FakeHF(core)).supported is True
    core.config.loop_repeats = 2
    assert cache_support(FakeHF(core)).supported is False


def test_a_non_causal_mode_is_refused():
    core = FakeCore()
    core.config.attention_mode = "sparse"
    support = cache_support(FakeHF(core))
    assert support.supported is False
    assert "causal" in support.reason


def test_a_core_without_a_cache_parameter_is_refused():
    class NoCache:
        config = SimpleNamespace()

        def forward(self, input_ids):
            return input_ids

        def parameters(self):
            return iter([torch.zeros(1)])

        model = None

    support = cache_support(NoCache())
    assert support.supported is False
    assert "cache" in support.reason


# -- one request's cache ----------------------------------------------------


def test_prefill_then_step_uses_absolute_positions():
    core = FakeCore()
    decoder = CachedDecoder(core, max_len=6, device="cpu", dtype=torch.float32)
    assert decoder.length == 0

    decoder.prefill(torch.tensor([[1, 2, 3]]))
    assert decoder.length == 3
    decoder.step(4)
    assert decoder.length == 4
    decoder.step(5)

    assert core.calls[0][1] == [[0, 1, 2]]
    assert core.calls[1][1] == [[3]]
    assert core.calls[2][1] == [[4]]
    assert core.calls[2][0] == 1
    assert all(call[2] is True for call in core.calls)


def test_one_decoder_serves_one_prefill():
    decoder = CachedDecoder(FakeCore(), max_len=6, device="cpu", dtype=torch.float32)
    decoder.prefill(torch.tensor([[1, 2]]))
    try:
        decoder.prefill(torch.tensor([[1, 2]]))
    except RuntimeError as exc:
        assert "one cache serves one request" in str(exc)
    else:  # pragma: no cover - the refusal is the point
        raise AssertionError("a second prefill must be refused")


def test_close_drops_the_pages_and_is_idempotent():
    core = FakeCore()
    decoder = CachedDecoder(core, max_len=4, device="cpu", dtype=torch.float32)
    decoder.prefill(torch.tensor([[1, 2]]))
    cache = core.caches[0]
    decoder.close()
    decoder.close()
    assert cache.closed is True
    assert decoder.length == 0
    assert decoder._cache is None


def test_two_requests_never_share_a_cache():
    core = FakeCore()
    first = CachedDecoder(core, max_len=4, device="cpu", dtype=torch.float32)
    second = CachedDecoder(core, max_len=4, device="cpu", dtype=torch.float32)
    first.prefill(torch.tensor([[1, 2]]))
    second.prefill(torch.tensor([[1, 2]]))
    assert core.caches[0] is not core.caches[1]
    first.close()
    assert second.length == 2


def test_a_missing_cache_class_is_a_wiring_fault():
    def boom(_core):
        raise ValueError("no cache class here")

    import bubba.serving.kv as kv_module

    original = kv_module._cache_class
    kv_module._cache_class = boom
    try:
        try:
            CachedDecoder(FakeCore(), max_len=4, device="cpu", dtype=torch.float32)
        except ValueError as exc:
            assert "no cache class here" in str(exc)
        else:  # pragma: no cover - the fault must surface
            raise AssertionError("a missing cache class must raise")
    finally:
        kv_module._cache_class = original


# -- the backend ------------------------------------------------------------


def test_the_backend_decodes_on_a_cache_when_it_is_exact():
    core = FakeCore()
    backend = _backend(core)
    assert backend.kv_cache_enabled is True

    result = backend.generate("hello", max_tokens=3, temperature=0.0)

    # One prefill of the 3-token prompt, one comparison with the wrapper, then
    # one step per extra token. The comparison runs once per server, not per
    # request, and proves the cache cannot change the answer.
    assert core.calls[0] == (3, [[0, 1, 2]], True)
    assert core.calls[1] == (3, None, False)
    assert [call[0] for call in core.calls] == [3, 3, 1, 1]
    assert [call[1] for call in core.calls] == [[[0, 1, 2]], None, [[3]], [[4]]]
    assert result.completion_tokens == 3
    assert result.text == " tok tok tok"
    assert core.caches[0].closed is True
    assert core.caches[0].max_len == 3 + 3


def test_the_backend_keeps_the_prefix_loop_when_a_sidecar_blocks_the_cache():
    core = FakeCore(["engram"])
    backend = _backend(core)
    assert backend.kv_cache_enabled is False

    result = backend.generate("hello", max_tokens=3, temperature=0.0)

    assert [call[0] for call in core.calls] == [3, 4, 5]
    assert all(call[2] is False for call in core.calls)
    assert core.caches == []
    assert result.text == " tok tok tok"


def test_a_cache_fault_falls_back_and_still_answers():
    core = FakeCore(fail_on_cache=True)
    backend = _backend(core)

    result = backend.generate("hello", max_tokens=2, temperature=0.0)

    assert result.text == " tok tok"
    assert result.finish_reason == "length"
    # The failed cached prefill, then the full-prefix prefill, then one step.
    assert [call[2] for call in core.calls] == [True, False, False]
    assert [call[0] for call in core.calls] == [3, 3, 4]


def test_a_cancelled_stream_closes_the_cache():
    core = FakeCore()
    backend = _backend(core)
    cancel = CancelToken()

    stream = backend.generate_stream("hello", max_tokens=4, cancel=cancel)
    assert next(stream).kind == "start"
    assert next(stream).kind == "text"
    cancel.cancel()
    events = list(stream)

    assert events[-1].kind == "end"
    assert events[-1].finish_reason == "cancelled"
    assert core.caches[0].closed is True


def test_a_cache_outliving_its_request_is_impossible_after_an_error():
    core = FakeCore()
    backend = _backend(core)

    stream = backend.generate_stream("hello", max_tokens=4)
    next(stream)
    next(stream)
    stream.close()  # the consumer walked away

    assert core.caches and core.caches[0].closed is True


def test_the_gate_never_runs_the_model():
    class Loud(FakeCore):
        def forward(self, input_ids, *, position_ids=None, cache=None, use_cache=True, **kwargs):
            raise AssertionError("asking about the cache must not call the model")

    support = cache_support(FakeHF(Loud()))
    assert support.supported is True
    assert "bubba.serving.kv" in sys.modules


class DisagreeingHF(FakeHF):
    """A wrapper that changes the logits, so a cache would answer differently."""

    def __call__(self, input_ids, num_logits_to_keep=None, **kwargs):
        logits = self.model.forward(input_ids, **kwargs) + 5.0
        if num_logits_to_keep:
            logits = logits[:, -int(num_logits_to_keep) :, :]
        return SimpleNamespace(logits=logits)


def test_a_wrapper_that_changes_the_logits_turns_the_cache_off():
    core = FakeCore()
    backend = _backend(core, CacheSupport(True, "the cache is exact for this model."))
    backend.model = DisagreeingHF(core)

    first = backend.generate("hello", max_tokens=1)
    assert first.text
    assert backend.cache_support.supported is False
    assert "disagrees" in backend.cache_support.reason
    # The cache used for the comparison is dropped, not left behind.
    assert core.caches and core.caches[0].closed is True

    before = len(core.calls)
    backend.generate("hello", max_tokens=1)
    assert all(use_cache is False for _seq, _pos, use_cache in core.calls[before:])
