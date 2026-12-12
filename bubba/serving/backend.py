"""Backend protocol and a plain-Transformers inference implementation.

The HTTP layer only knows this protocol, which keeps tests fast and makes the
serving layer usable with a fake, a future vLLM wrapper, or the exported
Bubba checkpoint. No backend method updates weights or saves files.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..log import get_logger
from .kv import CachedDecoder, CacheSupport, cache_support
from .quant import quantise_experts
from .stream import CancelToken, StreamEvent, visible_holdback

LOG = get_logger("serving.backend")

# What a load needs beyond the weights: the CUDA context, cuBLAS workspaces and
# allocator slack. Measured on the 12 GB card in this project on 2026-12-11.
LOAD_RESERVE_BYTES = 900 * 1024 * 1024
WEIGHTS_INDEX = "model.safetensors.index.json"


class ExportHashError(ValueError):
    """The export's weights do not match the hash in its own manifest."""


class ModelTooLarge(RuntimeError):
    """The weights plus the reserve do not fit the card, and nothing was done."""


def export_weights_bytes(folder: str | Path) -> tuple[int, bool]:
    """The bf16 size of a folder's weights: one file, or every shard.

    A sharded export has no ``model.safetensors``; its index names the shards
    and records their total. Returning 0 there made a 13.8 GB model look empty.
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
    try:
        return int(total), True
    except (TypeError, ValueError):
        pass
    # No total in the index: add the shards it names, once each.
    names = {str(item) for item in (data.get("weight_map") or {}).values()}
    total = 0
    for name in names:
        try:
            total += (folder / name).stat().st_size
        except OSError:
            return 0, False
    return total, bool(names)


def device_bytes(model: object, kind: str) -> int:
    """Bytes of parameters and buffers that live on one kind of device."""

    total = 0
    for item in list(getattr(model, "parameters", lambda: [])()) + list(
        getattr(model, "buffers", lambda: [])()
    ):
        if item.device.type == kind:
            total += item.numel() * item.element_size()
    return total


def card_bytes(torch: object) -> int:
    """Total memory of the first CUDA card. 0 without one."""

    try:
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.get_device_properties(0).total_memory)
    except Exception:  # noqa: BLE001 - a driver fault is "unknown"
        return 0


@dataclass(frozen=True)
class GenerationResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    prefill_ms: float
    decode_ms: float
    peak_memory_bytes: int | None = None
    finish_reason: str = "length"


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_export_hashes(path: str | Path) -> str | None:
    """Check ``model.safetensors`` against the hash in ``manifest.json``.

    Returns the verified hash, or ``None`` when the folder has no manifest (an
    older development export). A mismatch raises :class:`ExportHashError`: the
    folder is loaded with ``trust_remote_code=True``, so a replaced weight file
    or a replaced ``modeling_bubba.py`` must not be trusted silently.
    """

    folder = Path(path)
    weights = folder / "model.safetensors"
    # A v1 export writes ``manifest.json``; a v2 export ships
    # ``bubba_export.json`` with the same ``files`` map. Read either one, or a
    # folder the console calls verified would load here as unverified.
    sources = (folder / "manifest.json", folder / "bubba_export.json")
    manifest_path = next((item for item in sources if item.is_file()), None)
    if manifest_path is None:
        warnings.warn(
            f"{folder.name} has no manifest.json or bubba_export.json; "
            "the weight hash cannot be verified",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportHashError(f"cannot read {manifest_path}: {exc}") from exc
    files = manifest.get("files") if isinstance(manifest, dict) else None
    expected = files.get("model.safetensors") if isinstance(files, dict) else None
    if not isinstance(expected, str) or not expected:
        warnings.warn(
            f"{manifest_path} has no model.safetensors hash; the weight hash cannot be verified",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    if not weights.is_file():
        raise ExportHashError(f"{weights} is missing but the manifest lists a hash")
    actual = _sha256_file(weights)
    if actual != expected:
        raise ExportHashError(
            "model.safetensors does not match manifest.json "
            f"(expected {expected[:12]}…, got {actual[:12]}…); refusing to load code from this folder"
        )
    return actual


class ServingBackend(Protocol):
    model_id: str
    max_model_len: int

    def count_tokens(self, text: str) -> int: ...

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> GenerationResult: ...

    def generate_stream(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        cancel: CancelToken | None = None,
    ) -> Iterator[StreamEvent]: ...


class TransformersBackend:
    """Load an exported folder with ``AutoModelForCausalLM``.

    A KV cache is used only when the model says chunked decoding is exact; the
    published exports refuse it, because three open sidecars read the whole
    chunk. Otherwise every step recomputes the prefix, which always matches a
    full pass. The prefill and decode timings are measured separately and
    honestly labelled either way.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str | None = None,
        dtype: str = "bfloat16",
        max_model_len: int | None = None,
        verify_weights: bool = True,
        kv_cache: str = "bf16",
        quantize: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.path = Path(model_path).resolve()
        self.model_id = self.path.name
        # The folder is loaded with trust_remote_code=True, so its own manifest
        # is the only thing that can prove the weights were not replaced.
        self.weights_sha256 = verify_export_hashes(self.path) if verify_weights else None
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.path), trust_remote_code=True)
        torch_dtype = getattr(torch, dtype) if dtype else torch.bfloat16
        config = AutoConfig.from_pretrained(str(self.path), trust_remote_code=True)

        # A model trained at 4096 cannot read 32768 positions without help. A
        # longer window is only offered with linear RoPE scaling, and the page
        # says what that costs in quality.
        trained_window = int(getattr(config, "max_position_embeddings", 0) or 0)
        requested = int(max_model_len or trained_window or 262144)
        self.trained_window = trained_window
        self.rope_scaling: dict[str, float | int] | None = None
        if trained_window and requested > trained_window:
            factor = int(math.ceil(requested / trained_window))
            config.rope_parameters = {
                "rope_type": "linear",
                "factor": float(factor),
                "rope_theta": float(getattr(config, "rope_theta", 10000.0) or 10000.0),
            }
            config.max_position_embeddings = trained_window * factor
            self.rope_scaling = {
                "type": "linear",
                "factor": factor,
                "trained_window": trained_window,
                "window": trained_window * factor,
            }
            LOG.warning(
                "window %d is above the trained %d: linear RoPE scaling x%d is on, "
                "so positions past %d are compressed and answers get worse there",
                requested,
                trained_window,
                factor,
                trained_window,
            )

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        on_cuda = str(resolved_device).startswith("cuda")
        self.device = torch.device(resolved_device)
        on_disk, measured = export_weights_bytes(self.path)
        card = card_bytes(torch)
        self.weights_on_disk_bytes = on_disk
        self.weights_measured = measured
        self.card_bytes = card
        mode = str(quantize or "auto").strip().lower()
        if mode not in {"auto", "int8", "4bit", "none"}:
            mode = "auto"
        if mode == "auto":
            over = bool(card and on_disk and on_disk + LOAD_RESERVE_BYTES > card)
            # 4-bit is the default: 3.2 GB of experts, and on this card it
            # decodes as fast as int8 (42 against 45 ms a token) while its
            # prefill is three times quicker (0.44 against 1.35 s for 113
            # tokens), because it moves half the weight bytes.
            mode = "4bit" if over else "none"
        self.quantize_requested = mode
        # The bf16 branch below packs nothing, so these two keep the load report
        # line uniform. Without them a model that fits the card raised
        # AttributeError at "if self.quantized" and the server never started.
        self.quantized = False
        self.quantise_stats = {"layers": 0, "experts": 0, "before_bytes": 0, "after_bytes": 0}
        # The cache at the saved limit has to fit the card too. The page warns
        # about this before the setting is saved; this is the same number, said
        # before the model loads instead of in the middle of an answer.
        layers_n = int(getattr(config, "num_hidden_layers", 0) or 0)
        heads_n = int(getattr(config, "num_attention_heads", 0) or 0)
        kv_heads_n = int(getattr(config, "num_key_value_heads", 0) or heads_n)
        hidden_n = int(getattr(config, "hidden_size", 0) or 0)
        head_dim_n = int(getattr(config, "head_dim", 0) or (hidden_n // heads_n if heads_n else 0))
        self.kv_bytes_at_limit = 2 * layers_n * kv_heads_n * head_dim_n * 2 * requested
        expected_weights = on_disk if mode == "none" else int(on_disk * 0.25 + 720_000_000)
        if on_cuda and card and expected_weights + self.kv_bytes_at_limit > card:
            raise ModelTooLarge(
                f"{requested:,} tokens needs {self.kv_bytes_at_limit / 1e9:.1f} GB of cache "
                f"alone, your card has {card / 1e9:.1f} GB, this will not fit. Pick a "
                "smaller limit, or run this model where the cache fits."
            )
        if mode in {"int8", "4bit"}:
            bits = 8 if mode == "int8" else 4
            # The experts are packed on the CPU, then moved: a load on the card
            # would peak at the bf16 size first, which is the overflow we avoid.
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.path),
                config=config,
                trust_remote_code=True,
                dtype=torch_dtype,
                device_map="cpu",
                low_cpu_mem_usage=True,
            )
            stats = quantise_experts(self.model, bits=bits)
            self.quantise_stats = stats
            self.quantized = bool(stats["layers"])
            if not self.quantized:
                LOG.warning(
                    "no 3-D expert block in %s: the %s experts were not applied",
                    self.path.name,
                    mode,
                )
                if on_cuda and card and on_disk and on_disk + LOAD_RESERVE_BYTES > card:
                    # Nothing to pack and the bf16 weights do not fit: refuse
                    # rather than spill into system memory.
                    raise ModelTooLarge(
                        f"{self.path.name} has no 3-D expert block to pack, and its "
                        f"{on_disk / 1e9:.1f} GB of bf16 weights do not fit the "
                        f"{card / 1e9:.1f} GB card. Pick a smaller model."
                    )
            self.model.to(self.device)
        else:
            if on_cuda and card and on_disk and on_disk + LOAD_RESERVE_BYTES > card:
                raise ModelTooLarge(
                    f"{self.path.name} is {on_disk / 1e9:.1f} GB of bf16 weights and the "
                    f"card holds {card / 1e9:.1f} GB. Loading it as it is would spill "
                    "into system memory and run slowly on the CPU. Serve it quantised "
                    "(--quantize int8), or pick a smaller model."
                )
            self.quantise_stats = {"layers": 0, "experts": 0, "before_bytes": 0, "after_bytes": 0}
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.path),
                config=config,
                trust_remote_code=True,
                dtype=torch_dtype,
                device_map={"": 0} if on_cuda else "cpu",
                low_cpu_mem_usage=True,
            )
        self.model.eval()
        config_len = int(getattr(config, "max_position_embeddings", 0) or 0)
        # The checkpoint limit is a hard ceiling: a larger --max-model-len must
        # not advertise a window the weights cannot hold.
        self.max_model_len = min(requested, config_len) if config_len else requested
        self.model_max_len = self.max_model_len
        self.model_path = str(self.path)
        self.dtype = dtype
        self.device_name = torch.cuda.get_device_name(0) if on_cuda else "CPU"
        self.gpu_bytes = device_bytes(self.model, "cuda")
        self.cpu_bytes = device_bytes(self.model, "cpu")
        self.vram_allocated_bytes = int(torch.cuda.memory_allocated()) if on_cuda else 0
        self.vram_reserved_bytes = int(torch.cuda.memory_reserved()) if on_cuda else 0
        if self.cpu_bytes:
            LOG.warning(
                "%.2f GB of the weights are on the CPU, not the card: answers will be slow",
                self.cpu_bytes / 1e9,
            )
        # ``fp8`` halves the cache at the cost of precision: half the bytes per
        # key and value, and a store that rounds to 8 bits.
        self.kv_cache = "fp8" if str(kv_cache or "").lower() in {"fp8", "half"} else "bf16"
        # A refusal is normal: the answer is still exact, just slower.
        self.cache_support: CacheSupport = cache_support(self.model)
        if self.kv_cache == "fp8" and self.cache_support.supported:
            if self.device.type != "cuda":
                self.cache_support = CacheSupport(
                    False, "the fp8 cache needs a CUDA device, so the cache stays off."
                )
        # A stock model (a vendor MoE, for one) has no Bubba cache class, but
        # its own forward takes a standard cache. Reusing it turns a decode step
        # from a full-prefix pass into one token: that is where the time went.
        core = getattr(self.model, "model", self.model)
        try:
            core_params = inspect.signature(core.forward).parameters
        except (TypeError, ValueError):
            core_params = {}
        self.hf_cache = bool("cache" in core_params and getattr(config, "use_cache", True))
        self.cache_note: str | None = None
        if self.hf_cache and not self.cache_support.supported:
            self.cache_note = (
                "This model decodes on its own key/value cache: every step reuses the "
                "keys and values already computed."
            )
            if self.kv_cache == "fp8":
                # There is no fp8 store on the model's own cache; say the truth
                # rather than halving a number the server cannot reach.
                self.kv_cache = "bf16"
                self.cache_note = (
                    "The fp8 store only exists on our own cache, so this model uses the bf16 cache."
                )
        elif "cache" in core_params and not getattr(config, "use_cache", True):
            # The checkpoint's own config turns the cache off. That flag, not a
            # missing layout, is why every step re-reads the whole prompt.
            self.cache_note = (
                "config.json sets use_cache to false, so every decode step re-reads "
                "the whole prompt. Set it to true for the usual speed; it is a "
                "checkpoint default, not a trained setting."
            )
        # Filled on the first cached request: proves the wrapper and the core
        # return the same logits before any answer is streamed on a cache.
        self._cache_verified: bool | None = None
        LOG.info(
            "kv cache %s: %s",
            "enabled" if self.kv_cache_enabled else "off",
            self.cache_note or self.cache_support.reason,
        )
        if self.quantized:
            LOG.info(
                "experts %s: %d layers, %d experts, %.2f GB -> %.2f GB",
                self.quantize_requested,
                self.quantise_stats["layers"],
                self.quantise_stats["experts"],
                self.quantise_stats["before_bytes"] / 1e9,
                self.quantise_stats["after_bytes"] / 1e9,
            )
        LOG.info(
            "on %s: %.2f GB in VRAM, %.2f GB on CPU, %.2f GB torch allocated",
            self.device_name,
            self.gpu_bytes / 1e9,
            self.cpu_bytes / 1e9,
            self.vram_allocated_bytes / 1e9,
        )

    @property
    def kv_cache_enabled(self) -> bool:
        """True when one request may decode on a KV cache."""

        return bool(self.cache_support.supported or getattr(self, "hf_cache", False))

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _sample(self, logits, temperature: float, top_p: float):
        torch = self._torch
        if temperature <= 0:
            return int(torch.argmax(logits).item())
        filtered = logits.float() / float(temperature)
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
            probabilities = torch.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(probabilities, dim=-1)
            keep = cumulative <= float(top_p)
            keep[..., 0] = True
            filtered = torch.full_like(filtered, float("-inf"))
            filtered[sorted_indices[keep]] = sorted_logits[keep]
        probabilities = torch.softmax(filtered, dim=-1)
        return int(torch.multinomial(probabilities, num_samples=1).item())

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> GenerationResult:
        import time

        torch = self._torch
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(self.device)
        prompt_tokens = int(input_ids.shape[1])
        if prompt_tokens > self.max_model_len:
            raise ValueError(f"prompt has {prompt_tokens} tokens, limit is {self.max_model_len}")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if prompt_tokens + max_tokens > self.max_model_len:
            raise ValueError(f"prompt plus max_tokens exceeds the {self.max_model_len}-token limit")
        generated: list[int] = []
        finish_reason = "length"
        stop_hit: str | None = None
        prefill_ms = 0.0
        decode_ms = 0.0
        on_cuda = self.device.type == "cuda"
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        session = _Session(self, input_ids, max_tokens=int(max_tokens))
        try:
            # inference_mode, not no_grad: it also switches off version counting
            # and view tracking, which the decode loop never needs.
            with torch.inference_mode():
                started = time.perf_counter()
                logits = session.prefill()
                prefill_ms = (time.perf_counter() - started) * 1000.0
                for _ in range(int(max_tokens)):
                    token = self._sample(logits[0], temperature, top_p)
                    generated.append(token)
                    if token == int(getattr(self.tokenizer, "eos_token_id", -1) or -1):
                        finish_reason = "stop"
                        break
                    if stop:
                        # Role and turn-end markers are special tokens, so the scan
                        # must keep them: skipping them would hide the stop string.
                        so_far = self.tokenizer.decode(generated, skip_special_tokens=False)
                        stop_hit = next((s for s in stop if s and s in so_far), None)
                        if stop_hit is not None:
                            finish_reason = "stop"
                            break
                    if len(generated) >= int(max_tokens):
                        break
                    started = time.perf_counter()
                    logits = session.advance(token)
                    decode_ms += (time.perf_counter() - started) * 1000.0
        finally:
            session.close()
        peak = None
        if on_cuda:
            peak = int(torch.cuda.max_memory_allocated(self.device))
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        if stop_hit:
            text = text.split(stop_hit, 1)[0]
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(generated),
            prefill_ms=round(prefill_ms, 3),
            decode_ms=round(decode_ms, 3),
            peak_memory_bytes=peak,
            finish_reason=finish_reason,
        )

    def _visible(self, generated: list[int]) -> str:
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def generate_stream(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
        cancel: CancelToken | None = None,
    ) -> Iterator[StreamEvent]:
        """Yield the answer one visible piece at a time.

        The pieces joined together are the text :meth:`generate` would return.
        Text that could be the start of a stop string is held back until the
        next token proves it is not, so a stop split across two tokens never
        reaches the client. The decode loop is the one :meth:`generate` uses, so
        a cached model and a full-prefix model stream the same way.
        """

        import time

        torch = self._torch
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(self.device)
        prompt_tokens = int(input_ids.shape[1])
        if prompt_tokens > self.max_model_len:
            raise ValueError(f"prompt has {prompt_tokens} tokens, limit is {self.max_model_len}")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if prompt_tokens + max_tokens > self.max_model_len:
            raise ValueError(f"prompt plus max_tokens exceeds the {self.max_model_len}-token limit")
        eos = int(getattr(self.tokenizer, "eos_token_id", -1) or -1)
        stops = [s for s in (stop or []) if s]
        generated: list[int] = []
        sent = 0
        finish_reason = "length"
        stop_hit: str | None = None
        prefill_ms = 0.0
        decode_ms = 0.0
        on_cuda = self.device.type == "cuda"
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        session = _Session(self, input_ids, max_tokens=int(max_tokens))
        try:
            with torch.inference_mode():
                started = time.perf_counter()
                logits = session.prefill()
                prefill_ms = (time.perf_counter() - started) * 1000.0
                yield StreamEvent(
                    kind="start", prompt_tokens=prompt_tokens, prefill_ms=round(prefill_ms, 3)
                )
                for _ in range(int(max_tokens)):
                    # Checked before each step: a client that left stops the work
                    # after the forward pass already in flight, not the whole answer.
                    if cancel is not None and cancel.cancelled:
                        finish_reason = "cancelled"
                        break
                    token = self._sample(logits[0], temperature, top_p)
                    generated.append(token)
                    if token == eos:
                        finish_reason = "stop"
                        break
                    if stops:
                        so_far = self.tokenizer.decode(generated, skip_special_tokens=False)
                        stop_hit = next((s for s in stops if s and s in so_far), None)
                        if stop_hit is not None:
                            finish_reason = "stop"
                            break
                    pending = self._visible(generated)[sent:]
                    hold = visible_holdback(pending, stops)
                    if hold:
                        pending = pending[: len(pending) - hold]
                    if pending:
                        sent += len(pending)
                        yield StreamEvent(kind="text", text=pending)
                    if len(generated) >= int(max_tokens):
                        break
                    started = time.perf_counter()
                    logits = session.advance(token)
                    decode_ms += (time.perf_counter() - started) * 1000.0
        finally:
            session.close()
        visible = self._visible(generated)
        if stop_hit:
            visible = visible.split(stop_hit, 1)[0]
        tail = visible[sent:]
        if tail:
            yield StreamEvent(kind="text", text=tail)
        peak = None
        if on_cuda:
            peak = int(torch.cuda.max_memory_allocated(self.device))
        yield StreamEvent(
            kind="end",
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(generated),
            prefill_ms=round(prefill_ms, 3),
            decode_ms=round(decode_ms, 3),
            peak_memory_bytes=peak,
        )


class _Session:
    """One answer's view of the model: a KV cache when exact, else the prefix.

    A session is built for one answer and closed in a ``finally``, so no cache
    outlives the request that made it. If the cache cannot be built, or fails
    mid-answer, the session rebuilds the prefix and finishes on the path that
    always matches a full pass. The client never sees a cache fault.
    """

    def __init__(self, backend: TransformersBackend, input_ids, *, max_tokens: int) -> None:
        self._backend = backend
        self._ids = input_ids
        self._prompt_tokens = int(input_ids.shape[1])
        self._max_tokens = int(max_tokens)
        self._generated: list[int] = []
        self._decoder: CachedDecoder | None = None
        self._hf_cache = None

    def _open_hf_cache(self) -> None:
        """A standard key/value cache for a stock model that has no Bubba cache."""

        from transformers import DynamicCache

        self._hf_cache = DynamicCache(config=self._backend.model.config)

    def _hf_step(self, ids):
        """One forward on the model's own cache, for the last position only."""

        out = self._backend.model(
            input_ids=ids,
            cache=self._hf_cache,
            use_cache=True,
            num_logits_to_keep=1,
        )
        return out.logits[:, -1, :]

    def prefill(self):
        """Encode the prompt once and return the logits of its last token."""

        backend = self._backend
        support = getattr(backend, "cache_support", None)
        if support is not None and support.supported:
            decoder: CachedDecoder | None = None
            try:
                dtype = next(backend.model.parameters()).dtype
                decoder = CachedDecoder.for_model(
                    backend.model,
                    max_len=self._prompt_tokens + self._max_tokens,
                    device=backend.device,
                    dtype=dtype,
                    quantize="fp8" if getattr(backend, "kv_cache", "bf16") == "fp8" else None,
                )
                # One position of logits, not one per prompt token: the answer
                # only ever reads the last row, and the full tensor would hold
                # vocab x prompt tokens for the whole answer.
                logits = decoder.prefill(self._ids, logits_to_keep=1)[:, -1, :]
                if backend._cache_verified is None:
                    # The cache is only exact if the model's own wrapper agrees
                    # with its core. Compare once, on a real prompt.
                    reference = backend.model(input_ids=self._ids, num_logits_to_keep=1).logits[
                        :, -1, :
                    ]
                    agrees = bool(backend._torch.allclose(logits, reference, atol=0.5, rtol=0.1))
                    backend._cache_verified = agrees
                    if not agrees:
                        LOG.warning(
                            "the cached path disagrees with the model wrapper; "
                            "the KV cache stays off for this server"
                        )
                        backend.cache_support = CacheSupport(
                            False,
                            "the cached path disagrees with the model wrapper on this checkpoint.",
                        )
                        decoder.close()
                        return reference
                self._decoder = decoder
                return logits
            except Exception as exc:  # noqa: BLE001 - the answer must still come back
                LOG.warning("kv cache setup failed (%s); decoding on the full prefix", exc)
                if decoder is not None:
                    decoder.close()
        elif getattr(backend, "hf_cache", False):
            try:
                self._open_hf_cache()
                return self._hf_step(self._ids)
            except Exception as exc:  # noqa: BLE001 - the answer must still come back
                LOG.warning("model cache setup failed (%s); decoding on the full prefix", exc)
                self._hf_cache = None
        return backend.model(input_ids=self._ids, num_logits_to_keep=1).logits[:, -1, :]

    def advance(self, token: int):
        """Feed one sampled token and return the logits for the next one."""

        backend = self._backend
        self._generated.append(int(token))
        if self._decoder is not None:
            try:
                return self._decoder.step(int(token))[:, -1, :]
            except Exception as exc:  # noqa: BLE001 - finish the answer
                LOG.warning("kv cache step failed (%s); finishing on the full prefix", exc)
                self._decoder.close()
                self._decoder = None
                self._ids = self._extend(self._generated)
                return backend.model(input_ids=self._ids, num_logits_to_keep=1).logits[:, -1, :]
        if self._hf_cache is not None:
            torch = backend._torch
            ids = torch.tensor([[int(token)]], device=backend.device, dtype=self._ids.dtype)
            try:
                return self._hf_step(ids)
            except Exception as exc:  # noqa: BLE001 - finish the answer
                LOG.warning("model cache step failed (%s); finishing on the full prefix", exc)
                self._hf_cache = None
                self._ids = self._extend(self._generated)
                return backend.model(input_ids=self._ids, num_logits_to_keep=1).logits[:, -1, :]
        self._ids = self._extend([int(token)])
        return backend.model(input_ids=self._ids, num_logits_to_keep=1).logits[:, -1, :]

    def _extend(self, tokens: list[int]):
        # Same module, one owner: the session borrows the backend's torch handle.
        torch = self._backend._torch
        extra = torch.tensor([tokens], device=self._backend.device, dtype=self._ids.dtype)
        return torch.cat([self._ids, extra], dim=1)

    def close(self) -> None:
        """Drop the cache; safe to call twice and safe after a failure."""

        decoder, self._decoder = self._decoder, None
        self._hf_cache = None
        self._ids = None
        if decoder is not None:
            decoder.close()
