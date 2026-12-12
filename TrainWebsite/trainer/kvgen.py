"""Generate text without the broken cache, and catch the repeat loop.

The Hugging Face KV cache is not usable on this base: with ``use_cache=True``
the first helped token is right and every token after it is the same token
again. The safe default is therefore the cache off. A caller that has proven
the cache on its own base may pass ``allow_unverified_cache=True``.

``collapse_reason`` is the guard the tests use: it fails an answer that turns
into one repeated token instead of quietly reporting it as a short answer.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

DEFAULT_MAX_NEW_TOKENS = 48
MIN_TAIL = 12


class RepeatLoop(RuntimeError):
    """The answer collapsed into one repeated token."""


def collapse_reason(token_ids: Sequence[int], min_tail: int = MIN_TAIL) -> str | None:
    """Why these tokens look like a loop, or ``None`` when they do not.

    Two shapes are caught: a run of the same token at the end, and one token
    holding most of the answer. A single restart of a word is not a loop.
    """

    tail = [int(value) for value in token_ids]
    if len(tail) < min_tail:
        return None
    last = tail[-1]
    run = 0
    for value in reversed(tail):
        if value != last:
            break
        run += 1
    if run >= min_tail:
        return f"the last {run} tokens are the same token (id {last})"
    token, count = Counter(tail).most_common(1)[0]
    if count >= 0.8 * len(tail) and count >= min_tail:
        return f"token id {token} is {count} of {len(tail)} generated tokens"
    return None


def generate_ids(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    use_cache: bool = False,
    allow_unverified_cache: bool = False,
    **kwargs: Any,
) -> list[int]:
    """Greedy decode and return only the new token ids."""

    if use_cache and not allow_unverified_cache:
        raise ValueError(
            "the Hugging Face KV cache is not proven safe on this base; it repeats one token. "
            "Keep use_cache=False, or pass allow_unverified_cache=True after cached_decode_is_safe()."
        )

    import torch
    encoded = tokenizer(prompt, return_tensors="pt")
    device = getattr(model, "device", None) or "cuda"
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        out = model.generate(
            **encoded,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            use_cache=bool(use_cache),
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            **kwargs,
        )
    return out[0][encoded["input_ids"].shape[1] :].tolist()


def generate_text(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    use_cache: bool = False,
    allow_unverified_cache: bool = False,
) -> dict[str, Any]:
    """Decode and report the text, the ids and whether it looks like a loop."""

    ids = generate_ids(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        use_cache=use_cache,
        allow_unverified_cache=allow_unverified_cache,
    )
    return {
        "prompt": prompt,
        "text": tokenizer.decode(ids, skip_special_tokens=True),
        "ids": ids,
        "new_tokens": len(ids),
        "eos": bool(ids) and ids[-1] == tokenizer.eos_token_id,
        "use_cache": bool(use_cache),
        "collapse": collapse_reason(ids),
    }


def assert_healthy(answer: dict[str, Any]) -> dict[str, Any]:
    """Raise :class:`RepeatLoop` when the answer collapsed."""

    reason = answer.get("collapse") or collapse_reason(answer.get("ids") or [])
    if reason:
        raise RepeatLoop(
            f"the answer collapsed into a loop ({reason}); text: {answer.get('text', '')!r}"
        )
    return answer


def cached_decode_is_safe(
    model: Any, tokenizer: Any, prompt: str, max_new_tokens: int = 8
) -> dict[str, Any]:
    """Compare the cached and uncached decode on one prompt.

    This is the measurement behind the safe default. It is not run inside a
    training step: it loads nothing and takes one generation per arm.
    """

    plain = generate_ids(
        model, tokenizer, prompt, max_new_tokens=max_new_tokens, use_cache=False
    )
    cached = generate_ids(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        allow_unverified_cache=True,
    )
    length = min(len(plain), len(cached))
    first_diff = next((index for index in range(length) if plain[index] != cached[index]), None)
    return {
        "safe": first_diff is None and len(plain) == len(cached),
        "uncached": plain,
        "cached": cached,
        "first_diff": first_diff,
        "uncached_text": tokenizer.decode(plain, skip_special_tokens=True),
        "cached_text": tokenizer.decode(cached, skip_special_tokens=True),
    }
