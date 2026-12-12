"""One sentence about each model, written from real numbers only.

mrbubba asked why one model carried a warning and the others carried nothing:
a missing warning looked like a good model. So the row text is not stored in a
folder and not written by hand. It is built on every request from the ledger
(tokens and steps a run recorded), the last run's status (date, loss) and the
export's own record (base, parameters). Change a band here and every page
follows.

The rule that matters most: **no record reads as untrained, never as fine.**
"""

from __future__ import annotations

import math
from typing import Any

# The wording bands, by the tokens a run recorded on these weights. The last
# band has no ceiling. Keep this table small and easy to change.
#
# Each row is (ceiling, template, template on a pretrained base). The third
# column exists because the first band cannot say "it cannot answer" about a
# model whose base already answers. A band may only claim an ability the model
# has, and it must agree with the base named in the same sentence.
BANDS: list[tuple[int | None, str, str | None]] = [
    (
        1_000_000,
        "Test model. Not trained for quality. It cannot answer new prompts yet.",
        "Can answer now, on its base {base} alone. Only {tokens} of our training so far.",
    ),
    (100_000_000, "Early training. {tokens} so far. Learning the data, not yet reliable.", None),
    (1_000_000_000, "Partly trained. {tokens} so far.", None),
    (None, "Trained on {tokens}.", None),
]

# The first band on a pretrained base, when none of our tokens are in the model
# yet. "Only 0 tokens" reads badly, and the fact is simpler than that.
BASE_NO_TOKENS = "Can answer now, on its base {base} alone. None of our training is in it yet."


def tokens_text(count: int) -> str:
    """``102400`` -> ``102,400 tokens``. Whole numbers, thousands separators."""

    return f"{int(count):,} tokens"


def billions(count: int | None) -> str | None:
    """``2989471680`` -> ``2.98B``; the same rounding the names use (down)."""

    if count is None:
        return None
    value = int(count)
    if value < 1_000_000_000:
        return None
    # Rounded down, the same rule the names use: 2,989,471,680 is 2.98B.
    return f"{math.floor(value / 10_000_000) / 100:.2f}B"


def band_for(tokens: int) -> str:
    """The band sentence for a token count. Zero tokens is the test band."""

    return band_row(tokens)[0].format(tokens=tokens_text(max(0, int(tokens))))


def band_row(tokens: int) -> tuple[str, str | None]:
    """The (plain, pretrained-base) templates for a token count."""

    count = max(0, int(tokens))
    for ceiling, plain, on_base in BANDS:
        if ceiling is None or count < ceiling:
            return plain, on_base
    return BANDS[-1][1], BANDS[-1][2]


def short_date(value: Any) -> str | None:
    """``2026-12-10T11:10:18+00:00`` -> ``2026-12-10``."""

    if not isinstance(value, str) or len(value) < 10:
        return None
    text = value[:10]
    if text[4] != "-" or text[7] != "-":
        return None
    return text


def build_note(
    *,
    tokens: int = 0,
    steps: int | None = None,
    last_run_at: Any = None,
    last_loss: Any = None,
    base: str | None = None,
    base_pretrained: bool | None = None,
    params: int | None = None,
    active_params: int | None = None,
    has_record: bool = True,
) -> str:
    """The one row sentence, built from the facts that exist and nothing else."""

    count = max(0, int(tokens or 0))
    plain, on_base = band_row(count)
    # A pretrained base can answer. Only say so when that fact is recorded:
    # an unknown base must fall back to the plain "cannot answer" words.
    says_base = bool(on_base and base and base_pretrained is True)
    if says_base and count == 0:
        sentence = BASE_NO_TOKENS.format(base=base)
    else:
        sentence = (on_base if says_base else plain).format(
            tokens=tokens_text(count), base=base or "its base"
        )
    parts = [sentence]

    facts: list[str] = []
    # The first band can carry no number of its own, so a small real count is
    # stated beside it rather than hidden. Skip it when the band already says it.
    if count and count < BANDS[0][0] and not says_base:
        facts.append(f"{tokens_text(count)} so far")
    if steps:
        facts.append(f"{int(steps):,} steps")
    date = short_date(last_run_at)
    if date:
        facts.append(f"last run {date}")
    if isinstance(last_loss, (int, float)) and not isinstance(last_loss, bool):
        facts.append(f"loss {float(last_loss):.2f}")
    if facts:
        parts.append(", ".join(facts) + ".")

    if says_base:
        # The first sentence already names the base and that it is pretrained.
        pass
    elif base:
        if base_pretrained is True:
            parts.append(f"Base {base}, pretrained.")
        elif base_pretrained is False:
            parts.append(f"Base {base}, not pretrained.")
        else:
            parts.append(f"Base {base}, pretrained: not recorded.")
    elif has_record:
        parts.append("Base not recorded.")
    else:
        parts.append("No export record yet.")

    total = billions(params)
    active = billions(active_params)
    if total and active:
        parts.append(f"{total} total / {active} active.")
    elif total:
        parts.append(f"{total} total.")

    return " ".join(part.strip() for part in parts if part.strip())
