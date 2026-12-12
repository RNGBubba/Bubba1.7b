"""The project's one answer check, loaded from the trainer's ``kvgen.py``.

The trainer measured the base's own KV cache on 2026-12-12: with the cache on,
the first token is right and every token after it is the same token
(`` Paris#######################``). ``TrainWebsite/trainer/kvgen.py`` is the
one file that holds that rule. It defaults to ``use_cache=False``, it refuses
``use_cache=True`` without a measurement, and ``collapse_reason`` rejects an
answer that turns into one repeated token.

The server imports that file instead of copying it, so a fix in the trainer
reaches serving on the same day and the two rules cannot drift apart. Nothing
here generates text for the server: the serving loop needs streaming, stop
strings, cancellation and honest timings, and its backend owns those. This
module supplies only the repeat check.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

#: The trainer's helper, and the only copy of the rule in this project.
TRAINER_KVGEN = (
    Path(__file__).resolve().parents[2] / "TrainWebsite" / "trainer" / "kvgen.py"
)
_LOAD_NAME = "_bubba_trainer_kvgen"

#: A chat answer is shorter than a training answer. Five tokens in a row is
#: already a loop in text; the trainer's 12 would miss a short broken answer.
SERVE_MIN_TAIL = 5


def _load() -> ModuleType:
    """Load the trainer's module, and reuse it when a test already imported it."""

    existing = sys.modules.get("kvgen")
    if existing is not None:
        source = Path(getattr(existing, "__file__", "") or "")
        if source.resolve() == TRAINER_KVGEN:
            return existing
    loaded = sys.modules.get(_LOAD_NAME)
    if loaded is not None:
        return loaded
    if not TRAINER_KVGEN.is_file():
        raise ImportError(
            "the safe generation rule is missing: expected "
            f"{TRAINER_KVGEN}. The server refuses to start without it, because a "
            "repeat loop would otherwise reach a user as a real answer."
        )
    spec = importlib.util.spec_from_file_location(_LOAD_NAME, TRAINER_KVGEN)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load the safe generation rule from {TRAINER_KVGEN}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_LOAD_NAME] = module
    spec.loader.exec_module(module)
    return module


_KVGEN = _load()

# The trainer's API, unchanged. Its default ``min_tail`` is 12, for a training
# answer; server code calls ``answer_collapsed`` below, which uses 5.
RepeatLoop = _KVGEN.RepeatLoop
collapse_reason = _KVGEN.collapse_reason
assert_healthy = _KVGEN.assert_healthy


def answer_collapsed(token_ids: list[int], *, min_tail: int = SERVE_MIN_TAIL) -> str | None:
    """Why this answer is a loop, or ``None`` when it is a real answer."""

    return collapse_reason(token_ids, min_tail=min_tail)


def refuse_a_loop(token_ids: list[int], text: str = "") -> None:
    """Raise :class:`RepeatLoop` when the answer is one token repeated.

    The message carries the text, so a log says what the user would have seen.
    """

    reason = answer_collapsed(token_ids)
    if reason:
        shown = f"; text: {text!r}" if text else ""
        raise RepeatLoop(f"the answer collapsed into a loop ({reason}){shown}")
