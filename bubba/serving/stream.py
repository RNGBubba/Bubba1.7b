"""Server-Sent Events framing and stream events for the serving layer.

The HTTP layer sends what this module builds: one ``data: {json}`` frame per
event and a final ``data: [DONE]``. The backend pushes :class:`StreamEvent`
values and reads a :class:`CancelToken`. Nothing here touches a model, a socket
or the disk, and nothing here samples or trims a stop string.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

SSE_DONE: bytes = b"data: [DONE]\n\n"

# Half of a multi-byte character. The next token completes it, so it must wait.
REPLACEMENT_CHAR = chr(0xFFFD)


def sse_frame(payload: Any) -> bytes:
    """One Server-Sent Events frame: ``data: <json>\\n\\n``."""

    return b"data: " + json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n\n"


@dataclass(frozen=True)
class StreamEvent:
    """One step of a streamed answer.

    ``kind`` is ``"start"``, ``"text"`` or ``"end"``. A stream has exactly one
    ``start``, then any number of ``text`` pieces, then exactly one ``end``.
    ``finish_reason`` is meaningful on ``end`` only: ``"stop"``, ``"length"`` or
    ``"cancelled"``.
    """

    kind: str
    text: str = ""
    finish_reason: str = "length"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    peak_memory_bytes: int | None = None


class CancelToken:
    """A thread-safe "stop generating" flag.

    The HTTP layer sets it when the client goes away; the decode loop reads it
    before each step, so a disconnected client does not pay for the rest of the
    answer.
    """

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


def visible_holdback(pending: str, stops: list[str] | None) -> int:
    """Trailing characters of ``pending`` that must wait for the next token.

    A stop string such as ``<user>`` can arrive in pieces, so text that is a
    prefix of one is held back until the next token shows whether the stop
    really starts there. A trailing replacement character is held for the same
    reason: it is half of a multi-byte character that the next token completes.
    """

    if not pending:
        return 0
    hold = 0
    for stop in stops or ():
        if not stop:
            continue
        if pending.endswith(stop):
            # A complete stop string also waits: the caller stops the stream
            # before sending it, and holding the whole match leaks nothing.
            hold = max(hold, len(stop))
            continue
        longest = min(len(stop) - 1, len(pending))
        for size in range(longest, 0, -1):
            if pending.endswith(stop[:size]):
                hold = max(hold, size)
                break
    tail = 0
    while tail < len(pending) and pending[-1 - tail] == REPLACEMENT_CHAR:
        tail += 1
    return max(hold, tail)
