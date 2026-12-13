"""Deterministic, write-time search text derived from a record itself.

The expansion is deliberately small and rule-based. It does not use a model,
the network or a dictionary outside the record. The output has three fields so
a retrieval experiment can weight them separately:

* ``heading`` - the existing ``[source: path | heading: heading]`` line;
* ``body`` - the existing text after that line;
* ``phrases`` - only strings that are not already in the record: repeated or
  capitalized phrases, acronym expansions found in the record, and simple
  stem/plural variants.

The production lexical index is not changed by this module. A caller can store
``phrases`` in a separate searchable field if an experiment qualifies.

Every expanded string is derived text, not evidence. It belongs to the record
that produced it. Search may match it, but an answer must cite the record id
and never the generated string.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .retrieval import STOPWORDS

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+-]*")
_CAPITAL_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9.+#_-]*(?:\s+[A-Z][A-Za-z0-9.+#_-]*){1,3}\b"
)
_ACRONYM_FIRST_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,7})\s*\(([^()]{3,80})\)")
_ACRONYM_LAST_RE = re.compile(r"\b([^()]{3,80})\s*\(([A-Z][A-Z0-9]{1,7})\)")
_HEADER_PREFIX = "[source:"

# Keep the generated field small and repeatable. These are caps, not a model.
MAX_KEY_PHRASES = 12
MAX_ACRONYMS = 8
MAX_VARIANTS = 40
MAX_PHRASE_CHARS = 1200


@dataclass(frozen=True)
class Expansion:
    heading: str
    body: str
    phrases: str
    key_phrases: tuple[str, ...]
    acronyms: tuple[str, ...]
    variants: tuple[str, ...]

    @property
    def extra_chars(self) -> int:
        return len(self.phrases)

    @property
    def extra_bytes(self) -> int:
        return len(self.phrases.encode("utf-8"))


def _words(text: str) -> list[str]:
    return [match.group(0) for match in _TOKEN_RE.finditer(text)]


def _content_words(text: str) -> list[str]:
    return [
        word.casefold()
        for word in _words(text)
        if len(word) >= 2 and word.casefold() not in STOPWORDS
    ]


def _split_content(content: str, path: str, heading: str) -> tuple[str, str]:
    text = str(content or "")
    lines = text.splitlines()
    if lines and lines[0].startswith(_HEADER_PREFIX):
        return lines[0], "\n".join(lines[1:])
    header = f"[source: {path} | heading: {heading}]"
    return header, text


def _unique(values: Sequence[str], limit: int | None = None) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = " ".join(str(value).split())
        key = item.casefold()
        if not item or key in seen:
            continue
        seen.add(key)
        result.append(item)
        if limit is not None and len(result) >= limit:
            break
    return tuple(result)


def _key_phrases(body: str) -> tuple[str, ...]:
    words = _content_words(body)
    counts: Counter[tuple[str, ...]] = Counter()
    for size in (2, 3):
        for start in range(len(words) - size + 1):
            phrase = tuple(words[start : start + size])
            counts[phrase] += 1
    repeated = [
        " ".join(phrase)
        for phrase, count in counts.items()
        if count >= 2 and len(" ".join(phrase)) >= 8
    ]
    capitalized = [
        match.group(0)
        for match in _CAPITAL_RE.finditer(body)
        if len(match.group(0)) >= 8
    ]
    # Hyphen/space variants are new searchable text, not a model guess.
    separators: list[str] = []
    for word in _words(body):
        if "-" in word:
            separators.append(word.replace("-", " "))
    candidates = sorted(set(repeated + capitalized + separators), key=lambda item: (item.casefold(), item))
    original = body.casefold()
    return _unique(
        [item for item in candidates if item.casefold() not in original],
        MAX_KEY_PHRASES,
    )


def _acronyms(body: str) -> tuple[str, ...]:
    found: list[str] = []
    for match in _ACRONYM_FIRST_RE.finditer(body):
        acronym, expansion = match.group(1), match.group(2)
        words = _content_words(expansion)
        initials = "".join(word[0] for word in words if word)
        if initials.casefold() == acronym.casefold() and expansion.casefold() not in body.casefold():
            found.append(expansion)
    for match in _ACRONYM_LAST_RE.finditer(body):
        expansion, acronym = match.group(1), match.group(2)
        words = _content_words(expansion)
        initials = "".join(word[0] for word in words if word)
        if initials.casefold() == acronym.casefold() and expansion.casefold() not in body.casefold():
            found.append(expansion)
    return _unique(found, MAX_ACRONYMS)


def _variants(text: str) -> tuple[str, ...]:
    original = set(word.casefold() for word in _words(text))
    forms: list[str] = []
    for raw in _words(text):
        word = raw.casefold()
        if len(word) < 4 or word in STOPWORDS or raw.isupper():
            continue
        candidates: list[str] = []
        verbish = word.endswith(("ing", "ed", "ly"))
        if word.endswith("ies") and len(word) > 4:
            candidates.append(word[:-3] + "y")
        elif word.endswith("es") and len(word) > 4:
            candidates.append(word[:-1])
            base = word[:-2]
            if base.endswith(("s", "x", "z", "ch", "sh")):
                candidates.append(base)
        elif word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            candidates.append(word[:-1])
        elif not verbish:
            candidates.append(word + "s")
        if word.endswith("y") and len(word) > 3 and not verbish:
            candidates.append(word[:-1] + "ies")
        for suffix in ("ing", "ed", "er", "ly", "tion", "ment", "ness"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 4:
                candidates.append(word[: -len(suffix)])
        for candidate in candidates:
            if len(candidate) >= 3 and candidate != word and candidate not in original:
                forms.append(candidate)
    return _unique(forms, MAX_VARIANTS)


def expand_record(content: str, *, path: str = "", heading: str = "") -> Expansion:
    """Return the existing fields and only new rule-derived search strings."""

    header, body = _split_content(content, path, heading)
    key_phrases = _key_phrases(body)
    acronyms = _acronyms(body)
    variants = _variants(body)
    phrases = _unique(key_phrases + acronyms + variants)
    joined = " ".join(phrases)
    if len(joined) > MAX_PHRASE_CHARS:
        joined = joined[:MAX_PHRASE_CHARS].rsplit(" ", 1)[0]
        phrases = tuple(joined.split(" ")) if joined else ()
    return Expansion(
        heading=header,
        body=body,
        phrases=joined,
        key_phrases=key_phrases,
        acronyms=acronyms,
        variants=variants,
    )


__all__ = ["Expansion", "expand_record"]
