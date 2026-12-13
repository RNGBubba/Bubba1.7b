"""The write-time expansion rule is deterministic and adds only record text."""

from __future__ import annotations

from bubba.cognition.memory.expansion import expand_record


def test_expansion_keeps_the_existing_heading_and_body() -> None:
    content = (
        "[source: vault/30 Memory/Retrieval.md | heading: The budgets]\n"
        "The normal turn has a fixed token budget."
    )
    expanded = expand_record(content)
    assert expanded.heading == "[source: vault/30 Memory/Retrieval.md | heading: The budgets]"
    assert expanded.body == "The normal turn has a fixed token budget."
    assert "budgets" in expanded.phrases
    assert "turn" not in expanded.variants


def test_expansion_is_deterministic_and_does_not_invent_words() -> None:
    content = (
        "[source: vault/30 Memory/S4 Live Writable Store.md | heading: The guard]\n"
        "BGE (BAAI General Embedding) protects the stores. Stores are checked."
    )
    first = expand_record(content)
    second = expand_record(content)
    assert first == second
    assert "invented" not in first.phrases
    assert "BAAI General Embedding" not in first.phrases
    assert "store" in first.phrases


def test_expansion_accepts_a_record_without_a_source_header() -> None:
    expanded = expand_record("The memory stores a checked fact.", path="x.md", heading="Facts")
    assert expanded.heading == "[source: x.md | heading: Facts]"
    assert expanded.body == "The memory stores a checked fact."
    assert expanded.extra_bytes >= expanded.extra_chars


def test_acronym_expansion_requires_an_expansion_not_already_in_the_body() -> None:
    # A parenthetical definition already carries its expansion, so the honest
    # per-record rule adds no duplicate. This is the corpus-level null.
    expanded = expand_record("BGE (BAAI General Embedding) is the encoder.")
    assert expanded.acronyms == ()
