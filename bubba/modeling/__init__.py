"""Model tables that are not part of the old decoder.

Only ``families.py`` lives here: the evaluation harness imports FAMILIES to
print its per-family ledger. The old custom decoder (``core``, ``bus``,
``kv`` and the rest) stays in ``E:\\BubbaAI`` and is not imported by this
build. Keeping this package marker lets the one pure-Python table import.
"""

__all__: list[str] = []
