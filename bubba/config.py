"""Project paths: every directory the build uses, under one root.

The old file also held the custom 1.785B model geometry. That geometry belongs
to the old base and stays in `E:\\BubbaAI`. This file keeps only what the
memory system and the tests need, so nothing here is tied to a model size.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

from .util import ensure_dir


@dataclass(frozen=True)
class ProjectPaths:
    """Every project directory lives under one root, normally ``<repo-root>``."""

    root: Path
    store: Path
    raw: Path
    tokenized: Path
    data: Path
    manifests: Path
    checkpoints: Path
    reports: Path
    docs: Path
    vault: Path
    inbox: Path
    cache: Path

    @classmethod
    def from_env(cls, root: str | os.PathLike[str] | None = None) -> ProjectPaths:
        base = Path(root or os.environ.get("BUBBA_ROOT") or Path(__file__).resolve().parent.parent)
        base = base.resolve()
        return cls(
            root=base,
            store=base / "store",
            raw=base / "data" / "raw",
            tokenized=base / "data" / "tokenized",
            data=base / "data",
            manifests=base / "data" / "manifests",
            checkpoints=base / "checkpoints",
            reports=base / "reports",
            docs=base / "docs",
            vault=base / "vault",
            inbox=base / "inbox",
            cache=base / ".cache",
        )

    def ensure(self) -> None:
        for value in asdict(self).values():
            ensure_dir(value)


__all__ = ["ProjectPaths"]
