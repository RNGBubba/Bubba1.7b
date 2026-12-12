"""Configuration for the persistent machine memory.

All paths live under the project root on E:. Nothing here requires torch, so the
memory service starts on a machine with no CUDA installation.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from ...budgets import BUDGET_TOKENS
from ...config import ProjectPaths

# The named project that owns every row migrated from the old single store.
# ``shared`` is the one explicit cross-project scope; no other project id is
# broadcast to another project.
DEFAULT_PROJECT = "default"
SHARED_PROJECT = "shared"
_PROJECT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,62}$")


def clean_project_id(value: object | None) -> str:
    """Return a safe project id, or raise with the accepted shape.

    A project id is a label, not a path. It is case-folded so ``Alpha`` and
    ``alpha`` cannot split one project into two stores.
    """

    text = str(value if value is not None else DEFAULT_PROJECT).strip().casefold()
    if not _PROJECT_RE.fullmatch(text):
        raise ValueError(
            "project_id must start with a letter or digit and use only "
            "lowercase letters, digits, dot, dash or underscore"
        )
    return text


def require_project_scope(
    project_id: object | None, all_projects: bool
) -> str | None:
    """Resolve an explicit read scope, or refuse the ambiguous call.

    A low-level read must name one project or ask for the whole store by name.
    Passing neither is a bug, not a default to the shared scope.
    """

    if all_projects:
        if project_id is not None:
            raise ValueError("pass project_id or all_projects, not both")
        return None
    if project_id is None:
        raise ValueError(
            "project_id is required for this read; pass all_projects=True only "
            "for an explicit whole-store admin read"
        )
    return clean_project_id(project_id)


def visible_projects(project_id: object | None = DEFAULT_PROJECT) -> tuple[str, str]:
    """The requested project and the one shared scope.

    If the caller asks for the shared scope itself, only shared rows are
    visible. No other project is ever added.
    """

    project = clean_project_id(project_id)
    if project == SHARED_PROJECT:
        return (SHARED_PROJECT, SHARED_PROJECT)
    return (project, SHARED_PROJECT)


@dataclass(frozen=True)
class MemoryConfig:
    root: Path
    store: Path
    vault: Path
    inbox: Path
    reports: Path
    db_path: Path
    budgets: dict[str, int] = field(default_factory=lambda: dict(BUDGET_TOKENS))
    # Empty means "the registered default"; a hard-coded name drifts when the
    # default embedder is renamed.
    embedder: str = ""
    # The live root's ``configs/memory.json`` chooses the retrieval rule. An
    # isolated test root has no such file and stays on ``safe``.
    fusion: str = "safe"
    # ``max_chars`` was declared and never enforced; the per-item cap in the
    # retriever is the real limit, so the dead field is gone (ML-24).
    extractor_version: str = "bubba-memory-0.1"
    vector_compaction_ratio: float = 0.3
    # Evidence packs are an audit trail, not a log: keep the newest N and prune
    # the rest on a consolidation pass (ML-17 / GR-04).
    evidence_pack_retention: int = 20
    # An automatic session with no record activity for this long is closed on a
    # pass, so its working memory can be promoted (ML-19). 0 disables it.
    session_idle_seconds: int = 3600
    # A current procedure not used for this many days is stale. 0 disables the
    # time rule; an outcome change marks it stale immediately.
    procedure_stale_days: int = 90

    @classmethod
    def from_paths(
        cls, paths: ProjectPaths | None = None, *, config_name: str = "memory.json"
    ) -> MemoryConfig:
        paths = paths or ProjectPaths.from_env()
        store = paths.store
        settings: dict[str, object] = {}
        config_path = paths.root / "configs" / config_name
        if config_path.is_file():
            try:
                loaded = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(f"memory config {config_path} is not valid JSON: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ValueError(f"memory config {config_path} must be a JSON object")
            settings = loaded
        configured_store = settings.get("store_dir")
        if configured_store:
            # A named profile keeps a separate store beside the live one. A
            # relative path is read from the project root, never the cwd.
            store = Path(str(configured_store))
            if not store.is_absolute():
                store = paths.root / store
        return cls(
            root=paths.root,
            store=store,
            vault=paths.vault,
            inbox=paths.inbox,
            reports=paths.reports,
            db_path=store / "memory.sqlite3",
            embedder=str(settings.get("embedder") or ""),
            fusion=str(settings.get("fusion") or "safe"),
            procedure_stale_days=int(settings.get("procedure_stale_days") or 90),
        )

    def ensure(self) -> None:
        for directory in (self.store, self.vault, self.inbox, self.reports):
            directory.mkdir(parents=True, exist_ok=True)
        (self.store / "raw").mkdir(parents=True, exist_ok=True)
        (self.store / "vectors").mkdir(parents=True, exist_ok=True)
        (self.inbox / "processed").mkdir(parents=True, exist_ok=True)

    def budget(self, name: str) -> int:
        if name not in self.budgets:
            raise KeyError(f"unknown budget {name!r}; known: {sorted(self.budgets)}")
        return self.budgets[name]
