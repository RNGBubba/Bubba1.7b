"""Derive a turn's project from the one folder its tools are rooted in.

A project is a folder. The file and shell tools are already confined to one
folder, so memory uses the same boundary. The id is a hash of the real path:
it is the same in every process and cannot drift from the files the model
actually sees. Nothing here inspects a parent process or asks a client for an
id.

The rule has one escape hatch: an explicit override. It is validated with the
store's own ``clean_project_id`` and logged with ``source="override"``. When
the rule cannot decide, the turn has no project. It must not open a memory
reader, and its answer must carry :data:`NO_PROJECT_NOTICE`.

Every turn appends one JSON line through :class:`ProjectLog`; the line names
the raw root, the real root, the derived id, the source and the reason.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .memory.config import clean_project_id

RULE_NAME = "tool_root_v1"
NO_PROJECT_NOTICE = (
    "No project could be derived for this turn, so memory was not read or "
    "written. This answer cannot use any project's memory."
)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class ProjectTurn:
    """What the rule decided for one turn, and where the decision came from."""

    turn: int
    tool_root: str
    real_root: str
    project_id: str | None
    source: str
    reason: str
    at: str
    session: str = ""

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["rule"] = RULE_NAME
        return data


def _as_roots(value: Any) -> list[Any]:
    """One root, a list of roots, or none. A string is one root, not a list."""

    if value is None:
        return []
    if isinstance(value, (str, os.PathLike)):
        return [value]
    if isinstance(value, Sequence):
        return list(value)
    return [value]


def _real_root(value: Any) -> tuple[str, str]:
    """The canonical root text, or ``("", reason)`` when it is not safe."""

    raw = str(value or "").strip()
    if not raw:
        return "", "no tool root"
    probe = Path(raw).expanduser()
    if not probe.is_absolute():
        return "", f"tool root is not an absolute path: {raw!r}"
    try:
        real = probe.resolve(strict=True)
    except OSError as exc:
        return "", f"tool root cannot be resolved: {exc}"
    if not real.is_dir():
        return "", f"tool root is not a folder: {real}"
    if real.parent == real:
        return "", f"tool root is a drive or share root: {real}"
    text = str(real)
    if os.name == "nt":
        # Windows paths are case-insensitive; one folder must not make two ids.
        text = text.casefold()
    return text, ""


def project_id_for_root(real_root: str) -> str:
    """The stable label for one canonical folder path."""

    digest = hashlib.sha256(str(real_root).encode("utf-8")).hexdigest()[:16]
    return f"proj_{digest}"


def derive_project(
    tool_roots: Any,
    *,
    override: str | None = None,
    turn: int = 0,
    session: str = "",
    now: str | None = None,
) -> ProjectTurn:
    """Decide one turn's project from its tool root, or refuse.

    ``override`` wins when it is valid. An invalid override is a refusal, not a
    fallback to the root: a half-understood scope is worse than none. The root
    must be exactly one absolute, existing folder that is not a drive or share
    root. A turn with several roots is ambiguous and gets no project.
    """

    roots = _as_roots(tool_roots)
    raw = "; ".join(str(root) for root in roots)
    at = now or _now()
    real, root_reason = ("", "no tool root") if len(roots) != 1 else _real_root(roots[0])
    if override is not None:
        try:
            project = clean_project_id(override)
        except ValueError as exc:
            return ProjectTurn(
                turn=turn,
                tool_root=raw,
                real_root=real,
                project_id=None,
                source="override",
                reason=f"override is not a valid project id: {exc}",
                at=at,
                session=session,
            )
        return ProjectTurn(
            turn=turn,
            tool_root=raw,
            real_root=real,
            project_id=project,
            source="override",
            reason="explicit override",
            at=at,
            session=session,
        )
    if len(roots) == 0:
        return ProjectTurn(
            turn, raw, "", None, "none", "no tool root", at, session
        )
    if len(roots) > 1:
        return ProjectTurn(
            turn,
            raw,
            "",
            None,
            "none",
            f"more than one tool root: {len(roots)}",
            at,
            session,
        )
    if root_reason:
        return ProjectTurn(turn, raw, "", None, "none", root_reason, at, session)
    return ProjectTurn(
        turn,
        raw,
        real,
        project_id_for_root(real),
        "tool_root",
        "one absolute folder",
        at,
        session,
    )


class ProjectLog:
    """One JSON line per turn; the report reads the same file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, turn: ProjectTurn) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(turn.as_dict(), sort_keys=True) + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                rows.append(value)
        return rows


def derive_for_turn(
    tool_roots: Any,
    *,
    turn: int,
    log: ProjectLog | None = None,
    override: str | None = None,
    session: str = "",
) -> ProjectTurn:
    """Derive one turn and append it to the log, always."""

    result = derive_project(
        tool_roots, override=override, turn=turn, session=session
    )
    if log is not None:
        log.append(result)
    return result


__all__ = [
    "NO_PROJECT_NOTICE",
    "ProjectLog",
    "ProjectTurn",
    "RULE_NAME",
    "derive_for_turn",
    "derive_project",
    "project_id_for_root",
]
