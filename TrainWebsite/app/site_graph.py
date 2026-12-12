"""One project-scoped read of the memory graph.

The store has one graph with a ``project_id`` on every node and edge. A normal
read asks for one project and gets that project plus ``shared``; it never gets
another project. The whole store is available only with the explicit
``all_projects=true`` admin switch. This module is shared by the new site route
and the older Chat graph route, so both apply the same rule.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any

# The site runs from TrainWebsite; the memory package lives one level up.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from bubba.cognition.memory.config import DEFAULT_PROJECT, SHARED_PROJECT, clean_project_id

LIVE_RECORD_SQL = "tombstoned = 0 AND status != 'tombstoned'"


class GraphScopeError(ValueError):
    """A scope request that cannot be served without guessing."""


class GraphReadError(Exception):
    """The store or graph cannot be read; this is never a scope fallback."""


def _scope(project_id: str | None, all_projects: bool) -> tuple[str | None, bool]:
    if all_projects:
        if project_id:
            raise GraphScopeError("Pass project_id or all_projects=true, not both.")
        return None, True
    if not project_id:
        raise GraphScopeError(
            "project_id is required; pass all_projects=true only for an explicit whole-store admin read"
        )
    try:
        project = clean_project_id(project_id)
    except ValueError as exc:
        raise GraphScopeError(str(exc)) from None
    return project, False


def _where(project: str | None, all_projects: bool) -> tuple[str, list[str], str]:
    if all_projects:
        return "1=1", [], "All projects (admin view)."
    if project == SHARED_PROJECT:
        return "project_id = ?", [SHARED_PROJECT], "Project shared."
    assert project is not None
    return "project_id IN (?, ?)", [project, SHARED_PROJECT], f"Project {project} plus the shared scope."


def read_graph(
    path: Path,
    *,
    project_id: str = "",
    all_projects: bool = False,
    limit: int = 200,
    q: str = "",
    node_type: str = "",
    min_confidence: float = 0.0,
) -> dict[str, Any]:
    """Read one project plus shared, or the explicit whole-store admin view."""

    project, admin = _scope(project_id, all_projects)
    if limit < 1 or limit > 500:
        raise GraphScopeError("limit must be between 1 and 500.")
    where, params, line = _where(project, admin)

    empty = {
        "per_project": not admin,
        "project_id": project,
        "shared": not admin,
        "all_projects": admin,
        "line": line,
        "counts": {"nodes": 0, "edges": 0, "records": 0},
        "nodes": [],
        "edges": [],
        "meta": {"types": [], "relations": [], "truncated": False, "limit": limit},
    }
    if not path.is_file():
        raise FileNotFoundError(path)

    connection = None
    try:
        connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=2)
        connection.row_factory = sqlite3.Row
        names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "graph_node" not in names:
            return empty
        columns = {row[1] for row in connection.execute("PRAGMA table_info(graph_node)")}
        if "project_id" not in columns:
            raise GraphReadError("The graph has no project_id column; a scoped read is not possible.")
        node_rows = connection.execute(
            f"SELECT id, type, name, confidence FROM graph_node WHERE {where} ORDER BY name",
            params,
        ).fetchall()
        edge_rows = (
            connection.execute(
                f"SELECT src, dst, relation, status, confidence FROM graph_edge WHERE {where} "
                "ORDER BY relation, src, dst",
                params,
            ).fetchall()
            if "graph_edge" in names
            else []
        )
        records = (
            int(
                connection.execute(
                    f"SELECT COUNT(*) FROM memory_record WHERE ({where}) AND ({LIVE_RECORD_SQL})",
                    params,
                ).fetchone()[0]
            )
            if "memory_record" in names
            else 0
        )
    except sqlite3.Error as exc:
        raise GraphReadError(f"The graph cannot be read: {exc}") from None
    finally:
        if connection is not None:
            connection.close()

    query = q.strip().casefold()
    wanted_type = node_type.strip().casefold()
    nodes = []
    for row in node_rows:
        name = str(row["name"] or "")
        kind = str(row["type"] or "")
        if query and query not in name.casefold() and query not in kind.casefold():
            continue
        if wanted_type and kind.casefold() != wanted_type:
            continue
        if float(row["confidence"] or 0.0) < float(min_confidence or 0.0):
            continue
        nodes.append(
            {
                "id": row["id"],
                "type": kind,
                "name": name,
                "confidence": float(row["confidence"] or 0.0),
                "degree": 0,
            }
        )
    visible_ids = {node["id"] for node in nodes}
    edges = []
    for row in edge_rows:
        if row["src"] not in visible_ids or row["dst"] not in visible_ids:
            continue
        edges.append(
            {
                "src": row["src"],
                "dst": row["dst"],
                "relation": row["relation"],
                "status": row["status"],
                "confidence": float(row["confidence"] or 0.0),
            }
        )
    for edge in edges:
        for node in nodes:
            if node["id"] == edge["src"] or node["id"] == edge["dst"]:
                node["degree"] += 1
    node_total = len(node_rows)
    edge_total = len(edge_rows)
    nodes = nodes[:limit]
    edges = edges[:limit]
    return {
        "per_project": not admin,
        "project_id": project,
        "shared": not admin,
        "all_projects": admin,
        "line": line,
        "counts": {"nodes": node_total, "edges": edge_total, "records": records},
        "nodes": nodes,
        "edges": edges,
        "meta": {
            "types": sorted({str(row["type"] or "") for row in node_rows if row["type"]}),
            "relations": sorted({str(row["relation"] or "") for row in edge_rows if row["relation"]}),
            "truncated": node_total > len(nodes) or edge_total > len(edges),
            "limit": limit,
            "total_nodes": node_total,
            "total_edges": edge_total,
        },
    }
