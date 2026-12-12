"""Read back what one answer used, for the Chat page's two panels.

The page streams its panels live, but a reload has only the saved conversation.
This module answers "what did this answer see?" from the read-only snapshot of
the memory store, plus the J-Space readout file on disk, so the panels can load
again after a refresh.

Nothing here writes. Every SQLite read goes through ``internals._connect``, which
opens the snapshot copy and refuses the live store.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from . import chat, config, internals

# A capture handle is a file name, never a path: 8-64 hex characters and .json.
HANDLE = re.compile(r"^[a-f0-9]{8,64}\.json$")
ARRAY_KEEP = 8
MAX_READOUT_BYTES = 4 * 1024 * 1024
MAX_PACK_CHARS = 6_000
MAX_RECORD_CHARS = 2_000
MAX_EVIDENCE = 60

NO_JSPACE = "This answer has no J-Space record."
NO_MEMORY = "This answer used no memory."
NO_GRAPH = "The graph returned nothing for this turn."
NO_GRAPH_NO_MEMORY = "This turn ran without a memory pack, so the graph had nothing to query."
NO_GRAPH_NO_EDGES = (
    "The evidence for this turn held {items} memory record(s) and no graph edges, so "
    "there was nothing to draw. The graph grows when a turn names people, places or "
    "facts that it can link."
)
NO_GRAPH_MISSING_ROWS = (
    "The pack cited {items} graph edge(s) that are not in the graph store yet, so the "
    "panel has no nodes to show."
)
NO_RAG = "Graph RAG retrieved nothing for this turn."
SHARED_GRAPH = (
    "The graph is shared by every project today: the store keeps one graph, "
    "not one graph per project."
)


def _slim(value: Any, depth: int = 0) -> Any:
    """JSON-safe copy with long numeric arrays shortened to a head and a count."""

    if depth > 6:
        return "…"
    if isinstance(value, dict):
        return {str(key): _slim(item, depth + 1) for key, item in list(value.items())[:40]}
    if isinstance(value, (list, tuple)):
        head = [_slim(item, depth + 1) for item in list(value)[:ARRAY_KEEP]]
        if len(value) > ARRAY_KEEP:
            head.append(f"… {len(value)} values")
        return head
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, str) and len(value) > 400:
            return value[:400] + "…"
        return value
    return str(value)


def _read_json(path: Path) -> Any:
    try:
        if not path.is_file() or path.stat().st_size > MAX_READOUT_BYTES:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _record(connection: sqlite3.Connection, record_id: str, handle: str) -> dict[str, Any] | None:
    row = None
    if record_id:
        row = connection.execute(
            "select id, kind, created_at, content, session_id from memory_record where id = ?",
            (record_id,),
        ).fetchone()
    if row is None and handle:
        row = connection.execute(
            "select id, kind, created_at, content, session_id from memory_record"
            " where content like ? order by created_at desc limit 1",
            (f"%{handle}%",),
        ).fetchone()
    if row is None:
        return None
    return {
        "id": row["id"],
        "kind": row["kind"],
        "created_at": row["created_at"],
        "session_id": row["session_id"],
        "content": row["content"],
    }


def _jspace(message: dict[str, Any]) -> dict[str, Any]:
    saved = message.get("jspace") if isinstance(message.get("jspace"), dict) else {}
    handle = str(saved.get("handle") or "")
    record_id = str(saved.get("record_id") or "")
    readout = None
    if HANDLE.fullmatch(handle):
        readout = _read_json(config.PROJECT / "reports" / "jspace" / handle)

    record = None
    try:
        with internals._connect() as connection:
            record = _record(connection, record_id, handle)
    except (FileNotFoundError, OSError, sqlite3.Error, RuntimeError):
        record = None

    found = bool(readout) or bool(record) or bool(saved)
    source = "store" if (readout or record) else ("conversation" if saved else "none")
    layers = saved.get("layers") if isinstance(saved.get("layers"), list) else None
    positions = saved.get("positions") if isinstance(saved.get("positions"), list) else None
    values: dict[str, Any] = {}
    if isinstance(readout, dict):
        values = {str(key): _slim(value) for key, value in readout.items()}
        if layers is None and isinstance(readout.get("layers"), list):
            layers = readout["layers"]
        if positions is None and isinstance(readout.get("positions"), list):
            positions = readout["positions"]
    elif saved:
        values = _slim({key: value for key, value in saved.items() if key not in {"handle"}})

    return {
        "found": found,
        "source": source,
        "line": "" if found else NO_JSPACE,
        "handle": handle or None,
        "record_id": (record or {}).get("id") or record_id or None,
        "record": record,
        "layers": _slim(layers) if layers else None,
        "positions": _slim(positions) if positions else None,
        "prompt_sha256": saved.get("prompt_sha256"),
        "input_sha256": saved.get("input_sha256"),
        "values": values,
    }


def _memory(message: dict[str, Any]) -> dict[str, Any]:
    saved = message.get("memory") if isinstance(message.get("memory"), dict) else {}
    pack_id = str(saved.get("pack_id") or "")
    evidence = saved.get("evidence") if isinstance(saved.get("evidence"), list) else []

    pack = None
    records: list[dict[str, Any]] = []
    try:
        with internals._connect() as connection:
            if pack_id:
                row = connection.execute(
                    "select id, query, created_at, budget, tokens, plan, confidence, sources,"
                    " rendered from evidence_pack where id = ?",
                    (pack_id,),
                ).fetchone()
                if row is not None:
                    sources = row["sources"]
                    try:
                        sources = json.loads(sources) if isinstance(sources, str) else sources
                    except ValueError:
                        sources = []
                    # The store writes the whole item map here, not a list of
                    # ids. Reading it as strings made every record lookup miss.
                    pack_items = [item for item in (sources or []) if isinstance(item, dict)]
                    source_ids = [
                        str(item.get("record_id")) for item in pack_items if item.get("record_id")
                    ][:40]
                    if not source_ids:
                        # An older pack row holds ids, not item maps.
                        source_ids = [
                            str(item)
                            for item in (sources or [])
                            if item and not isinstance(item, dict)
                        ][:40]
                    plan = row["plan"]
                    try:
                        plan = json.loads(plan) if isinstance(plan, str) else plan
                    except ValueError:
                        plan = {}
                    if source_ids:
                        marks = ",".join("?" for _ in source_ids)
                        rows = connection.execute(
                            "select id, kind, created_at, content from memory_record"
                            f" where id in ({marks})",
                            source_ids,
                        ).fetchall()
                        records = [
                            {
                                "id": item["id"],
                                "kind": item["kind"],
                                "created_at": item["created_at"],
                                "content": str(item["content"])[:MAX_RECORD_CHARS],
                            }
                            for item in rows
                        ]
                    pack = {
                        "id": row["id"],
                        "query": row["query"],
                        "created_at": row["created_at"],
                        "budget": row["budget"],
                        "tokens": row["tokens"],
                        "confidence": row["confidence"],
                        "sources": source_ids,
                        "items": [_slim(item) for item in pack_items[:MAX_EVIDENCE]],
                        "plan": _slim(plan or {}),
                        "rendered": str(row["rendered"] or "")[:MAX_PACK_CHARS],
                    }
    except (FileNotFoundError, OSError, sqlite3.Error, RuntimeError):
        pack = None

    slim_evidence = []
    for item in evidence[:MAX_EVIDENCE]:
        if not isinstance(item, dict):
            continue
        slim_evidence.append(
            {
                "record_id": item.get("record_id"),
                "kind": item.get("kind"),
                "quote": str(item.get("quote") or item.get("summary") or "")[:MAX_RECORD_CHARS],
                "confidence": item.get("confidence"),
                "channels": _slim(item.get("channels")),
                "source_ids": _slim(item.get("source_ids")),
                "truncated": item.get("truncated"),
            }
        )

    used = bool(saved.get("used"))
    found = bool(pack) or bool(slim_evidence) or used
    source = (
        "store"
        if pack
        else ("conversation" if slim_evidence else ("conversation" if used else "none"))
    )
    return {
        "found": found,
        "source": source,
        "line": "" if found else NO_MEMORY,
        "used": used,
        "pack_id": pack_id or None,
        "pack": pack,
        "items": saved.get("items"),
        "tokens": saved.get("tokens"),
        "budget": saved.get("budget"),
        "confidence": saved.get("confidence"),
        "evidence": slim_evidence,
        "records": records,
    }


def _graph_rows(edge_ids: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The edges a graph item cites, and the nodes at their ends.

    A graph evidence item's id is ``graph:<edge id>``, so the edge is the thing
    to read; its two ends are the nodes the panel shows.
    """

    if not edge_ids:
        return [], []
    marks = ",".join("?" for _ in edge_ids)

    def read(connection: sqlite3.Connection) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        edges = connection.execute(
            "select id, src, dst, relation, confidence, status from graph_edge"
            f" where id in ({marks})",
            edge_ids,
        ).fetchall()
        edge_rows = [dict(row) for row in edges]
        node_ids = sorted(
            {str(row["src"]) for row in edge_rows} | {str(row["dst"]) for row in edge_rows}
        )
        nodes = []
        if node_ids:
            node_marks = ",".join("?" for _ in node_ids)
            nodes = connection.execute(
                "select id, type, name, confidence, source_record from graph_node"
                f" where id in ({node_marks})",
                node_ids,
            ).fetchall()
        return [dict(row) for row in nodes], edge_rows

    try:
        with internals._connect() as connection:
            nodes, edges = read(connection)
    except (FileNotFoundError, OSError, sqlite3.Error, RuntimeError):
        return [], []
    if not nodes:
        # A turn written after the last copy is not in the snapshot yet; one
        # fresh copy makes the panel show this turn instead of the old store.
        try:
            internals.refresh()
            with internals._connect() as connection:
                nodes, edges = read(connection)
        except (FileNotFoundError, OSError, sqlite3.Error, RuntimeError):
            return [], []
    return nodes, edges


def _graph(message: dict[str, Any], memory: dict[str, Any]) -> dict[str, Any]:
    """What the knowledge graph returned for this turn."""

    pack = memory.get("pack") if isinstance(memory.get("pack"), dict) else None
    items = (pack or {}).get("items") or memory.get("evidence") or []
    graph_items = [item for item in items if isinstance(item, dict) and item.get("kind") == "graph"]
    edge_ids = [
        str(item.get("record_id"))[len("graph:") :]
        for item in graph_items
        if str(item.get("record_id") or "").startswith("graph:")
    ]
    nodes, edges = _graph_rows(edge_ids)
    found = bool(graph_items or nodes)
    counts = {
        "items": len(graph_items),
        "nodes": len(nodes),
        "edges": len(edges),
    }
    if found:
        line = ""
    elif not memory.get("used"):
        # A silent empty panel hides which of three things happened.
        line = NO_GRAPH_NO_MEMORY
    elif graph_items and not nodes:
        line = NO_GRAPH_MISSING_ROWS.format(items=len(graph_items))
    else:
        line = NO_GRAPH_NO_EDGES.format(items=len(items))
    return {
        "found": found,
        "line": line,
        "counts": counts,
        "items": [
            {
                "record_id": item.get("record_id"),
                "quote": str(item.get("quote") or "")[:MAX_RECORD_CHARS],
                "confidence": item.get("confidence"),
                "channels": _slim(item.get("channels")),
            }
            for item in graph_items[:MAX_EVIDENCE]
        ],
        "nodes": [_slim(node) for node in nodes[:MAX_EVIDENCE]],
        "edges": [_slim(edge) for edge in edges[:MAX_EVIDENCE]],
        "note": (
            "The graph is shared by every project: the store keeps one graph." if found else ""
        ),
    }


def _rag(message: dict[str, Any], memory: dict[str, Any]) -> dict[str, Any]:
    """The chunks Graph RAG retrieved for this turn, with the channel that found each one."""

    pack = memory.get("pack") if isinstance(memory.get("pack"), dict) else None
    items = (pack or {}).get("items") or memory.get("evidence") or []
    items = [item for item in items if isinstance(item, dict)]
    channels: dict[str, int] = {}
    for item in items:
        for channel in item.get("channels") or []:
            key = str(channel)
            channels[key] = channels.get(key, 0) + 1
    found = bool(items) or bool(pack)
    return {
        "found": found,
        "line": "" if found else NO_RAG,
        "query": (pack or {}).get("query") or None,
        "pack_id": (pack or {}).get("id") or memory.get("pack_id"),
        "tokens": (pack or {}).get("tokens") if pack else memory.get("tokens"),
        "budget": (pack or {}).get("budget") if pack else memory.get("budget"),
        "confidence": (pack or {}).get("confidence") if pack else memory.get("confidence"),
        "channels": channels,
        "items": [
            {
                "record_id": item.get("record_id"),
                "kind": item.get("kind"),
                "quote": str(item.get("quote") or item.get("summary") or "")[:MAX_RECORD_CHARS],
                "channels": _slim(item.get("channels")),
                "confidence": item.get("confidence"),
            }
            for item in items[:MAX_EVIDENCE]
        ],
        "plan": (pack or {}).get("plan") or {},
        "rendered": (pack or {}).get("rendered") or "",
    }


def turn_detail(conversation_id: str, index: int) -> dict[str, Any]:
    """The J-Space, memory, graph and Graph RAG facts for one answer."""

    data = chat.store.load(conversation_id)
    messages = data.get("messages") if isinstance(data.get("messages"), list) else []
    if not 0 <= index < len(messages):
        raise HTTPException(status_code=400, detail="message index is out of range")
    message = messages[index]
    role = message.get("role") if isinstance(message, dict) else None
    if not isinstance(message, dict) or role != "assistant":
        raise HTTPException(status_code=404, detail="that message is not an answer")
    # The panels show this turn, not the store as it was an hour ago. The copy
    # is a small file, and the live store is still only ever read.
    try:
        internals.refresh()
    except (FileNotFoundError, OSError, sqlite3.Error, RuntimeError):
        pass
    memory = _memory(message)
    return {
        "jspace": _jspace(message),
        "memory": memory,
        "graph": _graph(message, memory),
        "rag": _rag(message, memory),
    }


def project_graph(limit: int = 200) -> dict[str, Any]:
    """The graph as it is today, with one line saying it is not per project."""

    empty = {"nodes": 0, "edges": 0, "records": 0}
    try:
        payload = internals.graph(limit=limit)
    except (FileNotFoundError, OSError, sqlite3.Error, RuntimeError) as exc:
        return {
            "per_project": False,
            "line": SHARED_GRAPH,
            "counts": empty,
            "nodes": [],
            "edges": [],
            "error": f"memory snapshot unavailable: {exc}",
        }
    meta = payload.get("meta") or {}
    nodes = [
        {
            "id": item.get("id"),
            "type": item.get("type"),
            "name": item.get("name"),
            "confidence": item.get("confidence"),
            "degree": item.get("degree"),
        }
        for item in payload.get("nodes") or []
    ]
    edges = [
        {
            "src": item.get("src"),
            "dst": item.get("dst"),
            "relation": item.get("relation"),
            "status": item.get("status"),
            "confidence": item.get("confidence"),
        }
        for item in payload.get("edges") or []
    ]
    return {
        "per_project": False,
        "line": SHARED_GRAPH,
        "counts": {
            "nodes": int(meta.get("total_node_count") or len(nodes)),
            "edges": int(meta.get("total_edge_count") or len(edges)),
            "records": 0,
        },
        "nodes": nodes,
        "edges": edges,
        "meta": {
            "types": meta.get("types") or [],
            "relations": meta.get("relations") or [],
            "truncated": bool(meta.get("truncated")),
            "snapshot_taken_at": meta.get("snapshot_taken_at"),
        },
    }
