"""Piece C3: the Project panel's graph and Graph RAG routes.

The panel is client-side, so these tests check the two routes it reads: the
graph payload (shape, the shared-graph line, the empty case and a store that
cannot be read) and the Graph RAG trace (POST only, the header, a plain refusal
and no write to the live store).

No model, no network, no real store: ``internals.graph`` and
``rag_trace.trace`` are fakes, so every test is offline and fast.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import chatview, config, internals, site_graph  # noqa: E402
from app.main import app  # noqa: E402
from trainer import rag_trace  # noqa: E402

HEADERS = {"X-TrainWebsite": "1"}
SHARED = "The graph is shared by every project today"


@pytest.fixture()
def page() -> TestClient:
    return TestClient(app, raise_server_exceptions=False)


def _graph(nodes: int = 2, edges: int = 1) -> dict:
    node_rows = [
        {"id": f"nod_{index:016x}", "type": "component", "name": f"Node {index}", "confidence": 0.9, "degree": 1}
        for index in range(nodes)
    ]
    edge_rows = [
        {
            "src": f"nod_{index:016x}",
            "dst": f"nod_{index + 1:016x}",
            "relation": "uses",
            "status": "active",
            "confidence": 0.9,
        }
        for index in range(edges)
    ]
    return {
        "nodes": node_rows,
        "edges": edge_rows,
        "meta": {
            "total_node_count": nodes,
            "total_edge_count": edges,
            "types": ["component"],
            "relations": ["uses"],
            "truncated": False,
            "snapshot_taken_at": "2026-01-01T00:00:00+00:00",
        },
    }


# ------------------------------------------------------------------ the graph
def _payload() -> dict:
    return {
        "per_project": True,
        "project_id": "default",
        "shared": True,
        "all_projects": False,
        "line": "Project default plus the shared scope.",
        "counts": {"nodes": 2, "edges": 1, "records": 0},
        "nodes": _graph()["nodes"],
        "edges": _graph()["edges"],
        "meta": {"types": ["component"], "relations": ["uses"], "truncated": False},
    }


def test_the_graph_route_returns_nodes_edges_and_the_project_line(page, monkeypatch) -> None:
    monkeypatch.setattr(chatview.site_graph, "read_graph", lambda *args, **kwargs: _payload())
    reply = page.get("/api/chat/graph?project_id=default")
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["per_project"] is True and body["project_id"] == "default"
    assert "shared" in body["line"]
    assert body["counts"] == {"nodes": 2, "edges": 1, "records": 0}
    assert set(body["nodes"][0]) == {"id", "type", "name", "confidence", "degree"}
    assert body["edges"][0]["relation"] == "uses"
    assert body["meta"]["types"] == ["component"]


def test_a_graph_with_no_data_still_answers_with_the_project_line(page, monkeypatch) -> None:
    payload = _payload()
    payload.update({"nodes": [], "edges": []})
    monkeypatch.setattr(chatview.site_graph, "read_graph", lambda *args, **kwargs: payload)
    body = page.get("/api/chat/graph?project_id=default").json()
    assert body["nodes"] == [] and body["edges"] == []
    assert body["counts"]["nodes"] == 2 and body["counts"]["edges"] == 1
    assert "shared" in body["line"]


def test_a_store_that_cannot_be_read_says_so_and_does_not_raise(page, monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise OSError("no shard for this vector")

    monkeypatch.setattr(chatview.site_graph, "read_graph", broken)
    reply = page.get("/api/chat/graph?project_id=default")
    assert reply.status_code == 503
    assert "memory snapshot unavailable" in reply.json()["detail"]


def test_the_graph_route_refuses_a_limit_outside_its_range(page) -> None:
    assert page.get("/api/chat/graph", params={"limit": 0}).status_code == 422
    assert page.get("/api/chat/graph", params={"limit": 501}).status_code == 422


# --------------------------------------------------------------- the RAG trace
def _trace() -> dict:
    return {
        "trace_id": "abc123",
        "query": "what is the memory fabric",
        "budget": "standard",
        "seeds": [
            {
                "record_id": "rec_1",
                "kind": "semantic",
                "score": 0.87,
                "channels": ["lexical"],
                "confidence": 0.8,
                "excerpt": "Memory Fabric is the store.",
                "used": True,
                "position": 1,
            }
        ],
        "walk": {
            "graph_items": [
                {
                    "item_id": "nod_1",
                    "kind": "edge",
                    "hop": 1,
                    "relation": "uses",
                    "src": "nod_1",
                    "dst": "nod_2",
                    "src_name": "Memory Fabric",
                    "dst_name": "Bubba AI",
                    "confidence": 0.9,
                }
            ]
        },
        "pack": {
            "items": 3,
            "graph_items": 1,
            "tokens": 900,
            "max_tokens": 2000,
            "confidence": 0.75,
        },
        "timings_ms": {"retrieve": 12.5},
        "warnings": [],
    }


def test_the_rag_preview_returns_the_trace(page, monkeypatch) -> None:
    monkeypatch.setattr(rag_trace, "trace", lambda *args, **kwargs: _trace())
    reply = page.post("/api/internals/rag/trace", headers=HEADERS, json={"query": "memory"})
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["seeds"][0]["used"] is True
    assert body["walk"]["graph_items"][0]["relation"] == "uses"
    assert body["pack"]["tokens"] == 900


def test_the_rag_preview_is_post_only(page) -> None:
    # The static mount at "/" answers a GET with 404; either way it is not a read.
    assert page.get("/api/internals/rag/trace").status_code in (404, 405)


def test_the_rag_preview_needs_the_header(page) -> None:
    reply = page.post("/api/internals/rag/trace", json={"query": "memory"})
    assert reply.status_code == 403


def test_a_missing_store_is_a_plain_404(page, monkeypatch) -> None:
    def missing(*args, **kwargs):
        raise FileNotFoundError("store/memory.sqlite3 is missing")

    monkeypatch.setattr(rag_trace, "trace", missing)
    reply = page.post("/api/internals/rag/trace", headers=HEADERS, json={"query": "memory"})
    assert reply.status_code == 404
    assert "missing" in reply.json()["detail"]


def test_a_failed_preview_writes_nothing_to_the_store(page, monkeypatch) -> None:
    store = Path(config.PROJECT) / "store" / "memory.sqlite3"
    before = (store.stat().st_size, store.stat().st_mtime_ns) if store.is_file() else None

    def broken(*args, **kwargs):
        raise RuntimeError("the copy could not be opened")

    monkeypatch.setattr(rag_trace, "trace", broken)
    reply = page.post("/api/internals/rag/trace", headers=HEADERS, json={"query": "memory"})
    assert reply.status_code == 503
    assert "could not read the store copy" in reply.json()["detail"]

    after = (store.stat().st_size, store.stat().st_mtime_ns) if store.is_file() else None
    assert after == before


def test_the_panel_asks_for_the_graph_and_the_trace_only(page) -> None:
    """The two routes the panel reads are GET (graph) and POST (trace)."""

    paths = {route.path for route in app.routes}
    assert "/api/chat/graph" in paths
    assert "/api/internals/rag/trace" in paths
    # No route of this piece writes the graph or the store.
    assert not any("graph" in path and "write" in path for path in paths)
    assert chatview.SHARED_GRAPH.startswith(SHARED)
