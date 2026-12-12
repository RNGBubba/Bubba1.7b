"""What the Chat page reads back for a saved answer (read-only).

The page streams its J-Space and memory panels live, and that is lost on a
reload. These tests check the two read routes that bring them back from the
store, and that a missing store or a missing record degrades to one plain line.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

TRAINWEBSITE = Path(__file__).resolve().parent.parent
if str(TRAINWEBSITE) not in sys.path:
    sys.path.insert(0, str(TRAINWEBSITE))

from app import chat, config, internals  # noqa: E402
from app.main import app  # noqa: E402

ROOT = TRAINWEBSITE.parent
SCHEMA = ROOT / "bubba" / "cognition" / "memory" / "schema.sql"
HANDLE = "0123456789abcdef.json"
RECORD_ID = "rec_0123456789abcdef"
PACK_ID = "evp_0123456789abcdef"


def _insert(connection: sqlite3.Connection) -> None:
    connection.execute(
        "insert into memory_record (id, kind, session_id, created_at, updated_at, content,"
        " content_hash) values (?,?,?,?,?,?,?)",
        (
            RECORD_ID,
            "semantic",
            "ses_test",
            "2026-12-09T10:00:00Z",
            "2026-12-09T10:00:00Z",
            "The owner wants short answers with a source.",
            "hash",
        ),
    )
    connection.execute(
        "insert into evidence_pack (id, query, created_at, budget, tokens, plan, sources,"
        " confidence, rendered) values (?,?,?,?,?,?,?,?,?)",
        (
            PACK_ID,
            "how long should answers be?",
            "2026-12-09T10:00:01Z",
            "standard",
            12,
            "{}",
            json.dumps([RECORD_ID]),
            0.9,
            '<evidence_pack query="how long should answers be?"></evidence_pack>',
        ),
    )
    connection.commit()


@pytest.fixture()
def page(tmp_path, monkeypatch):
    project = tmp_path
    data = project / "TrainWebsite" / "data"
    store = project / "store"
    (store / "raw").mkdir(parents=True)
    (store / "vectors").mkdir()
    (data / "chat").mkdir(parents=True)
    (project / "reports" / "jspace").mkdir(parents=True)
    connection = sqlite3.connect(store / "memory.sqlite3")
    connection.executescript(SCHEMA.read_text(encoding="utf-8"))
    _insert(connection)
    connection.close()

    monkeypatch.setattr(config, "PROJECT", project)
    monkeypatch.setattr(config, "DATA", data)
    monkeypatch.setattr(chat, "CHAT_DIR", data / "chat")

    (project / "reports" / "jspace" / HANDLE).write_text(
        json.dumps(
            {
                "layers": [1, 3, 12, 24, 33],
                "positions": [0, 1],
                "gates": {"liquid": [1.0, 1.0, 1.0, 1.0]},
                "routing": [0.5] * 20,
                "prompt_sha256": "abc",
            }
        ),
        encoding="utf-8",
    )

    created = chat.store.create("panels")
    messages = [
        {"role": "user", "content": "how long should answers be?"},
        {
            "role": "assistant",
            "content": "Short, with a source.",
            "jspace": {
                "handle": HANDLE,
                "record_id": RECORD_ID,
                "layers": [1, 3, 12, 24, 33],
                "positions": [0],
            },
            "memory": {
                "used": True,
                "pack_id": PACK_ID,
                "items": 1,
                "tokens": 12,
                "budget": "standard",
                "confidence": 0.9,
                "evidence": [
                    {"record_id": RECORD_ID, "kind": "semantic", "quote": "short answers"}
                ],
            },
        },
        {"role": "user", "content": "and the source?"},
        {"role": "assistant", "content": "no memory this time"},
    ]
    chat.store.save(created["id"], "panels", messages)
    client = TestClient(app, raise_server_exceptions=False)
    return client, created["id"]


def test_jspace_comes_back_from_the_readout_file_and_is_slimmed(page) -> None:
    client, cid = page
    reply = client.get(f"/api/chat/turns/{cid}/1")
    assert reply.status_code == 200, reply.text
    data = reply.json()["jspace"]
    assert data["found"] is True
    assert data["source"] == "store"
    assert data["handle"] == HANDLE
    assert data["layers"] == [1, 3, 12, 24, 33]
    # 20 values come back as 8 plus a count, never as the full array.
    assert data["values"]["routing"][:2] == [0.5, 0.5]
    assert len(data["values"]["routing"]) == 9
    assert data["values"]["routing"][-1] == "… 20 values"
    assert data["record"]["id"] == RECORD_ID


def test_a_missing_jspace_says_so_in_one_line(page) -> None:
    client, cid = page
    data = client.get(f"/api/chat/turns/{cid}/3").json()["jspace"]
    assert data["found"] is False
    assert data["source"] == "none"
    assert data["line"] == "This answer has no J-Space record."
    assert data["values"] == {}


def test_memory_comes_back_from_the_store_with_record_text(page) -> None:
    client, cid = page
    data = client.get(f"/api/chat/turns/{cid}/1").json()["memory"]
    assert data["found"] is True
    assert data["source"] == "store"
    assert data["pack"]["id"] == PACK_ID
    assert "how long" in data["pack"]["query"]
    assert data["pack"]["sources"] == [RECORD_ID]
    assert data["records"][0]["id"] == RECORD_ID
    assert "short answers" in data["records"][0]["content"]
    assert data["evidence"][0]["record_id"] == RECORD_ID


def test_a_missing_memory_says_so_in_one_line(page) -> None:
    client, cid = page
    data = client.get(f"/api/chat/turns/{cid}/3").json()["memory"]
    assert data["found"] is False
    assert data["line"] == "This answer used no memory."
    assert data["records"] == []


def test_unknown_conversation_is_404(page) -> None:
    client, _ = page
    assert client.get("/api/chat/turns/ffffffffffff/0").status_code == 404


def test_a_user_message_is_404(page) -> None:
    client, cid = page
    assert client.get(f"/api/chat/turns/{cid}/0").status_code == 404


def test_an_index_out_of_range_is_400(page) -> None:
    client, cid = page
    assert client.get(f"/api/chat/turns/{cid}/99").status_code == 400


def test_the_graph_is_reported_as_project_scoped(page) -> None:
    client, _ = page
    reply = client.get("/api/chat/graph?project_id=default")
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["per_project"] is True
    assert body["project_id"] == "default"
    assert body["shared"] is True
    assert "shared" in body["line"]
    assert isinstance(body["nodes"], list) and isinstance(body["edges"], list)


def test_the_graph_returns_nodes_and_edges_when_the_store_has_them(page) -> None:
    client, _ = page
    store = config.PROJECT / "store" / "memory.sqlite3"
    connection = sqlite3.connect(store)
    now = "2026-12-09T10:00:02Z"
    connection.execute(
        "insert into graph_node (id, type, name, name_key, created_at, updated_at)"
        " values (?,?,?,?,?,?)",
        ("nd_1", "model", "Bubba", "bubba", now, now),
    )
    connection.execute(
        "insert into graph_node (id, type, name, name_key, created_at, updated_at)"
        " values (?,?,?,?,?,?)",
        ("nd_2", "component", "memory", "memory", now, now),
    )
    connection.execute(
        "insert into graph_edge (id, src, dst, relation, created_at) values (?,?,?,?,?)",
        ("ed_1", "nd_1", "nd_2", "uses", now),
    )
    connection.commit()
    connection.close()
    internals.refresh()
    body = client.get("/api/chat/graph?project_id=default").json()
    assert {node["id"] for node in body["nodes"]} == {"nd_1", "nd_2"}
    assert body["edges"][0]["relation"] == "uses"
    assert body["per_project"] is True and body["project_id"] == "default"


# --- the four panels: Memory, Graph, Graph RAG, J-Space ----------------------
NODE_A = "nod_aaaaaaaaaaaaaaaa"
NODE_B = "nod_bbbbbbbbbbbbbbbb"


def _add_graph(store: Path) -> None:
    with sqlite3.connect(store) as connection:
        for node_id, name in ((NODE_A, "Answers"), (NODE_B, "Sources")):
            connection.execute(
                "insert into graph_node (id, type, name, name_key, created_at, updated_at)"
                " values (?,?,?,?,?,?)",
                (
                    node_id,
                    "concept",
                    name,
                    name.lower(),
                    "2026-12-09T10:00:00Z",
                    "2026-12-09T10:00:00Z",
                ),
            )
        connection.execute(
            "insert into graph_edge (id, src, dst, relation, created_at) values (?,?,?,?,?)",
            ("edg_aaaaaaaaaaaaaaaa", NODE_A, NODE_B, "needs", "2026-12-09T10:00:01Z"),
        )
        connection.commit()


def _graph_conversation(store: Path) -> str:
    _add_graph(store)
    created = chat.store.create("graph turn")
    chat.store.save(
        created["id"],
        "graph turn",
        [
            {"role": "user", "content": "what does the graph hold?"},
            {
                "role": "assistant",
                "content": "Two nodes.",
                "memory": {
                    "used": True,
                    "pack_id": PACK_ID,
                    "items": 1,
                    "tokens": 5,
                    "budget": "standard",
                    "evidence": [
                        {
                            # A graph item cites an edge: graph:<edge id>.
                            "record_id": "graph:edg_aaaaaaaaaaaaaaaa",
                            "kind": "graph",
                            "quote": "Answers need sources.",
                            "channels": ["graph"],
                        }
                    ],
                },
            },
        ],
    )
    return created["id"]


def test_the_graph_panel_returns_the_nodes_of_the_turn(page) -> None:
    client, _ = page
    cid = _graph_conversation(config.PROJECT / "store" / "memory.sqlite3")
    data = client.get(f"/api/chat/turns/{cid}/1").json()["graph"]
    assert data["found"] is True
    assert data["counts"] == {"items": 1, "nodes": 2, "edges": 1}
    assert data["items"][0]["quote"] == "Answers need sources."
    names = sorted(node["name"] for node in data["nodes"])
    assert names == ["Answers", "Sources"]
    assert data["edges"][0]["relation"] == "needs"


def test_the_graph_panel_says_so_when_there_was_nothing(page) -> None:
    client, cid = page
    data = client.get(f"/api/chat/turns/{cid}/3").json()["graph"]
    assert data["found"] is False
    # An empty panel must name its reason; three cases can end here.
    assert (
        "without a memory pack" in data["line"]
        or "no graph edges" in data["line"]
        or "not in the graph store" in data["line"]
    )
    assert data["nodes"] == []


def test_the_rag_panel_returns_the_pack_and_the_channels(page) -> None:
    client, _ = page
    cid = _graph_conversation(config.PROJECT / "store" / "memory.sqlite3")
    data = client.get(f"/api/chat/turns/{cid}/1").json()["rag"]
    assert data["found"] is True
    assert data["pack_id"] == PACK_ID
    assert data["budget"] == "standard"
    assert data["items"][0]["record_id"] == "graph:edg_aaaaaaaaaaaaaaaa"
    assert data["channels"] == {"graph": 1}


def test_the_rag_panel_says_so_when_nothing_was_retrieved(page) -> None:
    client, cid = page
    data = client.get(f"/api/chat/turns/{cid}/3").json()["rag"]
    assert data["found"] is False
    assert data["line"] == "Graph RAG retrieved nothing for this turn."
    assert data["items"] == []


def test_a_pack_that_stores_item_maps_still_resolves_its_records(page) -> None:
    # The live store writes the whole item map into evidence_pack.sources; the
    # old reader turned each map into a string and found no record at all.
    client, _ = page
    store = config.PROJECT / "store" / "memory.sqlite3"
    with sqlite3.connect(store) as connection:
        connection.execute(
            "update evidence_pack set sources = ? where id = ?",
            (
                json.dumps(
                    [{"record_id": RECORD_ID, "kind": "semantic", "quote": "short answers"}]
                ),
                PACK_ID,
            ),
        )
        connection.commit()
    created = chat.store.create("item maps")
    chat.store.save(
        created["id"],
        "item maps",
        [
            {"role": "user", "content": "how long?"},
            {
                "role": "assistant",
                "content": "Short.",
                "memory": {"used": True, "pack_id": PACK_ID, "items": 1, "tokens": 12},
            },
        ],
    )
    data = client.get(f"/api/chat/turns/{created['id']}/1").json()["memory"]
    assert data["pack"]["sources"] == [RECORD_ID]
    assert data["records"][0]["id"] == RECORD_ID
    assert data["pack"]["items"][0]["record_id"] == RECORD_ID
