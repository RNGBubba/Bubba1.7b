"""Project scope on the site graph, records and pages, without a model."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import chatview, config, site_api
from app.main import app

HEADERS = {"X-TrainWebsite": "1"}


def _store_copy(tmp_path: Path) -> Path:
    source = config.PROJECT / "store" / "memory.sqlite3"
    target = tmp_path / "memory.sqlite3"
    src = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()

    now = "2026-12-12T00:00:00Z"
    with sqlite3.connect(target) as connection:
        for node_id, project, name in (
            ("nod_scope_alpha", "alpha", "Beacon"),
            ("nod_scope_beta", "beta", "Beacon"),
            ("nod_scope_shared", "shared", "Shared Beacon"),
        ):
            connection.execute(
                "INSERT INTO graph_node (id, project_id, type, name, name_key, created_at, updated_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (node_id, project, "component", name, name.casefold().replace(" ", "-"), now, now),
            )
        for edge_id, project, src_id, dst_id in (
            ("ed_scope_alpha", "alpha", "nod_scope_alpha", "nod_scope_shared"),
            ("ed_scope_beta", "beta", "nod_scope_beta", "nod_scope_shared"),
        ):
            connection.execute(
                "INSERT INTO graph_edge (id, project_id, src, dst, relation, status, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (edge_id, project, src_id, dst_id, "uses", "active", now),
            )
        for record_id, project in (
            ("rec_scope_alpha", "alpha"),
            ("rec_scope_beta", "beta"),
            ("rec_scope_shared", "shared"),
        ):
            connection.execute(
                "INSERT INTO memory_record (id, project_id, kind, created_at, updated_at, content, content_hash)"
                " VALUES (?,?,?,?,?,?,?)",
                (record_id, project, "semantic", now, now, f"text {record_id}", record_id),
            )
        connection.commit()
    return target


@pytest.fixture()
def scoped(tmp_path: Path, monkeypatch):
    path = _store_copy(tmp_path)
    monkeypatch.setattr(site_api, "_memory_path", lambda: path)
    monkeypatch.setattr(chatview.internals, "ensure_shadow", lambda: path)
    with TestClient(app) as client:
        yield client, path


def test_the_graph_requires_one_scope_and_keeps_admin_explicit(scoped) -> None:
    client, _ = scoped
    missing = client.get("/api/v2/memory/graph")
    assert missing.status_code == 400, missing.text
    assert missing.json()["error"]["message"] == (
        "project_id is required; pass all_projects=true only for an explicit whole-store admin read"
    )
    both = client.get("/api/v2/memory/graph?project_id=alpha&all_projects=true")
    assert both.status_code == 400
    admin = client.get("/api/v2/memory/graph?all_projects=true&limit=200")
    assert admin.status_code == 200, admin.text
    body = admin.json()
    assert body["per_project"] is False and body["all_projects"] is True
    assert body["line"] == "All projects (admin view)."
    assert {"nod_scope_alpha", "nod_scope_beta", "nod_scope_shared"} <= {node["id"] for node in body["nodes"]}


def test_alpha_and_beta_are_split_and_shared_reaches_both(scoped) -> None:
    client, _ = scoped
    alpha = client.get("/api/v2/memory/graph?project_id=alpha&limit=200").json()
    beta = client.get("/api/v2/memory/graph?project_id=beta&limit=200").json()
    shared = client.get("/api/v2/memory/graph?project_id=shared&limit=200").json()

    assert alpha["per_project"] is True and alpha["project_id"] == "alpha" and alpha["shared"] is True
    assert alpha["line"] == "Project alpha plus the shared scope."
    assert {node["id"] for node in alpha["nodes"]} == {"nod_scope_alpha", "nod_scope_shared"}
    assert {node["id"] for node in beta["nodes"]} == {"nod_scope_beta", "nod_scope_shared"}
    assert {node["id"] for node in shared["nodes"]} == {"nod_scope_shared"}
    assert alpha["counts"] == {"nodes": 2, "edges": 1, "records": 2}
    assert beta["counts"] == {"nodes": 2, "edges": 1, "records": 2}
    assert shared["counts"] == {"nodes": 1, "edges": 0, "records": 1}
    assert alpha["nodes"][0]["degree"] == 1
    assert not any(node["id"] == "nod_scope_beta" for node in alpha["nodes"])
    assert all(edge["src"].startswith("nod_scope_alpha") for edge in alpha["edges"])


def test_records_and_project_counts_match_the_store(scoped) -> None:
    client, path = scoped
    alpha = client.get("/api/v2/memory/records?project_id=alpha&limit=50").json()
    projects = client.get("/api/v2/memory/projects").json()
    with sqlite3.connect(path) as connection:
        database_alpha = connection.execute(
            "SELECT COUNT(*) FROM memory_record WHERE project_id IN ('alpha','shared')"
            " AND tombstoned = 0 AND status != 'tombstoned'"
        ).fetchone()[0]
        database_own = connection.execute(
            "SELECT COUNT(*) FROM memory_record WHERE project_id = 'alpha'"
            " AND tombstoned = 0 AND status != 'tombstoned'"
        ).fetchone()[0]
    assert alpha["total"] == database_alpha == 2
    assert alpha["project_id"] == "alpha" and alpha["shared"] is True
    assert {item["id"] for item in alpha["items"]} == {"rec_scope_alpha", "rec_scope_shared"}
    rows = {item["id"]: item["records"] for item in projects["items"]}
    assert rows["alpha"] == database_own == 1
    assert rows["shared"] == 1


def test_both_graph_routes_follow_the_same_scope(scoped) -> None:
    client, _ = scoped
    old = client.get("/api/chat/graph?project_id=alpha&limit=200")
    assert old.status_code == 200, old.text
    body = old.json()
    assert body["per_project"] is True and body["project_id"] == "alpha"
    assert {node["id"] for node in body["nodes"]} == {"nod_scope_alpha", "nod_scope_shared"}
    both = client.get("/api/chat/graph?project_id=alpha&all_projects=true")
    assert both.status_code == 400, both.text
    admin = client.get("/api/chat/graph?all_projects=true&limit=200")
    assert admin.status_code == 200, admin.text
    assert admin.json()["line"] == "All projects (admin view)."
    bad_limit = client.get("/api/chat/graph?project_id=alpha&limit=0")
    assert bad_limit.status_code in (400, 422), bad_limit.text
    missing = client.get("/api/chat/graph")
    assert missing.status_code == 400
    assert missing.json()["detail"] == (
        "project_id is required; pass all_projects=true only for an explicit whole-store admin read"
    )


def test_a_snapshot_error_is_503_and_never_whole_store(tmp_path: Path, monkeypatch) -> None:
    broken = tmp_path / "broken.sqlite3"
    broken.write_bytes(b"this is not sqlite")
    monkeypatch.setattr(site_api, "_memory_path", lambda: broken)
    monkeypatch.setattr(chatview.internals, "ensure_shadow", lambda: broken)
    with TestClient(app) as client:
        new = client.get("/api/v2/memory/graph?project_id=alpha")
        old = client.get("/api/chat/graph?project_id=alpha")
    assert new.status_code == 503, new.text
    assert old.status_code == 503, old.text
    assert "All projects" not in new.json()["error"]["message"]


def test_the_page_shows_the_chosen_project_and_chat_passes_it() -> None:
    pages = (config.WEB / "site" / "pages.js").read_text(encoding="utf-8")
    assert 'id="memory-project"' in pages
    assert "B.memoryProject" in pages
    assert "A turn sees its own project plus shared records and never another project's." in pages
    assert "No nodes in project ${project} or shared." in pages
    assert "project_id: B.chatState.project" in pages
    assert "next turn project ${B.esc(projectLabel)}" in pages
    assert "Next turn uses Project shared only" in pages
    assert "This turn ran as ${B.esc(label)}" in pages
    assert "Project: unknown, saved before projects." in pages
    assert "message.project_id" in pages
    assert "The record count could not be read; no count is claimed." in pages
    assert "No project records will be read" in pages
    # The project is resolved before the graph or record request, so a stale
    # localStorage value cannot fetch another project and show 0.
    assert pages.index("const project = known.has(requested)") < pages.index(
        "B.api('/memory/graph?limit=200&project_id=' + encodeURIComponent(project))"
    )


def test_chat_save_records_the_turn_project(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(site_api, "_chat_path", lambda session_id: tmp_path / f"{session_id}.json")
    record = {"id": "chat_scope_test", "messages": []}
    answer = site_api._chat_save(
        record,
        [{"role": "user", "content": "hello"}],
        "hello",
        project_id="alpha",
    )
    assert answer["project_id"] == "alpha"
    assert record["messages"][-1]["project_id"] == "alpha"


def test_chat_prepare_keeps_the_turn_project(monkeypatch) -> None:
    monkeypatch.setattr(site_api, "serve_status", lambda: {
        "running": True,
        "engine": "llamacpp",
        "model_id": "m1",
        "port": 8000,
        "context": 8192,
        "health": {"status": "ok", "memory_available": False, "memory_reason": "test"},
    })
    prepared = site_api._chat_prepare(
        {"messages": []},
        {"content": "hello", "memory": False, "project_id": "alpha"},
    )
    assert prepared["project_id"] == "alpha"
    with pytest.raises(site_api.SiteError) as refused:
        site_api._chat_prepare(
            {"messages": []},
            {"content": "hello", "memory": False, "project_id": "NOT VALID"},
        )
    assert refused.value.code == "invalid_project"
