"""Per-project memory: a project cannot read another project's rows.

These tests are written before the project columns and filters exist. The
first run must fail; the same cases then prove that records, facts, graph rows
and procedures stay inside one project while the shared scope reaches every
project.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from bubba.config import ProjectPaths
from bubba.cognition.memory.api import MemoryFabric
from bubba.cognition.memory.config import DEFAULT_PROJECT, SHARED_PROJECT, MemoryConfig
from bubba.cognition.memory.db import SCHEMA_VERSION, connect, table_counts
from bubba.serving.memory import MemoryReader, build_block


@pytest.fixture()
def fabric(tmp_path: Path):
    instance = MemoryFabric(MemoryConfig.from_paths(ProjectPaths.from_env(tmp_path)))
    try:
        yield instance
    finally:
        instance.close()


def _observe(fabric: MemoryFabric, text: str, project: str, **kwargs):
    return fabric.observe(text, kind="semantic", project_id=project, **kwargs)


def test_identical_words_in_two_projects_stay_separate(fabric: MemoryFabric) -> None:
    text = "The launch code is blue and the key is in the drawer."
    alpha = _observe(fabric, text, "alpha")
    beta = _observe(fabric, text, "beta")
    assert alpha["record_id"] != beta["record_id"]
    assert alpha["duplicate"] is False
    assert beta["duplicate"] is False

    alpha_records = fabric.records.list_records(project_id="alpha")
    beta_records = fabric.records.list_records(project_id="beta")
    assert [row["id"] for row in alpha_records] == [alpha["record_id"]]
    assert [row["id"] for row in beta_records] == [beta["record_id"]]
    assert alpha["record_id"] not in [row["id"] for row in beta_records]
    assert beta["record_id"] not in [row["id"] for row in alpha_records]


def test_a_search_in_one_project_cannot_return_another_project(
    fabric: MemoryFabric,
) -> None:
    alpha = _observe(fabric, "The shared phrase is lighthouse and the answer is A.", "alpha")
    beta = _observe(fabric, "The shared phrase is lighthouse and the answer is B.", "beta")
    alpha_hits = fabric.search("shared phrase lighthouse", project_id="alpha")
    beta_hits = fabric.search("shared phrase lighthouse", project_id="beta")
    alpha_ids = {hit["record_id"] for hit in alpha_hits}
    beta_ids = {hit["record_id"] for hit in beta_hits}
    assert alpha["record_id"] in alpha_ids
    assert beta["record_id"] not in alpha_ids
    assert beta["record_id"] in beta_ids
    assert alpha["record_id"] not in beta_ids


def test_a_graph_walk_stays_inside_its_project(fabric: MemoryFabric) -> None:
    alpha = _observe(
        fabric,
        "Atlas uses the alpha beacon.",
        "alpha",
        entities=[{"name": "Atlas", "type": "system"}],
        relations=[{"src": "Atlas", "dst": "alpha beacon", "relation": "uses"}],
    )
    beta = _observe(
        fabric,
        "Atlas uses the beta beacon.",
        "beta",
        entities=[{"name": "Atlas", "type": "system"}],
        relations=[{"src": "Atlas", "dst": "beta beacon", "relation": "uses"}],
    )
    alpha_node = fabric.graph.resolve("Atlas", "system", project_id="alpha")
    beta_node = fabric.graph.resolve("Atlas", "system", project_id="beta")
    assert alpha_node and beta_node and alpha_node != beta_node

    alpha_walk = fabric.graph.traverse([alpha_node], max_hops=2, project_id="alpha")
    beta_walk = fabric.graph.traverse([beta_node], max_hops=2, project_id="beta")
    alpha_walk_ids = {node["id"] for node in alpha_walk["nodes"]}
    beta_walk_ids = {node["id"] for node in beta_walk["nodes"]}
    assert alpha_node in alpha_walk_ids
    assert beta_node not in alpha_walk_ids
    assert beta_node in beta_walk_ids
    assert alpha_node not in beta_walk_ids
    assert alpha["record_id"] != beta["record_id"]


def test_a_fact_lookup_is_project_scoped(fabric: MemoryFabric) -> None:
    alpha = _observe(
        fabric,
        "The local color is teal.",
        "alpha",
        facts=[{"subject": "local color", "predicate": "is", "object": "teal"}],
    )
    beta = _observe(
        fabric,
        "The local color is teal.",
        "beta",
        facts=[{"subject": "local color", "predicate": "is", "object": "teal"}],
    )
    alpha_facts = fabric.assertions(alpha["record_id"], project_id="alpha")
    beta_facts = fabric.assertions(beta["record_id"], project_id="beta")
    assert alpha_facts
    assert beta_facts
    assert {fact["id"] for fact in alpha_facts} != {fact["id"] for fact in beta_facts}
    assert all(fact["project_id"] == "alpha" for fact in alpha_facts)
    assert all(fact["project_id"] == "beta" for fact in beta_facts)


def test_a_procedure_does_not_fire_in_another_project(fabric: MemoryFabric) -> None:
    trigger = "How do I close the local project ledger?"
    alpha = fabric.save_procedure(
        "Close the alpha ledger",
        ["Use the alpha key."],
        task=trigger,
        outcome="success",
        trigger=trigger,
        project_id="alpha",
    )
    beta = fabric.save_procedure(
        "Close the beta ledger",
        ["Use the beta key."],
        task=trigger,
        outcome="success",
        trigger=trigger,
        project_id="beta",
    )
    alpha_hits = fabric.search(trigger, project_id="alpha")
    beta_hits = fabric.search(trigger, project_id="beta")
    alpha_ids = {hit["record_id"] for hit in alpha_hits}
    beta_ids = {hit["record_id"] for hit in beta_hits}
    assert alpha["record_id"] in alpha_ids
    assert beta["record_id"] not in alpha_ids
    assert beta["record_id"] in beta_ids
    assert alpha["record_id"] not in beta_ids


def test_a_shared_procedure_reaches_every_project(fabric: MemoryFabric) -> None:
    trigger = "Which shared procedure closes the ledger?"
    alpha = fabric.save_procedure(
        "Alpha ledger close",
        ["Use alpha."],
        task=trigger,
        outcome="success",
        trigger=trigger,
        project_id="alpha",
    )
    beta = fabric.save_procedure(
        "Beta ledger close",
        ["Use beta."],
        task=trigger,
        outcome="success",
        trigger=trigger,
        project_id="beta",
    )
    shared = fabric.save_procedure(
        "Shared standing ledger close",
        ["Use the shared rule."],
        task=trigger,
        outcome="success",
        trigger=trigger,
        project_id=SHARED_PROJECT,
    )
    alpha_ids = {
        hit["record_id"] for hit in fabric.search(trigger, project_id="alpha")
    }
    beta_ids = {hit["record_id"] for hit in fabric.search(trigger, project_id="beta")}
    assert shared["record_id"] in alpha_ids
    assert shared["record_id"] in beta_ids
    assert alpha["record_id"] in alpha_ids and beta["record_id"] not in alpha_ids
    assert beta["record_id"] in beta_ids and alpha["record_id"] not in beta_ids


def test_a_derived_associative_record_keeps_the_edge_project(fabric: MemoryFabric) -> None:
    _observe(
        fabric,
        "Alpha derived proof links the alpha relay.",
        "alpha",
        entities=[{"name": "Derived Relay", "type": "system"}],
        relations=[{"src": "Derived Relay", "dst": "alpha relay", "relation": "links"}],
    )
    result = fabric.derive_associative()
    assert result["created"] >= 1
    alpha_ids = {
        row["id"]
        for row in fabric.records.list_records(project_id="alpha")
        if (row.get("meta") or {}).get("derived")
    }
    default_ids = {
        row["id"]
        for row in fabric.records.list_records(project_id="default")
        if (row.get("meta") or {}).get("derived")
    }
    beta_ids = {
        row["id"]
        for row in fabric.records.list_records(project_id="beta")
        if (row.get("meta") or {}).get("derived")
    }
    assert alpha_ids
    assert not default_ids
    assert not beta_ids


def test_low_level_record_list_requires_an_explicit_project_scope(
    fabric: MemoryFabric,
) -> None:
    alpha = _observe(fabric, "Low-level alpha record.", "alpha")
    beta = _observe(fabric, "Low-level beta record.", "beta")
    with pytest.raises(ValueError, match="all_projects"):
        fabric.records.list_records()
    with pytest.raises(ValueError, match="not both"):
        fabric.records.list_records(project_id="alpha", all_projects=True)
    alpha_ids = {row["id"] for row in fabric.records.list_records(project_id="alpha")}
    all_ids = {
        row["id"] for row in fabric.records.list_records(all_projects=True)
    }
    assert alpha["record_id"] in alpha_ids
    assert beta["record_id"] not in alpha_ids
    assert {alpha["record_id"], beta["record_id"]} <= all_ids


def test_low_level_graph_node_requires_an_explicit_project_scope(
    fabric: MemoryFabric,
) -> None:
    alpha_id = fabric.graph.upsert_node("concept", "Low-level alpha node", project_id="alpha")
    beta_id = fabric.graph.upsert_node("concept", "Low-level beta node", project_id="beta")
    with pytest.raises(ValueError, match="all_projects"):
        fabric.graph.node(beta_id)
    with pytest.raises(ValueError, match="not both"):
        fabric.graph.node(beta_id, project_id="alpha", all_projects=True)
    assert fabric.graph.node(beta_id, project_id="alpha") is None
    assert fabric.graph.node(alpha_id, project_id="alpha")["id"] == alpha_id
    assert fabric.graph.node(beta_id, all_projects=True)["id"] == beta_id


def test_low_level_graph_edges_require_an_explicit_project_scope(
    fabric: MemoryFabric,
) -> None:
    alpha_a = fabric.graph.upsert_node("concept", "Alpha edge A", project_id="alpha")
    alpha_b = fabric.graph.upsert_node("concept", "Alpha edge B", project_id="alpha")
    beta_a = fabric.graph.upsert_node("concept", "Beta edge A", project_id="beta")
    beta_b = fabric.graph.upsert_node("concept", "Beta edge B", project_id="beta")
    alpha_edge = fabric.graph.add_edge(alpha_a, alpha_b, "links", project_id="alpha")
    beta_edge = fabric.graph.add_edge(beta_a, beta_b, "links", project_id="beta")
    with pytest.raises(ValueError, match="all_projects"):
        fabric.graph.edges()
    with pytest.raises(ValueError, match="not both"):
        fabric.graph.edges(project_id="alpha", all_projects=True)
    alpha_edges = {edge["id"] for edge in fabric.graph.edges(project_id="alpha")}
    all_edges = {edge["id"] for edge in fabric.graph.edges(all_projects=True)}
    assert alpha_edge in alpha_edges
    assert beta_edge not in alpha_edges
    assert {alpha_edge, beta_edge} <= all_edges


def test_other_graph_reads_require_an_explicit_project_scope(
    fabric: MemoryFabric,
) -> None:
    alpha_a = fabric.graph.upsert_node("concept", "Other alpha A", project_id="alpha")
    alpha_b = fabric.graph.upsert_node("concept", "Other alpha B", project_id="alpha")
    beta_a = fabric.graph.upsert_node("concept", "Other beta A", project_id="beta")
    beta_b = fabric.graph.upsert_node("concept", "Other beta B", project_id="beta")
    fabric.graph.add_edge(alpha_a, alpha_b, "links", project_id="alpha")
    beta_edge = fabric.graph.add_edge(beta_a, beta_b, "links", project_id="beta")
    calls = (
        lambda: fabric.graph.nodes(),
        lambda: fabric.graph.neighbors(alpha_a),
        lambda: fabric.graph.traverse([alpha_a]),
        lambda: fabric.graph.degree(alpha_a),
        lambda: fabric.graph.top_nodes(),
    )
    for call in calls:
        with pytest.raises(ValueError, match="all_projects"):
            call()
    assert {node["id"] for node in fabric.graph.nodes(project_id="alpha")} == {
        alpha_a,
        alpha_b,
    }
    alpha_walk = fabric.graph.traverse([alpha_a], project_id="alpha")
    assert {node["id"] for node in alpha_walk["nodes"]} == {alpha_a, alpha_b}
    beta_walk = fabric.graph.traverse([beta_a], project_id="beta")
    assert {node["id"] for node in beta_walk["nodes"]} == {beta_a, beta_b}
    assert beta_edge not in {edge["id"] for edge in fabric.graph.neighbors(alpha_a, project_id="alpha")}
    assert fabric.graph.degree(alpha_a, project_id="alpha") == 1
    assert {node["id"] for node in fabric.graph.top_nodes(project_id="alpha")} == {
        alpha_a,
        alpha_b,
    }


def test_graphrag_evidence_does_not_cross_projects(fabric: MemoryFabric) -> None:
    _observe(
        fabric,
        "Graph proof alpha uses the alpha node.",
        "alpha",
        entities=[{"name": "Graph Proof Atlas", "type": "system"}],
        relations=[{"src": "Graph Proof Atlas", "dst": "alpha node", "relation": "uses"}],
    )
    _observe(
        fabric,
        "Graph proof beta uses the beta node.",
        "beta",
        entities=[{"name": "Graph Proof Atlas", "type": "system"}],
        relations=[{"src": "Graph Proof Atlas", "dst": "beta node", "relation": "uses"}],
    )
    pack = fabric.graphrag.retrieve(
        "Graph Proof Atlas uses which node?",
        project_id="alpha",
        persist=False,
    )
    text = "\n".join(item.quote for item in pack.items)
    assert "alpha node" in text
    assert "beta node" not in text


def test_the_shared_scope_reaches_every_project(fabric: MemoryFabric) -> None:
    alpha = _observe(fabric, "Alpha-only project note.", "alpha")
    beta = _observe(fabric, "Beta-only project note.", "beta")
    shared = _observe(
        fabric,
        "Standing rule: always name the project before writing.",
        SHARED_PROJECT,
    )
    for project in ("alpha", "beta"):
        ids = {row["id"] for row in fabric.records.list_records(project_id=project)}
        assert shared["record_id"] in ids
        assert alpha["record_id"] in ids if project == "alpha" else alpha["record_id"] not in ids
        assert beta["record_id"] in ids if project == "beta" else beta["record_id"] not in ids
        hits = fabric.search("standing rule", project_id=project)
        hit_ids = {hit["record_id"] for hit in hits}
        assert shared["record_id"] in hit_ids
        assert alpha["record_id"] not in hit_ids if project == "beta" else True
        assert beta["record_id"] not in hit_ids if project == "alpha" else True


def test_the_serving_reader_filters_the_turn_project(
    fabric: MemoryFabric, tmp_path: Path
) -> None:
    alpha = _observe(fabric, "The reader marker is alpha-blue.", "alpha")
    beta = _observe(fabric, "The reader marker is beta-blue.", "beta")
    shared = _observe(fabric, "Standing rule: the reader names its project.", SHARED_PROJECT)
    fabric.close()
    reader = MemoryReader(tmp_path, project_id="alpha")
    try:
        records = reader.search("reader marker blue standing rule")
        ids = {record.id for record in records}
        assert alpha["record_id"] in ids
        assert shared["record_id"] in ids
        assert beta["record_id"] not in ids
        block = build_block(list(records), 5_000)
        assert alpha["record_id"] in block.text
        assert beta["record_id"] not in block.text
    finally:
        reader.close()


def test_every_new_row_carries_a_project(fabric: MemoryFabric) -> None:
    observed = _observe(
        fabric,
        "The project marker is a blue square.",
        "alpha",
        entities=[{"name": "blue square", "type": "marker"}],
        relations=[{"src": "blue square", "dst": "project", "relation": "marks"}],
        facts=[{"subject": "blue square", "predicate": "is", "object": "project marker"}],
    )
    procedure = fabric.save_procedure(
        "Mark the project",
        ["Write the marker."],
        task="Mark the project.",
        outcome="success",
        project_id="alpha",
    )
    tables = ("memory_record", "assertion", "graph_node", "graph_edge", "procedure")
    for table in tables:
        rows = fabric.con.execute(
            f"SELECT project_id FROM {table} WHERE project_id IS NULL OR project_id = ''"
        ).fetchall()
        assert rows == [], f"{table} has a row without a project"
    assert (
        fabric.records.require(observed["record_id"], project_id="alpha")["project_id"]
        == "alpha"
    )
    assert (
        fabric.records.procedure(procedure["procedure_id"], project_id="alpha")[
            "project_id"
        ]
        == "alpha"
    )
    assert observed["record_id"] != procedure["record_id"]


def test_a_live_correction_stays_in_its_project(
    fabric: MemoryFabric, tmp_path: Path
) -> None:
    source = tmp_path / "project-correction.txt"
    source.write_text("old value\n", encoding="utf-8")
    alpha = _observe(
        fabric,
        "The project correction value is old value.",
        "alpha",
        source=str(source),
        meta={"source_ref": str(source), "source_kind": "file", "live_value": "old value"},
        extract=False,
    )
    corrected = fabric.verify_record(
        alpha["record_id"],
        "new value",
        source=str(source),
        source_kind="file",
    )
    assert corrected["changed"] is True
    new = fabric.records.get(corrected["record_id"], project_id="alpha")
    assert new is not None and new["project_id"] == "alpha"
    assert fabric.records.get(corrected["record_id"], project_id="beta") is None
    assert fabric.records.require(alpha["record_id"], project_id="alpha")["status"] == "superseded"


def test_duplicate_detection_never_merges_projects(fabric: MemoryFabric) -> None:
    text = "The same duplicate proof text belongs in two separate projects."
    alpha = _observe(fabric, text, "alpha", extract=False)
    beta = _observe(fabric, text, "beta", extract=False)
    pairs = fabric.detector.find_duplicates(threshold=0.5)
    assert not any(
        {pair["left"], pair["right"]} == {alpha["record_id"], beta["record_id"]}
        for pair in pairs
    )
    assert fabric.detector.consolidate(threshold=0.5) == []
    assert fabric.records.require(alpha["record_id"], project_id="alpha")["status"] == "active"
    assert fabric.records.require(beta["record_id"], project_id="beta")["status"] == "active"


def test_the_consolidation_graph_uses_the_record_project(fabric: MemoryFabric) -> None:
    _observe(
        fabric,
        "Consolidation alpha links the consolidation node.",
        "alpha",
        facts=[{"subject": "consolidation alpha", "predicate": "links", "object": "node"}],
        extract=False,
    )
    stats = {"assertions_synced": 0}
    fabric.consolidator._sync_graph(stats)
    assert stats["assertions_synced"] >= 1
    alpha_nodes = fabric.graph.nodes(project_id="alpha")
    default_nodes = fabric.graph.nodes(project_id="default")
    assert alpha_nodes and all(node["project_id"] == "alpha" for node in alpha_nodes)
    assert not default_nodes


def test_a_shared_graph_alias_reaches_every_project(fabric: MemoryFabric) -> None:
    shared = fabric.graph.upsert_node(
        "system",
        "Shared Alias Node",
        aliases=["shared alias"],
        project_id=SHARED_PROJECT,
    )
    assert fabric.graph.resolve("shared alias", project_id="alpha") == shared
    assert fabric.graph.resolve("shared alias", project_id="beta") == shared
    assert fabric.graph.resolve("shared alias", project_id=SHARED_PROJECT) == shared


def test_migration_moves_old_rows_to_the_default_project(tmp_path: Path) -> None:
    database = tmp_path / "store" / "memory.sqlite3"
    database.parent.mkdir(parents=True)
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE memory_record(
          id TEXT PRIMARY KEY, kind TEXT NOT NULL, scope TEXT NOT NULL DEFAULT 'global',
          session_id TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
          valid_from TEXT, valid_to TEXT, revision INTEGER NOT NULL DEFAULT 1,
          status TEXT NOT NULL DEFAULT 'active', raw_id TEXT, content TEXT NOT NULL,
          content_hash TEXT NOT NULL, summary TEXT, confidence REAL NOT NULL DEFAULT 0.5,
          importance REAL NOT NULL DEFAULT 0.5, extractor_version TEXT NOT NULL DEFAULT 'manual',
          supersedes TEXT, tags TEXT NOT NULL DEFAULT '[]', meta TEXT NOT NULL DEFAULT '{}',
          access_count INTEGER NOT NULL DEFAULT 0, last_access_at TEXT,
          tombstoned INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX idx_record_kind ON memory_record(kind, status, tombstoned);
        CREATE INDEX idx_record_session ON memory_record(scope, session_id);
        CREATE INDEX idx_record_hash ON memory_record(content_hash);
        CREATE TABLE assertion(
          id TEXT PRIMARY KEY, record_id TEXT NOT NULL, subject TEXT NOT NULL,
          predicate TEXT NOT NULL, object TEXT NOT NULL, polarity INTEGER NOT NULL DEFAULT 1,
          confidence REAL NOT NULL DEFAULT 0.5, created_at TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'asserted', meta TEXT NOT NULL DEFAULT '{}'
        );
        CREATE INDEX idx_assertion_sp ON assertion(subject, predicate);
        CREATE INDEX idx_assertion_record ON assertion(record_id);
        CREATE TABLE contradiction(
          id TEXT PRIMARY KEY, subject TEXT NOT NULL, predicate TEXT NOT NULL,
          assertion_a TEXT NOT NULL, assertion_b TEXT NOT NULL, created_at TEXT NOT NULL,
          status TEXT NOT NULL DEFAULT 'disputed', resolution TEXT
        );
        CREATE TABLE graph_node(
          id TEXT PRIMARY KEY, type TEXT NOT NULL, name TEXT NOT NULL,
          name_key TEXT NOT NULL, aliases TEXT NOT NULL DEFAULT '[]',
          attributes TEXT NOT NULL DEFAULT '{}', confidence REAL NOT NULL DEFAULT 0.5,
          source_record TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
          UNIQUE(name_key, type)
        );
        CREATE TABLE graph_edge(
          id TEXT PRIMARY KEY, src TEXT NOT NULL, dst TEXT NOT NULL, relation TEXT NOT NULL,
          qualifiers TEXT NOT NULL DEFAULT '{}', valid_from TEXT, valid_to TEXT,
          source_record TEXT, confidence REAL NOT NULL DEFAULT 0.5,
          status TEXT NOT NULL DEFAULT 'asserted', created_at TEXT NOT NULL
        );
        CREATE INDEX idx_edge_src ON graph_edge(src, relation);
        CREATE INDEX idx_edge_dst ON graph_edge(dst, relation);
        CREATE INDEX idx_edge_source ON graph_edge(source_record);
        CREATE INDEX idx_edge_fact ON graph_edge(src, dst, relation);
        CREATE UNIQUE INDEX idx_edge_open_fact ON graph_edge(src, dst, relation)
          WHERE valid_to IS NULL;
        CREATE TABLE procedure(
          id TEXT PRIMARY KEY, name TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 1,
          trigger TEXT, steps TEXT NOT NULL DEFAULT '[]',
          preconditions TEXT NOT NULL DEFAULT '[]', task TEXT NOT NULL DEFAULT '',
          outcome TEXT NOT NULL DEFAULT 'unknown', confidence REAL NOT NULL DEFAULT 0.5,
          record_id TEXT, success_count INTEGER NOT NULL DEFAULT 0,
          failure_count INTEGER NOT NULL DEFAULT 0, last_used_at TEXT,
          use_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT '',
          updated_at TEXT NOT NULL
        );
        INSERT INTO memory_record(id, kind, created_at, updated_at, content, content_hash)
          VALUES ('rec_old', 'semantic', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 'old', 'h');
        INSERT INTO assertion(id, record_id, subject, predicate, object, created_at)
          VALUES ('ast_old', 'rec_old', 'a', 'is', 'b', '2026-01-01T00:00:00Z');
        INSERT INTO graph_node(id, type, name, name_key, created_at, updated_at)
          VALUES ('nod_old', 'thing', 'Old', 'old', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
        INSERT INTO graph_edge(id, src, dst, relation, created_at)
          VALUES ('edg_old', 'nod_old', 'nod_old', 'self', '2026-01-01T00:00:00Z');
        INSERT INTO procedure(id, name, updated_at)
          VALUES ('prc_old', 'Old procedure', '2026-01-01T00:00:00Z');
        PRAGMA user_version = 1;
        """
    )
    before = {
        name: int(connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
        for name in ("memory_record", "assertion", "graph_node", "graph_edge", "procedure")
    }
    connection.close()

    migrated = connect(database)
    try:
        assert SCHEMA_VERSION >= 3
        after = table_counts(migrated)
        assert {table: after[table] for table in before} == before
        for table in ("memory_record", "assertion", "graph_node", "graph_edge", "procedure"):
            values = migrated.execute(
                f"SELECT DISTINCT project_id FROM {table}"
            ).fetchall()
            assert [row[0] for row in values] == [DEFAULT_PROJECT]
        assert migrated.execute("PRAGMA user_version").fetchone()[0] >= 3
    finally:
        migrated.close()
