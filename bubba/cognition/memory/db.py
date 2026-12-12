"""SQLite connection, pragmas and the ordered schema migrations.

The schema is versioned with ``PRAGMA user_version``. A store created before
versioning reports 0 and is upgraded in place; every migration is additive and
idempotent, so opening a store twice changes nothing. ``schema.sql`` stays the
single description of the current shape and is applied first (it is written with
``CREATE ... IF NOT EXISTS``), then the version is recorded.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .guard import assert_not_live_store, guard_enabled

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

# Bump this when a migration is added below.
SCHEMA_VERSION = 4


def _migration_1(connection: sqlite3.Connection) -> None:
    """Version 1 is the baseline schema; nothing to add for an existing store."""

    return None


def _migration_2(connection: sqlite3.Connection) -> None:
    """Add the procedural fields to an existing store in place.

    SQLite cannot add a column with ``IF NOT EXISTS``, so each name is checked
    against ``PRAGMA table_info``. Every column is additive and has a default.
    A v1 store with a procedure row keeps the row and gets the new fields.
    """

    columns = {
        "task": "TEXT NOT NULL DEFAULT ''",
        "outcome": "TEXT NOT NULL DEFAULT 'unknown'",
        "confidence": "REAL NOT NULL DEFAULT 0.5",
        "record_id": "TEXT",
        "last_used_at": "TEXT",
        "use_count": "INTEGER NOT NULL DEFAULT 0",
        "stale": "INTEGER NOT NULL DEFAULT 0",
        "stale_reason": "TEXT",
        "superseded_by": "TEXT",
        "superseded_at": "TEXT",
        "created_at": "TEXT NOT NULL DEFAULT ''",
    }
    present = {row[1] for row in connection.execute("PRAGMA table_info(procedure)")}
    for name, definition in columns.items():
        if name not in present:
            connection.execute(f"ALTER TABLE procedure ADD COLUMN {name} {definition}")
    # Old rows had no created_at. The update time is the best available date,
    # and keeping it prevents an old row from looking infinitely stale.
    connection.execute(
        "UPDATE procedure SET created_at = updated_at WHERE created_at = ''"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_procedure_current "
        "ON procedure(name, stale, superseded_by)"
    )


def _migration_3(connection: sqlite3.Connection) -> None:
    """Add project ids to every project-owned row and one composite graph key.

    Every existing row goes to ``default``. The graph node table is rebuilt
    because the old table-level ``UNIQUE(name_key, type)`` would stop two
    projects from having a node with the same type and name. No row text is
    changed; the alias rows keep their node ids.
    """

    columns = {
        "memory_record": "TEXT NOT NULL DEFAULT 'default'",
        "assertion": "TEXT NOT NULL DEFAULT 'default'",
        "contradiction": "TEXT NOT NULL DEFAULT 'default'",
        "graph_node": "TEXT NOT NULL DEFAULT 'default'",
        "graph_edge": "TEXT NOT NULL DEFAULT 'default'",
        "procedure": "TEXT NOT NULL DEFAULT 'default'",
    }
    existing_tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    for table, definition in columns.items():
        if table not in existing_tables:
            continue
        present = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
        if "project_id" not in present:
            connection.execute(f"ALTER TABLE {table} ADD COLUMN project_id {definition}")

    graph_sql = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'graph_node'"
    ).fetchone()
    if graph_sql is not None and "UNIQUE(project_id, name_key, type)" not in str(graph_sql[0]):
        connection.execute(
            "CREATE TABLE graph_node_new("
            "id TEXT PRIMARY KEY, project_id TEXT NOT NULL DEFAULT 'default', "
            "type TEXT NOT NULL, name TEXT NOT NULL, name_key TEXT NOT NULL, "
            "aliases TEXT NOT NULL DEFAULT '[]', attributes TEXT NOT NULL DEFAULT '{}', "
            "confidence REAL NOT NULL DEFAULT 0.5, source_record TEXT, "
            "created_at TEXT NOT NULL, updated_at TEXT NOT NULL, "
            "UNIQUE(project_id, name_key, type))"
        )
        connection.execute(
            "INSERT INTO graph_node_new(id, project_id, type, name, name_key, aliases, "
            "attributes, confidence, source_record, created_at, updated_at) "
            "SELECT id, COALESCE(project_id, 'default'), type, name, name_key, aliases, "
            "attributes, confidence, source_record, created_at, updated_at FROM graph_node"
        )
        connection.execute("DROP TABLE graph_node")
        connection.execute("ALTER TABLE graph_node_new RENAME TO graph_node")

    for table, statement in (
        (
            "memory_record",
            "CREATE INDEX IF NOT EXISTS idx_record_project "
            "ON memory_record(project_id, kind, status, tombstoned)",
        ),
        (
            "assertion",
            "CREATE INDEX IF NOT EXISTS idx_assertion_project_sp "
            "ON assertion(project_id, subject, predicate)",
        ),
        (
            "contradiction",
            "CREATE INDEX IF NOT EXISTS idx_contradiction_project "
            "ON contradiction(project_id, status)",
        ),
        (
            "graph_node",
            "CREATE INDEX IF NOT EXISTS idx_graph_node_project "
            "ON graph_node(project_id, name_key, type)",
        ),
        (
            "graph_edge",
            "CREATE INDEX IF NOT EXISTS idx_edge_project "
            "ON graph_edge(project_id, src, relation)",
        ),
        (
            "procedure",
            "CREATE INDEX IF NOT EXISTS idx_procedure_project "
            "ON procedure(project_id, name, stale, superseded_by)",
        ),
    ):
        if table in existing_tables:
            connection.execute(statement)

    if "graph_edge" in existing_tables:
        connection.execute("DROP INDEX IF EXISTS idx_edge_open_fact")
        connection.execute(
            "CREATE UNIQUE INDEX idx_edge_open_fact "
            "ON graph_edge(project_id, src, dst, relation) WHERE valid_to IS NULL"
        )


def _migration_4(connection: sqlite3.Connection) -> None:
    """Make the open-edge key include the project, matching schema.sql.

    Node ids are global today, so the old key never rejected a valid edge.
    It was still the wrong rule: the same fact in two projects must be two
    edges when their endpoints differ, and the key must encode that.
    """

    tables = {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    if "graph_edge" not in tables:
        return
    connection.execute("DROP INDEX IF EXISTS idx_edge_open_fact")
    connection.execute(
        "CREATE UNIQUE INDEX idx_edge_open_fact "
        "ON graph_edge(project_id, src, dst, relation) WHERE valid_to IS NULL"
    )


MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    1: _migration_1,
    2: _migration_2,
    3: _migration_3,
    4: _migration_4,
}


def schema_version(connection: sqlite3.Connection) -> int:
    row = connection.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row is not None else 0


def migrate(connection: sqlite3.Connection) -> int:
    """Apply every pending migration inside one ``BEGIN IMMEDIATE`` block."""

    current = schema_version(connection)
    if current >= SCHEMA_VERSION:
        return current
    connection.execute("BEGIN IMMEDIATE")
    try:
        for version in range(current + 1, SCHEMA_VERSION + 1):
            migration = MIGRATIONS.get(version)
            if migration is None:
                raise RuntimeError(f"no migration registered for schema version {version}")
            migration(connection)
            # PRAGMA does not accept a bound parameter; the value is an int.
            connection.execute(f"PRAGMA user_version = {int(version)}")
        connection.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise
    return SCHEMA_VERSION


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open the memory database, apply pragmas, create the schema and migrate."""

    db_path = Path(db_path)
    # Opt-in: a test process sets BUBBA_STORE_GUARD=1 so a read-write open of
    # the owner's live store fails loudly instead of changing it.
    if guard_enabled():
        assert_not_live_store(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        str(db_path),
        timeout=30.0,
        isolation_level=None,
        # The inference server opens the store once and answers on handler
        # threads; it holds ``runtime_lock`` around every call, so one
        # connection is used by one thread at a time.
        check_same_thread=False,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=NORMAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=30000")
    connection.execute("PRAGMA temp_store=MEMORY")
    connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    migrate(connection)
    return connection


@contextmanager
def transaction(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """An explicit, rollback-safe write transaction (``BEGIN IMMEDIATE``)."""

    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise


def table_counts(connection: sqlite3.Connection) -> dict[str, int]:
    names = (
        "raw_blob",
        "memory_record",
        "record_revision",
        "session",
        "assertion",
        "contradiction",
        "graph_node",
        "graph_edge",
        "procedure",
        "evidence_pack",
        "pass_run",
        "vector_entry",
    )
    counts: dict[str, int] = {}
    for name in names:
        row = connection.execute(f"SELECT COUNT(*) AS n FROM {name}").fetchone()
        counts[name] = int(row["n"])
    return counts
