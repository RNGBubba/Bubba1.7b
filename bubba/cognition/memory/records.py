"""Memory records: create, read, edit, supersede, tombstone, sessions, slots.

Every content change is an append-only revision. A tombstoned record keeps only
audit metadata (id, kind, hash, timestamps); its text, lexical document,
signature and sources are removed so no retrieval path can return it.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from ...minhash import MinHash
from ...util import json_dumps, new_id, normalize_text, now_iso, sha256_text
from .config import (
    DEFAULT_PROJECT,
    clean_project_id,
    require_project_scope,
    visible_projects,
)

KINDS = ("working", "episodic", "semantic", "procedural", "associative", "raw")
STATUSES = ("active", "superseded", "disputed", "tombstoned")
VISIBLE_STATUSES = ("active", "disputed")

_SIGNATURE = MinHash(num_hashes=64, shingle_size=5, seed=11)
BANDS = 16


def _clean_content(content: str) -> str:
    if not isinstance(content, str):
        raise TypeError("content must be a string")
    cleaned = content.replace("\x00", "").strip()
    if not cleaned:
        raise ValueError("content must not be empty")
    return cleaned


class RecordStore:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.con = connection

    # -- create / read ------------------------------------------------------

    def create(
        self,
        kind: str,
        content: str,
        *,
        project_id: str = DEFAULT_PROJECT,
        scope: str = "global",
        session_id: str | None = None,
        raw_id: str | None = None,
        confidence: float = 0.5,
        importance: float = 0.5,
        tags: Sequence[str] = (),
        meta: dict[str, Any] | None = None,
        extractor_version: str = "manual",
        summary: str | None = None,
        valid_from: str | None = None,
        valid_to: str | None = None,
        supersedes: str | None = None,
        status: str = "active",
        record_id: str | None = None,
        check_near: bool = True,
    ) -> str:
        if kind not in KINDS:
            raise ValueError(f"unknown record kind {kind!r}")
        if status not in STATUSES:
            raise ValueError(f"unknown record status {status!r}")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if not 0.0 <= float(importance) <= 1.0:
            raise ValueError("importance must be in [0, 1]")
        project_id = clean_project_id(project_id)
        content = _clean_content(content)
        canonical = normalize_text(content)
        if not canonical:
            raise ValueError("content has no searchable text")
        if record_id is not None:
            record_id = str(record_id).strip()
            if not record_id:
                raise ValueError("record_id must not be empty")
            if self.con.execute("SELECT 1 FROM memory_record WHERE id = ?", (record_id,)).fetchone():
                raise ValueError(f"record id {record_id!r} already exists")
        else:
            record_id = new_id("rec")
        timestamp = now_iso()
        content_hash = sha256_text(canonical)
        # Use the stored MinHash signatures before writing a new record: a
        # near-copy is marked so a caller can merge or review it (ML-18).
        near = self.near_duplicate(canonical, project_id=project_id) if check_near else None
        if near is not None:
            meta = {
                **(meta or {}),
                "near_duplicate_of": near["record_id"],
                "near_duplicate_similarity": near["similarity"],
            }
        self.con.execute(
            "INSERT INTO memory_record("
            "id, kind, project_id, scope, session_id, created_at, updated_at, valid_from, valid_to,"
            "revision, status, raw_id, content, content_hash, summary, confidence,"
            "importance, extractor_version, supersedes, tags, meta, access_count,"
            "last_access_at, tombstoned) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, 0)",
            (
                record_id,
                kind,
                project_id,
                scope,
                session_id,
                timestamp,
                timestamp,
                valid_from,
                valid_to,
                status,
                raw_id,
                content,
                content_hash,
                summary,
                float(confidence),
                float(importance),
                extractor_version,
                supersedes,
                json_dumps(list(tags)),
                json_dumps(meta or {}),
            ),
        )
        self.con.execute(
            "INSERT INTO doc(record_id, body) VALUES (?, ?) "
            "ON CONFLICT(record_id) DO UPDATE SET body = excluded.body",
            (record_id, content),
        )
        self.con.execute(
            "INSERT INTO record_revision(record_id, revision, created_at, content, summary,"
            " confidence, reason, actor) VALUES (?, 1, ?, ?, ?, ?, 'create', 'system')",
            (record_id, timestamp, content, summary, float(confidence)),
        )
        self._store_signature(record_id, canonical)
        if raw_id is not None:
            self.add_source(record_id, raw_id)
        return record_id

    def get(
        self,
        record_id: str,
        *,
        project_id: str | None = None,
        all_projects: bool = False,
    ) -> dict[str, Any] | None:
        """Read one record in the default project, or a named scope.

        A plain ``get(id)`` is safe: it reads the default project and shared.
        A whole-store read by id must say ``all_projects=True``.
        """

        if all_projects:
            if project_id is not None:
                raise ValueError("pass project_id or all_projects, not both")
            row = self.con.execute("SELECT * FROM memory_record WHERE id = ?", (record_id,)).fetchone()
        else:
            first, second = visible_projects(project_id or DEFAULT_PROJECT)
            row = self.con.execute(
                "SELECT * FROM memory_record WHERE id = ? AND project_id IN (?, ?)",
                (record_id, first, second),
            ).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["tags"] = json.loads(record.get("tags") or "[]")
        record["meta"] = json.loads(record.get("meta") or "{}")
        record["sources"] = self.sources(record_id)
        return record

    def get_many(
        self,
        record_ids: Iterable[str],
        *,
        project_id: str | None = None,
        all_projects: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Fetch many records in two queries instead of three per record (ML-26)."""

        ids = [str(record_id) for record_id in record_ids]
        if not ids:
            return {}
        if all_projects and project_id is not None:
            raise ValueError("pass project_id or all_projects, not both")
        placeholders = ",".join("?" for _ in ids)
        if all_projects:
            rows = self.con.execute(
                f"SELECT * FROM memory_record WHERE id IN ({placeholders})", ids
            ).fetchall()
        else:
            first, second = visible_projects(project_id or DEFAULT_PROJECT)
            rows = self.con.execute(
                f"SELECT * FROM memory_record WHERE id IN ({placeholders}) "
                "AND project_id IN (?, ?)",
                [*ids, first, second],
            ).fetchall()
        records: dict[str, dict[str, Any]] = {}
        for row in rows:
            record = dict(row)
            record["tags"] = json.loads(record.get("tags") or "[]")
            record["meta"] = json.loads(record.get("meta") or "{}")
            record["sources"] = []
            records[record["id"]] = record
        if not records:
            return {}
        source_rows = self.con.execute(
            f"SELECT record_id, raw_id, weight FROM record_source "
            f"WHERE record_id IN ({placeholders}) ORDER BY raw_id",
            ids,
        ).fetchall()
        for row in source_rows:
            target = records.get(row["record_id"])
            if target is not None:
                target["sources"].append(dict(row))
        return records

    def require(
        self,
        record_id: str,
        *,
        project_id: str | None = None,
        all_projects: bool = False,
    ) -> dict[str, Any]:
        record = self.get(
            record_id,
            project_id=project_id,
            all_projects=all_projects,
        )
        if record is None:
            raise KeyError(f"no memory record {record_id!r}")
        return record

    def list_records(
        self,
        kinds: Iterable[str] | None = None,
        *,
        statuses: Iterable[str] = VISIBLE_STATUSES,
        limit: int | None = 1000,
        session_id: str | None = None,
        project_id: str | None = None,
        all_projects: bool = False,
    ) -> list[dict[str, Any]]:
        """List records in one project plus shared, or the whole store by name.

        A caller must pass ``project_id`` or ``all_projects=True``. An omitted
        project is not a shortcut to every project.
        """

        scope = require_project_scope(project_id, all_projects)
        statuses = tuple(statuses)
        if not statuses:
            raise ValueError("statuses must not be empty")
        clauses = ["tombstoned = 0", "status IN ({})".format(",".join("?" * len(statuses)))]
        parameters: list[Any] = list(statuses)
        if kinds:
            kinds = tuple(kinds)
            clauses.append("kind IN ({})".format(",".join("?" * len(kinds))))
            parameters.extend(kinds)
        if session_id is not None:
            clauses.append("session_id = ?")
            parameters.append(session_id)
        if scope is not None:
            first, second = visible_projects(scope)
            clauses.append("project_id IN (?, ?)")
            parameters.extend((first, second))
        sql = (
            f"SELECT * FROM memory_record WHERE {' AND '.join(clauses)} "
            "ORDER BY importance DESC, updated_at DESC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            parameters.append(int(limit))
        rows = self.con.execute(sql, parameters).fetchall()
        records = []
        for row in rows:
            record = dict(row)
            record["tags"] = json.loads(record.get("tags") or "[]")
            record["meta"] = json.loads(record.get("meta") or "{}")
            record["sources"] = self.sources(record["id"])
            records.append(record)
        return records

    def find_by_hash(
        self, content_hash: str, project_id: str = DEFAULT_PROJECT
    ) -> dict[str, Any] | None:
        project = clean_project_id(project_id)
        row = self.con.execute(
            "SELECT * FROM memory_record WHERE content_hash = ? AND project_id = ? "
            "AND tombstoned = 0 ORDER BY created_at LIMIT 1",
            (content_hash, project),
        ).fetchone()
        return dict(row) if row is not None else None

    def sources(self, record_id: str) -> list[dict[str, Any]]:
        rows = self.con.execute(
            "SELECT raw_id, weight FROM record_source WHERE record_id = ? ORDER BY raw_id",
            (record_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def add_source(self, record_id: str, raw_id: str, weight: float = 1.0) -> None:
        self.con.execute(
            "INSERT INTO record_source(record_id, raw_id, weight) VALUES (?, ?, ?) "
            "ON CONFLICT(record_id, raw_id) DO UPDATE SET weight = excluded.weight",
            (record_id, raw_id, float(weight)),
        )
        self.con.execute(
            "UPDATE memory_record SET raw_id = COALESCE(raw_id, ?) WHERE id = ?",
            (raw_id, record_id),
        )

    def near_duplicate(
        self, canonical: str, threshold: float = 0.9, *, project_id: str = DEFAULT_PROJECT
    ) -> dict[str, Any] | None:
        """Find a near-identical record from the stored signatures (ML-18).

        The signatures were computed on every write and never read; this is the
        reader. Band keys prefilter, then the MinHash estimate decides.
        """

        candidate = _SIGNATURE.signature(canonical)
        bands = set(_SIGNATURE.band_keys(candidate, BANDS))
        best_id: str | None = None
        best_score = 0.0
        for row in self.signatures(project_id=project_id):
            if not bands.intersection(row["bands"]):
                continue
            score = _SIGNATURE.estimate_jaccard(candidate, row["signature"])
            if score >= threshold and score > best_score:
                best_id, best_score = row["record_id"], score
        if best_id is None:
            return None
        return {"record_id": best_id, "similarity": round(best_score, 4)}

    # -- edit / supersede ---------------------------------------------------

    def edit(
        self,
        record_id: str,
        *,
        content: str | None = None,
        summary: str | None = None,
        confidence: float | None = None,
        importance: float | None = None,
        tags: Sequence[str] | None = None,
        meta_patch: dict[str, Any] | None = None,
        reason: str = "edit",
        actor: str = "system",
    ) -> int:
        current = self.require(record_id, all_projects=True)
        if current["kind"] == "raw":
            raise ValueError("raw records are immutable; append a new raw record instead")
        if current["tombstoned"]:
            raise ValueError(f"record {record_id} is tombstoned")
        new_content = current["content"] if content is None else _clean_content(content)
        canonical = normalize_text(new_content)
        unchanged = (
            canonical == normalize_text(current["content"])
            and summary == current.get("summary")
            and confidence is None
            and importance is None
            and tags is None
            and not meta_patch
        )
        if unchanged:
            return int(current["revision"])
        if confidence is not None and not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if importance is not None and not 0.0 <= float(importance) <= 1.0:
            raise ValueError("importance must be in [0, 1]")
        revision = int(current["revision"]) + 1
        timestamp = now_iso()
        new_summary = summary if summary is not None else current.get("summary")
        new_confidence = (
            float(confidence) if confidence is not None else float(current["confidence"])
        )
        new_importance = (
            float(importance) if importance is not None else float(current["importance"])
        )
        new_tags = json_dumps(list(tags)) if tags is not None else current["tags"]
        merged_meta = dict(current.get("meta") or {})
        if meta_patch:
            merged_meta.update(meta_patch)
        self.con.execute(
            "UPDATE memory_record SET content = ?, content_hash = ?, summary = ?, "
            "confidence = ?, importance = ?, tags = ?, meta = ?, revision = ?, "
            "updated_at = ? WHERE id = ?",
            (
                new_content,
                sha256_text(canonical),
                new_summary,
                new_confidence,
                new_importance,
                json_dumps(new_tags) if isinstance(new_tags, list) else new_tags,
                json_dumps(merged_meta),
                revision,
                timestamp,
                record_id,
            ),
        )
        self.con.execute(
            "INSERT INTO doc(record_id, body) VALUES (?, ?) "
            "ON CONFLICT(record_id) DO UPDATE SET body = excluded.body",
            (record_id, new_content),
        )
        self.con.execute(
            "INSERT INTO record_revision(record_id, revision, created_at, content, summary,"
            " confidence, reason, actor) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record_id,
                revision,
                timestamp,
                new_content,
                new_summary,
                new_confidence,
                reason,
                actor,
            ),
        )
        self._store_signature(record_id, canonical)
        return revision

    def revisions(self, record_id: str) -> list[dict[str, Any]]:
        rows = self.con.execute(
            "SELECT revision, created_at, reason, actor, confidence FROM record_revision "
            "WHERE record_id = ? ORDER BY revision",
            (record_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def supersede(self, old_id: str, new_id: str, reason: str = "superseded") -> None:
        if old_id == new_id:
            raise ValueError("a record cannot supersede itself")
        old = self.require(old_id, all_projects=True)
        new = self.require(new_id, all_projects=True)
        revision = int(old["revision"]) + 1
        self.con.execute(
            "UPDATE memory_record SET status = 'superseded', updated_at = ?, "
            "revision = ?, meta = ? WHERE id = ?",
            (
                now_iso(),
                revision,
                json_dumps({**(old.get("meta") or {}), "superseded_by": new_id, "reason": reason}),
                old_id,
            ),
        )
        self.con.execute(
            "INSERT INTO record_revision(record_id, revision, created_at, content, summary,"
            " confidence, reason, actor) VALUES (?, ?, ?, ?, ?, ?, ?, 'system')",
            (
                old_id,
                revision,
                now_iso(),
                old["content"],
                old.get("summary"),
                float(old["confidence"]),
                reason,
            ),
        )
        self.con.execute(
            "UPDATE memory_record SET supersedes = COALESCE(supersedes, ?), updated_at = ? "
            "WHERE id = ?",
            (old_id, now_iso(), new_id),
        )
        self.con.execute(
            "UPDATE memory_record SET meta = ? WHERE id = ?",
            (
                json_dumps({**(new.get("meta") or {}), "superseded_from": old_id}),
                new_id,
            ),
        )

    def tombstone(self, record_id: str, reason: str = "forget") -> None:
        record = self.require(record_id, all_projects=True)
        timestamp = now_iso()
        self.con.execute("DELETE FROM doc WHERE record_id = ?", (record_id,))
        self.con.execute("DELETE FROM record_signature WHERE record_id = ?", (record_id,))
        self.con.execute("DELETE FROM record_source WHERE record_id = ?", (record_id,))
        revision = int(record["revision"]) + 1
        self.con.execute(
            "UPDATE memory_record SET content = '', summary = NULL, content_hash = ?, "
            "status = 'tombstoned', tombstoned = 1, updated_at = ?, importance = 0.0, "
            "revision = ?, meta = ? WHERE id = ?",
            (
                record["content_hash"],
                timestamp,
                revision,
                json_dumps({**(record.get("meta") or {}), "tombstone_reason": reason}),
                record_id,
            ),
        )
        self.con.execute(
            "INSERT INTO record_revision(record_id, revision, created_at, content, summary,"
            " confidence, reason, actor) VALUES (?, ?, ?, NULL, NULL, NULL, ?, 'system')",
            (record_id, revision, timestamp, reason),
        )
        # A forgotten record must not survive in its own history (N-ML-01).
        # The rows stay as an audit trail; only their text is removed.
        self.con.execute(
            "UPDATE record_revision SET content = NULL, summary = NULL "
            "WHERE record_id = ? AND revision < ?",
            (record_id, revision),
        )

    def touch(self, record_id: str) -> None:
        self.con.execute(
            "UPDATE memory_record SET access_count = access_count + 1, last_access_at = ? "
            "WHERE id = ?",
            (now_iso(), record_id),
        )

    def set_importance(self, record_id: str, importance: float) -> None:
        self.con.execute(
            "UPDATE memory_record SET importance = ? WHERE id = ?",
            (max(0.0, min(1.0, float(importance))), record_id),
        )

    # -- signatures ---------------------------------------------------------

    def _store_signature(self, record_id: str, canonical: str) -> None:
        signature = _SIGNATURE.signature(canonical)
        bands = _SIGNATURE.band_keys(signature, BANDS)
        self.con.execute(
            "INSERT INTO record_signature(record_id, signature, bands, created_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(record_id) DO UPDATE SET "
            "signature = excluded.signature, bands = excluded.bands, "
            "created_at = excluded.created_at",
            (
                record_id,
                json.dumps(list(signature)),
                json.dumps(list(bands)),
                now_iso(),
            ),
        )

    def signatures(
        self,
        *,
        project_id: str | None = None,
        all_projects: bool = False,
    ) -> list[dict[str, Any]]:
        if all_projects:
            if project_id is not None:
                raise ValueError("pass project_id or all_projects, not both")
            rows = self.con.execute(
                "SELECT s.record_id, s.signature, s.bands, r.kind, r.content, r.confidence, "
                "r.project_id FROM record_signature s JOIN memory_record r ON r.id = s.record_id "
                "WHERE r.tombstoned = 0 AND r.status IN ('active','disputed')"
            ).fetchall()
        else:
            project = clean_project_id(project_id or DEFAULT_PROJECT)
            rows = self.con.execute(
                "SELECT s.record_id, s.signature, s.bands, r.kind, r.content, r.confidence, "
                "r.project_id FROM record_signature s JOIN memory_record r ON r.id = s.record_id "
                "WHERE r.tombstoned = 0 AND r.status IN ('active','disputed') "
                "AND r.project_id = ?",
                (project,),
            ).fetchall()
        return [
            {
                "record_id": row["record_id"],
                "signature": tuple(json.loads(row["signature"])),
                "bands": tuple(json.loads(row["bands"])),
                "kind": row["kind"],
                "content": row["content"],
                "confidence": float(row["confidence"]),
                "project_id": row["project_id"],
            }
            for row in rows
        ]

    # -- sessions and working memory ---------------------------------------

    def start_session(self, label: str | None = None, meta: dict[str, Any] | None = None) -> str:
        session_id = new_id("ses")
        self.con.execute(
            "INSERT INTO session(id, label, started_at, status, meta) VALUES (?, ?, ?, 'open', ?)",
            (session_id, label, now_iso(), json_dumps(meta or {})),
        )
        return session_id

    def end_session(self, session_id: str) -> None:
        self.con.execute(
            "UPDATE session SET ended_at = ?, status = 'ended' WHERE id = ?",
            (now_iso(), session_id),
        )

    def session(self, session_id: str) -> dict[str, Any] | None:
        row = self.con.execute("SELECT * FROM session WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        session = dict(row)
        session["meta"] = json.loads(session.get("meta") or "{}")
        return session

    def sessions(self, status: str | None = None) -> list[dict[str, Any]]:
        if status is None:
            rows = self.con.execute("SELECT * FROM session ORDER BY started_at DESC").fetchall()
        else:
            rows = self.con.execute(
                "SELECT * FROM session WHERE status = ? ORDER BY started_at DESC", (status,)
            ).fetchall()
        result = []
        for row in rows:
            session = dict(row)
            session["meta"] = json.loads(session.get("meta") or "{}")
            result.append(session)
        return result

    def put_working(
        self,
        session_id: str,
        key: str,
        value: Any,
        ttl_seconds: int | None = None,
    ) -> None:
        if not key:
            raise ValueError("working-memory key must not be empty")
        expires = None
        if ttl_seconds is not None:
            expires = (datetime.now(timezone.utc) + timedelta(seconds=int(ttl_seconds))).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
        self.con.execute(
            "INSERT INTO working_slot(session_id, key, value, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(session_id, key) DO UPDATE SET "
            "value = excluded.value, expires_at = excluded.expires_at",
            (session_id, key, json_dumps(value), now_iso(), expires),
        )

    def get_working(self, session_id: str, key: str) -> Any:
        row = self.con.execute(
            "SELECT value, expires_at FROM working_slot WHERE session_id = ? AND key = ?",
            (session_id, key),
        ).fetchone()
        if row is None:
            return None
        if row["expires_at"] and row["expires_at"] < now_iso():
            self.con.execute(
                "DELETE FROM working_slot WHERE session_id = ? AND key = ?",
                (session_id, key),
            )
            return None
        return json.loads(row["value"])

    def working(self, session_id: str) -> dict[str, Any]:
        self.expire_working()
        rows = self.con.execute(
            "SELECT key, value FROM working_slot WHERE session_id = ?", (session_id,)
        ).fetchall()
        return {row["key"]: json.loads(row["value"]) for row in rows}

    def expire_working(self) -> int:
        cursor = self.con.execute(
            "DELETE FROM working_slot WHERE expires_at IS NOT NULL AND expires_at < ?",
            (now_iso(),),
        )
        return int(cursor.rowcount)

    def clear_working(self, session_id: str) -> int:
        cursor = self.con.execute("DELETE FROM working_slot WHERE session_id = ?", (session_id,))
        return int(cursor.rowcount)

    # -- procedures ---------------------------------------------------------

    @staticmethod
    def procedure_key(name: str) -> str:
        """The one name rule: case and repeated whitespace do not matter."""

        return " ".join(str(name or "").strip().casefold().split())

    @staticmethod
    def _decode_procedure(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        procedure = dict(row)
        procedure["steps"] = json.loads(procedure.get("steps") or "[]")
        procedure["preconditions"] = json.loads(procedure.get("preconditions") or "[]")
        procedure["confidence"] = float(procedure.get("confidence") or 0.0)
        return procedure

    def procedure(
        self,
        procedure_id: str,
        *,
        project_id: str | None = None,
        all_projects: bool = False,
    ) -> dict[str, Any] | None:
        if all_projects:
            if project_id is not None:
                raise ValueError("pass project_id or all_projects, not both")
            row = self.con.execute(
                "SELECT * FROM procedure WHERE id = ?", (str(procedure_id),)
            ).fetchone()
        else:
            first, second = visible_projects(project_id or DEFAULT_PROJECT)
            row = self.con.execute(
                "SELECT * FROM procedure WHERE id = ? AND project_id IN (?, ?)",
                (str(procedure_id), first, second),
            ).fetchone()
        return self._decode_procedure(row) if row is not None else None

    def add_procedure(
        self,
        name: str,
        steps: Sequence[str],
        trigger: str | None = None,
        preconditions: Sequence[str] = (),
        *,
        project_id: str = DEFAULT_PROJECT,
    ) -> str:
        """Compatibility writer for a bare table row; the rich path is API.save_procedure."""

        project = clean_project_id(project_id)
        return self.insert_procedure(
            name=name,
            version=self.next_procedure_version(name, project_id=project),
            trigger=trigger,
            steps=steps,
            preconditions=preconditions,
            task="",
            outcome="unknown",
            confidence=0.5,
            record_id=None,
            project_id=project,
        )

    def next_procedure_version(
        self, name: str, project_id: str = DEFAULT_PROJECT
    ) -> int:
        key = self.procedure_key(name)
        project = clean_project_id(project_id)
        rows = self.con.execute(
            "SELECT name, version FROM procedure WHERE project_id = ?", (project,)
        ).fetchall()
        versions = [
            int(row["version"])
            for row in rows
            if self.procedure_key(str(row["name"])) == key
        ]
        return max(versions, default=0) + 1

    def insert_procedure(
        self,
        *,
        name: str,
        version: int,
        trigger: str | None,
        steps: Sequence[str],
        preconditions: Sequence[str],
        task: str,
        outcome: str,
        confidence: float,
        record_id: str | None,
        project_id: str = DEFAULT_PROJECT,
    ) -> str:
        if not self.procedure_key(name):
            raise ValueError("procedure name must not be empty")
        procedure_id = new_id("prc")
        timestamp = now_iso()
        self.con.execute(
            "INSERT INTO procedure(id, project_id, name, version, trigger, steps, preconditions, task, "
            "outcome, confidence, record_id, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                procedure_id,
                clean_project_id(project_id),
                str(name).strip(),
                int(version),
                trigger,
                json_dumps(list(steps)),
                json_dumps(list(preconditions)),
                task,
                outcome,
                float(confidence),
                record_id,
                timestamp,
                timestamp,
            ),
        )
        return procedure_id

    def record_procedure_outcome(self, procedure_id: str, success: bool) -> None:
        column = "success_count" if success else "failure_count"
        self.con.execute(
            f"UPDATE procedure SET {column} = {column} + 1, updated_at = ? WHERE id = ?",
            (now_iso(), procedure_id),
        )

    def mark_procedure_used(self, procedure_id: str) -> None:
        self.con.execute(
            "UPDATE procedure SET use_count = use_count + 1, last_used_at = ?, "
            "updated_at = ? WHERE id = ?",
            (now_iso(), now_iso(), str(procedure_id)),
        )

    def _set_record_superseded(
        self, record_id: str | None, *, stale: bool, reason: str
    ) -> None:
        """Hide the old procedure record from every ordinary retrieval path."""

        if not record_id:
            return
        row = self.con.execute(
            "SELECT meta FROM memory_record WHERE id = ?", (str(record_id),)
        ).fetchone()
        if row is None:
            return
        meta = json.loads(row["meta"] or "{}") if row["meta"] else {}
        meta["procedure_stale"] = bool(stale)
        meta["procedure_stale_reason"] = reason
        self.con.execute(
            "UPDATE memory_record SET status = 'superseded', updated_at = ?, meta = ? "
            "WHERE id = ?",
            (now_iso(), json_dumps(meta), str(record_id)),
        )

    def mark_procedure_stale(self, procedure_id: str, reason: str) -> dict[str, Any]:
        procedure = self.procedure(procedure_id, all_projects=True)
        if procedure is None:
            raise KeyError(f"no procedure {procedure_id!r}")
        self.con.execute(
            "UPDATE procedure SET stale = 1, stale_reason = ?, updated_at = ? WHERE id = ?",
            (str(reason), now_iso(), str(procedure_id)),
        )
        self._set_record_superseded(
            procedure.get("record_id"), stale=True, reason=str(reason)
        )
        return self.procedure(procedure_id, all_projects=True) or procedure

    def supersede_procedure(
        self,
        old_id: str,
        new_id: str,
        *,
        stale: bool,
        reason: str,
    ) -> None:
        old = self.procedure(old_id, all_projects=True)
        if old is None:
            raise KeyError(f"no procedure {old_id!r}")
        self.con.execute(
            "UPDATE procedure SET superseded_by = ?, superseded_at = ?, stale = ?, "
            "stale_reason = ?, updated_at = ? WHERE id = ?",
            (
                str(new_id),
                now_iso(),
                1 if stale else 0,
                str(reason),
                now_iso(),
                str(old_id),
            ),
        )
        self._set_record_superseded(old.get("record_id"), stale=stale, reason=reason)

    def procedures(
        self,
        *,
        project_id: str | None = None,
        all_projects: bool = False,
    ) -> list[dict[str, Any]]:
        if all_projects:
            if project_id is not None:
                raise ValueError("pass project_id or all_projects, not both")
            rows = self.con.execute(
                "SELECT * FROM procedure ORDER BY name, version DESC"
            ).fetchall()
        else:
            first, second = visible_projects(project_id or DEFAULT_PROJECT)
            rows = self.con.execute(
                "SELECT * FROM procedure WHERE project_id IN (?, ?) "
                "ORDER BY name, version DESC",
                (first, second),
            ).fetchall()
        return [self._decode_procedure(row) for row in rows]

    def current_procedures(
        self,
        *,
        project_id: str | None = None,
        all_projects: bool = False,
    ) -> list[dict[str, Any]]:
        if all_projects:
            if project_id is not None:
                raise ValueError("pass project_id or all_projects, not both")
            rows = self.con.execute(
                "SELECT * FROM procedure WHERE stale = 0 AND superseded_by IS NULL "
                "ORDER BY confidence DESC, updated_at DESC"
            ).fetchall()
        else:
            first, second = visible_projects(project_id or DEFAULT_PROJECT)
            rows = self.con.execute(
                "SELECT * FROM procedure WHERE stale = 0 AND superseded_by IS NULL "
                "AND project_id IN (?, ?) ORDER BY confidence DESC, updated_at DESC",
                (first, second),
            ).fetchall()
        return [self._decode_procedure(row) for row in rows]

    def match_procedures(
        self, query: str, project_id: str = DEFAULT_PROJECT
    ) -> list[dict[str, Any]]:
        """A strong name or trigger match, never a fuzzy near-duplicate."""

        text = normalize_text(str(query or "")).casefold()
        if not text:
            return []
        terms = {word for word in text.replace("_", " ").split() if len(word) > 2}
        matches: list[dict[str, Any]] = []
        for procedure in self.current_procedures(project_id=project_id):
            if not procedure.get("record_id"):
                continue
            name = normalize_text(str(procedure.get("name") or "")).casefold()
            trigger = normalize_text(str(procedure.get("trigger") or "")).casefold()
            name_terms = {word for word in name.split() if len(word) > 2}
            if name and len(name) >= 4 and (name in text or text in name):
                matches.append(procedure)
            elif trigger and len(trigger) >= 6 and (trigger in text or text in trigger):
                matches.append(procedure)
            elif len(name_terms) >= 2 and name_terms.issubset(terms):
                matches.append(procedure)
        return matches

    def delete_procedure_rows(self, procedure_ids: Sequence[str]) -> int:
        ids = [str(item) for item in procedure_ids if item]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        cursor = self.con.execute(
            f"DELETE FROM procedure WHERE id IN ({placeholders})", ids
        )
        return int(cursor.rowcount)

    # -- stats --------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        visible_clause = "tombstoned = 0 AND status IN ('active','disputed')"
        by_kind = {
            row["kind"]: int(row["n"])
            for row in self.con.execute(
                f"SELECT kind, COUNT(*) AS n FROM memory_record WHERE {visible_clause} "
                "GROUP BY kind"
            ).fetchall()
        }
        total = self.con.execute(
            f"SELECT COUNT(*) AS n FROM memory_record WHERE {visible_clause}"
        ).fetchone()["n"]
        superseded = self.con.execute(
            "SELECT COUNT(*) AS n FROM memory_record WHERE tombstoned = 0 AND status = 'superseded'"
        ).fetchone()["n"]
        tombstoned = self.con.execute(
            "SELECT COUNT(*) AS n FROM memory_record WHERE tombstoned = 1"
        ).fetchone()["n"]
        disputed = self.con.execute(
            "SELECT COUNT(*) AS n FROM memory_record WHERE status = 'disputed'"
        ).fetchone()["n"]
        sessions = self.con.execute("SELECT COUNT(*) AS n FROM session").fetchone()["n"]
        return {
            "records": int(total),
            "superseded": int(superseded),
            "tombstoned": int(tombstoned),
            "by_kind": by_kind,
            "disputed": int(disputed),
            "sessions": int(sessions),
            "procedures": len(self.procedures(all_projects=True)),
        }
