"""The MemoryFabric: one object that owns the six stores and every operation.

Stores
------
1. raw evidence        ``store/raw`` + ``raw_blob``
2. records             ``memory_record`` + revisions + FTS5
3. vectors             append-only shard + ``vector_entry``
4. graph               ``graph_node`` / ``graph_edge`` / ``graph_alias``
5. working + sessions  ``working_slot`` / ``session``
6. procedures          ``procedure``

Nothing in this module imports torch. Subsystems (the model, J-space, an MCP
client) receive an instance and use it; they never touch SQLite directly.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Iterable, Sequence
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ...config import ProjectPaths
from ...util import json_dumps, normalize_text, now_iso, sha256_text, token_estimate
from .config import DEFAULT_PROJECT, MemoryConfig, clean_project_id
from .consolidation import Consolidator
from .contradictions import (
    add_assertion,
    assertions_for,
    extract_simple_assertions,
    list_open,
)
from .contradictions import (
    resolve as resolve_contradiction,
)
from .contradictions import (
    stats as contradiction_stats,
)
from .db import connect
from .db import transaction as db_transaction
from .dedupe import DuplicateDetector
from .embeddings import (
    Embedder,
    VectorIndex,
    embed_documents,
    get_embedder,
    register_embedder,
)
from .graph import GraphStore, graph_evidence_items
from .integrity import IntegrityService
from .lexical import LexicalIndex
from .raw_store import RawStore
from .records import KINDS, RecordStore
from .retrieval import EvidenceItem, EvidencePack, Hit, Retriever, render_evidence_pack
from .vault_mirror import VaultMirror

VERSION = "0.1.0"

# A turn checks a source at most once per record. These limits keep a missing
# network path or a large file from making one warm turn slow.
LIVE_CHECK_LIMIT_MS = 50.0
LIVE_CHECK_MAX_BYTES = 512_000


class MemoryWriteError(RuntimeError):
    """A record write failed and its transaction was rolled back.

    The message names the stage. A caller must not report success after this
    exception: neither the keyword row nor the vector is a usable record.
    """


# Only an explicit denial is negative. An unset polarity (0, "", None or
# unknown text) means "unspecified" and stays affirmative; it used to be read
# as a denial, which turned a missing field into a contradiction (ML-29).
_NEGATIVE_VALUES = frozenset({"-1", "false", "no", "negative", "denies", "deny"})
_POSITIVE_VALUES = frozenset({"1", "true", "yes", "positive", "affirms", "asserts"})


def _polarity(value: Any) -> int:
    """Map a stored polarity to 1 or -1; unspecified is affirmative."""

    if isinstance(value, bool):
        return 1 if value else -1
    if isinstance(value, (int, float)):
        return -1 if value < 0 else 1
    token = str(value).strip().lower()
    if token in _NEGATIVE_VALUES:
        return -1
    if token in _POSITIVE_VALUES or token == "":
        return 1
    return 1


class MemoryFabric:
    def __init__(
        self,
        config: MemoryConfig | None = None,
        connection=None,
        embedder: Embedder | None = None,
    ) -> None:
        self.config = config or MemoryConfig.from_paths()
        self.config.ensure()
        self.con = connection or connect(self.config.db_path)
        self._owns_connection = connection is None
        self._tx_depth = 0
        self.raw = RawStore(self.config.store, self.con)
        self.records = RecordStore(self.con)
        self.lexical = LexicalIndex(self.con)
        self.embedder = embedder or get_embedder(self.config.embedder or None)
        self.vector = VectorIndex(
            self.config.store, self.con, self.embedder.name, self.embedder.dim
        )
        self.graph = GraphStore(self.con)
        self.retriever = Retriever(
            self.config,
            self.records,
            self.lexical,
            self.embedder,
            self.con,
            vector_index=self.vector,
        )
        self.detector = DuplicateDetector(self.records)
        self.integrity = IntegrityService(self)
        self.vault = VaultMirror(self)
        self.consolidator = Consolidator(self)
        # One retriever pair per fabric: rebuilding GraphRAG on every access
        # threw away its configuration and made limits hard to set (XL-10).
        self._graphrag = None

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        if self._owns_connection:
            self.con.close()

    def __enter__(self) -> MemoryFabric:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _discard_pending_raw(self, mark: int = 0) -> int:
        """Remove raw files written since ``mark``; a rollback must not orphan them."""

        removed = 0
        for path in self.raw.pending[mark:]:
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
        del self.raw.pending[mark:]
        return removed

    @contextmanager
    def transaction(self):
        if self._tx_depth:
            # A nested block is a SAVEPOINT, so one bad inbox file rolls back
            # only its own writes and the outer pass still commits (ML-12).
            name = f"bubba_sp_{self._tx_depth}"
            mark = len(self.raw.pending)
            self.con.execute(f"SAVEPOINT {name}")
            self._tx_depth += 1
            try:
                yield self.con
            except BaseException:
                self.con.execute(f"ROLLBACK TO {name}")
                self.con.execute(f"RELEASE {name}")
                self._discard_pending_raw(mark)
                raise
            else:
                self.con.execute(f"RELEASE {name}")
            finally:
                self._tx_depth -= 1
            return
        # A put() outside any transaction must not be deleted by a later
        # rollback: only files written inside this transaction are pending.
        self.raw.pending.clear()
        with db_transaction(self.con):
            self._tx_depth = 1
            try:
                yield self.con
            except BaseException:
                self._discard_pending_raw(0)
                raise
            else:
                self.raw.pending.clear()
            finally:
                self._tx_depth = 0

    # -- sessions -----------------------------------------------------------

    def _default_session(self) -> str:
        row = self.con.execute(
            "SELECT id FROM session WHERE status = 'open' AND label = 'agent' "
            "ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        if row is not None:
            return row["id"]
        return self.records.start_session(label="agent", meta={"auto": True})

    def start_session(self, label: str | None = None, meta: dict[str, Any] | None = None) -> str:
        return self.records.start_session(label=label, meta=meta)

    def end_session(self, session_id: str) -> None:
        self.records.end_session(session_id)

    def put_working(
        self, session_id: str, key: str, value: Any, ttl_seconds: int | None = None
    ) -> None:
        self.records.put_working(session_id, key, value, ttl_seconds=ttl_seconds)

    def working(self, session_id: str) -> dict[str, Any]:
        return self.records.working(session_id)

    # -- observation --------------------------------------------------------

    def observe(
        self,
        text: str,
        *,
        kind: str = "episodic",
        tags: Sequence[str] = (),
        facts: Sequence[dict[str, Any]] | None = None,
        entities: Sequence[dict[str, Any]] | None = None,
        relations: Sequence[dict[str, Any]] | None = None,
        session_id: str | None = None,
        project_id: str = DEFAULT_PROJECT,
        scope: str = "global",
        confidence: float = 0.5,
        summary: str | None = None,
        meta: dict[str, Any] | None = None,
        raw_meta: dict[str, Any] | None = None,
        extract: bool = True,
        record_id: str | None = None,
        source: str | None = None,
        check_near: bool = True,
        _transaction: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("observed text must be a non-empty string")
        if kind not in KINDS:
            raise ValueError(f"unknown record kind {kind!r}")
        if source is not None and not str(source).strip():
            raise ValueError("source must not be empty")
        source = str(source).strip() if source is not None else None
        project_id = clean_project_id(project_id)
        record_meta = {**(meta or {})}
        # A new observation has not been checked against a live source yet.
        # The callers that do check it (file, code or tool) overwrite these
        # fields with the dated result. An unchecked record keeps this mark so
        # the prompt cannot present it as live truth.
        record_meta.setdefault("check_status", "unverified")
        record_meta.setdefault("checked_at", None)
        record_meta.setdefault("changed_since", None)
        if source is not None:
            record_meta["source"] = source
        raw_fields = {"kind": "observation", **(raw_meta or {})}
        if source is not None:
            raw_fields["source"] = source
        context = self.transaction() if _transaction else nullcontext()
        with context:
            raw_id = self.raw.put_text(
                text, media_type="text/plain", meta=raw_fields
            )
            canonical_hash = sha256_text(normalize_text(text))
            existing = self.records.find_by_hash(canonical_hash, project_id=project_id)
            if (
                existing is not None
                and not existing["tombstoned"]
                and existing["status"] in ("active", "disputed")
            ):
                # A duplicate body is not a duplicate observation: the new
                # entities, relations and facts still belong to the record
                # (GK-05). Only the record body is reused.
                self.records.add_source(existing["id"], raw_id)
                assertion_ids, node_ids, edge_ids = self._ingest_claims(
                    existing["id"],
                    text,
                    facts=facts,
                    entities=entities,
                    relations=relations,
                    confidence=confidence,
                    extract=extract,
                    project_id=project_id,
                )
                return {
                    "record_id": existing["id"],
                    "created": False,
                    "duplicate": True,
                    "raw_id": raw_id,
                    "session_id": existing["session_id"],
                    "source": source,
                    "assertions": assertion_ids,
                    "nodes": node_ids,
                    "edges": edge_ids,
                }
            effective_session = session_id or self._default_session()
            try:
                record_id = self.records.create(
                    kind,
                    text,
                    project_id=project_id,
                    scope=scope,
                    session_id=effective_session,
                    raw_id=raw_id,
                    confidence=confidence,
                    tags=tags,
                    summary=summary,
                    meta=record_meta,
                    extractor_version=self.config.extractor_version,
                    record_id=record_id,
                    check_near=check_near,
                )
            except BaseException as exc:
                raise MemoryWriteError(
                    f"keyword write failed for record {record_id or '(new)'}; "
                    "the transaction was rolled back"
                ) from exc
            assertion_ids, node_ids, edge_ids = self._ingest_claims(
                record_id,
                text,
                facts=facts,
                entities=entities,
                relations=relations,
                confidence=confidence,
                extract=extract,
                project_id=project_id,
            )
            vector_text = text if not summary else f"{text}\n{summary}"
            record = self.records.require(record_id, all_projects=True)
            vector_rows_before = int(self.vector.stats()["rows"])
            try:
                vector = embed_documents(self.embedder, [vector_text])[0]
                self.vector.upsert(record_id, vector, record["content_hash"])
            except BaseException as exc:
                # An append that succeeded before the failure is an orphan. Put
                # the shard back at the pre-write row boundary while the record
                # transaction is still open; its rollback removes the mapping.
                try:
                    self.vector.truncate(vector_rows_before)
                except Exception:  # noqa: BLE001 - preserve the write error
                    pass
                raise MemoryWriteError(
                    f"vector write failed for record {record_id}; "
                    "the keyword and record rows were rolled back"
                ) from exc
            # Success means both arms are present, not only that one call did
            # not raise. The doc row is the keyword index's source of truth and
            # vector_entry is the vector arm's source of truth.
            vector_row = self.vector.entry(record_id)
            keyword_row = self.con.execute(
                "SELECT 1 FROM doc WHERE record_id = ?", (record_id,)
            ).fetchone()
            if vector_row is None or keyword_row is None:
                raise MemoryWriteError(
                    f"write verification failed for record {record_id}: "
                    f"keyword={'yes' if keyword_row else 'no'}, "
                    f"vector={'yes' if vector_row else 'no'}; rolled back"
                )
            return {
                "record_id": record_id,
                "created": True,
                "duplicate": False,
                "raw_id": raw_id,
                "session_id": effective_session,
                "source": source,
                "assertions": assertion_ids,
                "nodes": node_ids,
                "edges": edge_ids,
            }

    def add_many(
        self,
        texts: Sequence[str],
        *,
        kind: str = "semantic",
        source: str | None = None,
        session_id: str | None = None,
        project_id: str = DEFAULT_PROJECT,
        confidence: float = 0.5,
        tags: Sequence[str] = (),
        summary: str | None = None,
        meta: dict[str, Any] | None = None,
        record_ids: Sequence[str] | None = None,
        check_near: bool = False,
    ) -> list[dict[str, Any]]:
        """Add several records with one transaction and one vector fsync.

        This is the measured batch path for simple semantic writes. It embeds
        all new bodies in one encoder call and appends all vectors with one
        ``upsert_many``. A duplicate body reuses its active record, as
        ``observe`` does. Facts, entities and relations are not ingested here;
        use ``observe`` for those.
        """

        if not texts:
            return []
        if record_ids is not None and len(record_ids) != len(texts):
            raise ValueError("record_ids must match texts")
        project_id = clean_project_id(project_id)
        source_text = str(source).strip() if source is not None else None
        effective_session = session_id or self._default_session()
        results: list[dict[str, Any]] = []
        prepared: list[tuple[str, str, str]] = []
        vector_rows_before = int(self.vector.stats()["rows"])
        with self.transaction():
            for index, text in enumerate(texts):
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("each text must be a non-empty string")
                raw_id = self.raw.put_text(
                    text, media_type="text/plain", meta={"kind": "observation"}
                )
                canonical_hash = sha256_text(normalize_text(text))
                existing = self.records.find_by_hash(
                    canonical_hash, project_id=project_id
                )
                if (
                    existing is not None
                    and not existing["tombstoned"]
                    and existing["status"] in ("active", "disputed")
                ):
                    self.records.add_source(existing["id"], raw_id)
                    results.append(
                        {
                            "record_id": existing["id"],
                            "created": False,
                            "duplicate": True,
                            "raw_id": raw_id,
                        }
                    )
                    continue
                record_id = (
                    str(record_ids[index]).strip()
                    if record_ids is not None
                    else None
                )
                record_meta = {**(meta or {}), "check_status": "unverified"}
                if source_text is not None:
                    record_meta["source"] = source_text
                new_id = self.records.create(
                    kind,
                    text,
                    project_id=project_id,
                    session_id=effective_session,
                    raw_id=raw_id,
                    confidence=confidence,
                    tags=tags,
                    summary=summary,
                    meta=record_meta,
                    extractor_version=self.config.extractor_version,
                    record_id=record_id,
                    check_near=check_near,
                )
                record = self.records.require(new_id, all_projects=True)
                prepared.append((new_id, text if not summary else f"{text}\n{summary}", str(record["content_hash"])))
                results.append(
                    {
                        "record_id": new_id,
                        "created": True,
                        "duplicate": False,
                        "raw_id": raw_id,
                    }
                )
            if prepared:
                try:
                    vectors = embed_documents(
                        self.embedder, [text for _record_id, text, _hash in prepared]
                    )
                    self.vector.upsert_many(
                        [
                            (record_id, vector, content_hash)
                            for (record_id, _text, content_hash), vector in zip(
                                prepared, vectors, strict=True
                            )
                        ]
                    )
                except BaseException as exc:
                    try:
                        self.vector.truncate(vector_rows_before)
                    except Exception:  # noqa: BLE001 - preserve the write error
                        pass
                    raise MemoryWriteError(
                        "batch vector write failed; the transaction was rolled back"
                    ) from exc
        return results

    def edit_many(
        self,
        updates: Sequence[tuple[str, str]],
        *,
        reason: str = "batch edit",
        actor: str = "human",
    ) -> list[dict[str, Any]]:
        """Edit several records in one transaction with one vector append."""

        if not updates:
            return []
        results: list[dict[str, Any]] = []
        vector_rows_before = int(self.vector.stats()["rows"])
        with self.transaction():
            prepared: list[tuple[str, str, str]] = []
            for record_id, content in updates:
                revision = self.records.edit(
                    record_id,
                    content=content,
                    reason=reason,
                    actor=actor,
                )
                record = self.records.require(record_id, all_projects=True)
                prepared.append((record_id, str(record["content"]), str(record["content_hash"])))
                results.append(
                    {
                        "record_id": record_id,
                        "revision": revision,
                        "changed": True,
                    }
                )
            try:
                vectors = embed_documents(
                    self.embedder, [text for _record_id, text, _hash in prepared]
                )
                self.vector.upsert_many(
                    [
                        (record_id, vector, content_hash)
                        for (record_id, _text, content_hash), vector in zip(
                            prepared, vectors, strict=True
                        )
                    ]
                )
            except BaseException as exc:
                try:
                    self.vector.truncate(vector_rows_before)
                except Exception:  # noqa: BLE001 - preserve the write error
                    pass
                raise MemoryWriteError(
                    "batch edit vector write failed; the transaction was rolled back"
                ) from exc
        return results

    def _ingest_claims(
        self,
        record_id: str,
        text: str,
        *,
        facts: Sequence[dict[str, Any]] | None,
        entities: Sequence[dict[str, Any]] | None,
        relations: Sequence[dict[str, Any]] | None,
        confidence: float,
        extract: bool,
        project_id: str = DEFAULT_PROJECT,
    ) -> tuple[list[str], list[str], list[str]]:
        """Attach facts, entities and relations to a record.

        Shared by the new-record path and the duplicate path, so a repeated
        observation still contributes its claims (GK-05).
        """

        assertion_ids: list[str] = []
        if extract:
            extracted = extract_simple_assertions(text)
            facts = list(facts or []) + extracted
        for fact in facts or []:
            if not isinstance(fact, dict) or "subject" not in fact or "object" not in fact:
                raise ValueError("each fact needs 'subject' and 'object'")
            fact_meta = {
                key: fact[key]
                for key in ("subject_type", "object_type", "source", "quote", "extractor")
                if key in fact
            }
            # Keep the provenance of the extraction, not just the fact: a
            # regex-derived assertion must not look like a caller-supplied one
            # (XL-07). An explicit fact is labelled as such, never as regex.
            if fact.get("extractor"):
                fact_meta["extraction"] = "regex"
            else:
                fact_meta["extraction"] = str(fact.get("extraction", "explicit"))
            assertion_ids.append(
                add_assertion(
                    self.con,
                    record_id,
                    str(fact["subject"]),
                    str(fact.get("predicate", "related_to")),
                    str(fact["object"]),
                    _polarity(fact.get("polarity", 1)),
                    float(fact.get("confidence", confidence)),
                    meta=fact_meta,
                    project_id=project_id,
                )
            )
        node_ids: list[str] = []
        for entity in entities or []:
            if not isinstance(entity, dict) or not entity.get("name"):
                raise ValueError("each entity needs a 'name'")
            node_ids.append(
                self.graph.upsert_node(
                    str(entity.get("type", "entity")),
                    str(entity["name"]),
                    aliases=tuple(entity.get("aliases", ())),
                    attributes=dict(entity.get("attributes", {})),
                    confidence=float(entity.get("confidence", confidence)),
                    source_record=record_id,
                    project_id=project_id,
                )
            )
        edge_ids: list[str] = []
        for relation in relations or []:
            if not isinstance(relation, dict) or "src" not in relation or "dst" not in relation:
                raise ValueError("each relation needs 'src' and 'dst'")
            source_id = self._node_for(
                relation["src"], relation.get("src_type", "entity"), record_id, confidence, project_id
            )
            target_id = self._node_for(
                relation["dst"], relation.get("dst_type", "entity"), record_id, confidence, project_id
            )
            edge_ids.append(
                self.graph.add_edge(
                    source_id,
                    target_id,
                    str(relation.get("relation", "related_to")),
                    qualifiers=dict(relation.get("qualifiers", {})),
                    valid_from=relation.get("valid_from"),
                    valid_to=relation.get("valid_to"),
                    source_record=record_id,
                    confidence=float(relation.get("confidence", confidence)),
                    project_id=project_id,
                )
            )
        return assertion_ids, node_ids, edge_ids

    def _node_for(
        self,
        value: str,
        type_: str,
        record_id: str,
        confidence: float,
        project_id: str = DEFAULT_PROJECT,
    ) -> str:
        if value.startswith("nod_"):
            node = self.graph.node(value, project_id=project_id)
            if node is None or node.get("project_id") != project_id:
                raise KeyError(f"no graph node {value!r} in project {project_id!r}")
            return value
        node_id = self.graph.resolve(value, type_, project_id=project_id)
        if node_id is not None:
            node = self.graph.node(node_id, project_id=project_id)
            if node is not None and node.get("project_id") == project_id:
                return node_id
        return self.graph.upsert_node(
            type_, value, confidence=confidence, source_record=record_id, project_id=project_id
        )

    # -- retrieval ----------------------------------------------------------

    def _read_live_source(self, record_id: str, meta: dict[str, Any]) -> str:
        """Read a file or code path for one live check, with a size cap.

        The read runs in a daemon worker and the turn waits at most
        ``LIVE_CHECK_LIMIT_MS``. A read that is still running after that is a
        failed check, so a slow or stuck filesystem cannot hold the turn.
        """

        del record_id
        source_ref = str(meta.get("source_ref") or "").strip()
        path = Path(source_ref)
        if not path.is_absolute():
            path = self.config.root / path
        if not path.is_file():
            raise FileNotFoundError(f"source path does not exist: {source_ref}")
        if path.stat().st_size > LIVE_CHECK_MAX_BYTES:
            raise ValueError(
                f"source is {path.stat().st_size} bytes; the live check cap is {LIVE_CHECK_MAX_BYTES}"
            )
        worker_result: dict[str, Any] = {}

        def read_file() -> None:
            try:
                worker_result["text"] = path.read_text(encoding="utf-8", errors="replace")
            except BaseException as exc:  # noqa: BLE001 - passed to the turn
                worker_result["error"] = exc

        worker = threading.Thread(target=read_file, name="memory-live-check", daemon=True)
        worker.start()
        worker.join(LIVE_CHECK_LIMIT_MS / 1000.0)
        if worker.is_alive():
            raise TimeoutError(
                f"live check did not finish within {LIVE_CHECK_LIMIT_MS:g} ms"
            )
        error = worker_result.get("error")
        if isinstance(error, BaseException):
            raise error
        return str(worker_result.get("text") or "")

    @staticmethod
    def _live_value_from_source(meta: dict[str, Any], text: str) -> str:
        """Extract the fresh value with the record's stored rule, never a guess."""

        pattern = str(meta.get("source_pattern") or "").strip()
        if pattern:
            match = re.search(pattern, text, re.MULTILINE)
            if match is None:
                raise ValueError("source no longer contains the check pattern")
            try:
                group = int(meta.get("source_value_group") or 1)
                value = str(match.group(group)).strip()
            except (IndexError, ValueError) as exc:
                raise ValueError("the source pattern has no usable value group") from exc
            template = str(meta.get("live_template") or "").strip()
            return template.format(value) if template else value
        live = str(meta.get("live_value") or "").strip()
        if live and normalize_text(live) in normalize_text(text):
            return live
        raise ValueError("source no longer contains the recorded value and has no extraction rule")

    def _live_source_for(self, meta: dict[str, Any]) -> tuple[str, str]:
        """The file/code path and kind for a check, including normal source paths.

        Older records put the path in ``meta.source`` and never filled
        ``source_ref``. A path that really exists is treated as a file source;
        a plain label is not a path and is left alone. A record with a path but
        no extraction rule is still attempted and then marked unverified, never
        silently skipped.
        """

        source_ref = str(meta.get("source_ref") or "").strip()
        source_kind = str(meta.get("source_kind") or "").strip().casefold()
        if source_ref and source_kind in {"file", "code"}:
            return source_ref, source_kind
        candidate = str(meta.get("source") or "").strip()
        if not candidate:
            return "", ""
        path = Path(candidate)
        if not path.is_absolute():
            path = self.config.root / path
        if path.is_file():
            return candidate, "file"
        if source_ref and source_kind in {"file", "code"}:
            return source_ref, source_kind
        return "", ""

    def _hit_for_record(self, old_hit: Hit, record: dict[str, Any]) -> Hit:
        return Hit(
            record_id=record["id"],
            kind=record["kind"],
            content=record["content"],
            summary=record.get("summary"),
            confidence=float(record["confidence"]),
            importance=float(record["importance"]),
            status=record["status"],
            created_at=record["created_at"],
            updated_at=record["updated_at"],
            tags=list(record.get("tags") or []),
            source_ids=[source["raw_id"] for source in record.get("sources") or []],
            score=old_hit.score,
            channels=list(old_hit.channels),
            meta=dict(record.get("meta") or {}),
            project_id=str(record.get("project_id") or DEFAULT_PROJECT),
        )

    def _check_live_hits(self, hits: list[Hit]) -> list[Hit]:
        """Check each file/code-backed record once before the turn packs it.

        This is the turn-level rule, not a separate maintenance command. A
        record with a source path and a check rule is read before its hit goes
        to the prompt. An unchanged value gets a new date. A changed value is
        corrected through the same atomic ``verify_record`` path. A missing
        path, a bad rule or a slow read marks the record unverified; no value is
        invented. One unique record is checked at most once per turn.
        """

        checked: set[str] = set()
        for index, hit in enumerate(hits):
            record_id = str(hit.record_id)
            if record_id in checked:
                continue
            meta = dict(hit.meta or {})
            if not str(meta.get("source_ref") or "").strip():
                # A normal observe puts its source label in ``meta.source``.
                # Read a real path only when the record is a fresh observation
                # or has no existing plain mark; a legacy record with no check
                # status and an already-marked record keep their first reason.
                if meta.get("check_status") is None or meta.get("check_reason"):
                    continue
            source_ref, source_kind = self._live_source_for(meta)
            if not source_ref:
                continue
            checked.add(record_id)
            meta = {**meta, "source_ref": source_ref, "source_kind": source_kind}
            try:
                started = time.perf_counter()
                text = self._read_live_source(record_id, meta)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                if elapsed_ms > LIVE_CHECK_LIMIT_MS:
                    raise TimeoutError(
                        f"live check took {elapsed_ms:.1f} ms, over the "
                        f"{LIVE_CHECK_LIMIT_MS:g} ms time limit"
                    )
                fresh = self._live_value_from_source(meta, text)
                current = str(meta.get("live_value") or "").strip()
                if current and normalize_text(fresh) == normalize_text(current):
                    self.verify_record(
                        record_id,
                        current,
                        source=source_ref,
                        source_kind=source_kind,
                        confidence=float(hit.confidence),
                    )
                    hit.meta = dict(self.records.require(record_id, all_projects=True).get("meta") or {})
                else:
                    corrected = self.verify_record(
                        record_id,
                        fresh,
                        source=source_ref,
                        source_kind=source_kind,
                        confidence=float(hit.confidence),
                    )
                    hits[index] = self._hit_for_record(
                        hit, self.records.require(corrected["record_id"], all_projects=True)
                    )
            except Exception as exc:  # noqa: BLE001 - the mark is the product
                reason = f"live check could not run: {exc}"
                try:
                    self.mark_record_unverified(record_id, reason)
                except Exception:  # noqa: BLE001 - keep the hit usable
                    pass
                updated = self.records.get(record_id, all_projects=True)
                if updated is not None:
                    hit.meta = dict(updated.get("meta") or {})
        return hits

    def _with_verification_marks(
        self, hits: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Put the unverified mark in the text the prompt actually reads.

        The reader is in the serving package and is not edited for this rule.
        A record whose source could not be checked carries the mark here, so
        the same content reaches every reader.
        """

        for hit in hits:
            meta = hit.get("meta") or {}
            content = str(hit.get("content") or "")
            status = meta.get("check_status")
            legacy = status is None and hit.get("kind") != "procedural"
            if status != "unverified" and not legacy:
                continue
            if content.startswith("UNVERIFIED MEMORY"):
                continue
            reason = str(
                meta.get("check_reason")
                or ("no live check is recorded" if legacy else "no live source has checked it")
            )
            checked = str(meta.get("checked_at") or "never")
            hit["content"] = (
                f"UNVERIFIED MEMORY (record {hit.get('record_id')}, checked {checked}): "
                f"{reason}. Treat it as evidence, not as current truth.\n{content}"
            )
        return hits

    def search(
        self,
        query: str,
        limit: int = 20,
        kinds: Iterable[str] | None = None,
        live_check: bool = True,
        project_id: str = DEFAULT_PROJECT,
    ) -> list[dict[str, Any]]:
        """Hybrid records, with a matching current procedure first.

        A procedure is a memory record too, so the serving reader needs no new
        branch: its record is put at the front of this list, and the prompt
        builder carries the name and ordered steps in the normal block.
        """

        project_id = clean_project_id(project_id)
        kind_filter = None if kinds is None else tuple(kinds)
        hits = self.retriever.search(
            query, limit=limit, kinds=kind_filter, project_id=project_id
        )
        allowed_procedures = kind_filter is None or "procedural" in set(kind_filter)
        if not allowed_procedures:
            if live_check:
                hits = self._check_live_hits(hits)
            return self._with_verification_marks([hit.to_dict() for hit in hits])
        if self.expire_stale_procedures(project_id=project_id):
            # Expiry changes the record status, so rerun the record search once
            # rather than returning a stale hit from the old candidate list.
            hits = self.retriever.search(
                query, limit=limit, kinds=kind_filter, project_id=project_id
            )
        procedure_hits: list[Hit] = []
        for procedure in self.records.match_procedures(query, project_id=project_id):
            record = self.records.get(
                str(procedure.get("record_id") or ""), project_id=project_id
            )
            if record is None or record["tombstoned"] or record["status"] not in (
                "active",
                "disputed",
            ):
                continue
            procedure_hits.append(
                Hit(
                    record_id=record["id"],
                    kind=record["kind"],
                    content=record["content"],
                    summary=record.get("summary"),
                    confidence=float(record["confidence"]),
                    importance=float(record["importance"]),
                    status=record["status"],
                    created_at=record["created_at"],
                    updated_at=record["updated_at"],
                    tags=list(record.get("tags") or []),
                    source_ids=[source["raw_id"] for source in record["sources"]],
                    score=1.0,
                    channels=["procedure"],
                    meta=dict(record.get("meta") or {}),
                    project_id=str(record.get("project_id") or DEFAULT_PROJECT),
                )
            )
            self.records.mark_procedure_used(str(procedure["id"]))
        if not procedure_hits:
            if live_check:
                hits = self._check_live_hits(hits)
            return self._with_verification_marks([hit.to_dict() for hit in hits])
        procedure_ids = {hit.record_id for hit in procedure_hits}
        ordinary = [hit for hit in hits if hit.record_id not in procedure_ids]
        ordered = procedure_hits + ordinary
        # Keep the old vector-first union for ordinary searches, but the caller
        # asked for at least ``limit`` and a procedure must not be pushed out.
        if live_check:
            ordered = self._check_live_hits(ordered)
        return self._with_verification_marks(
            [hit.to_dict() for hit in ordered[: max(limit, len(procedure_hits))]]
        )

    def pack(
        self,
        query: str,
        budget: str = "standard",
        max_tokens: int | None = None,
        reason: str | None = None,
        kinds: Iterable[str] | None = None,
        include_graph: bool = True,
        persist: bool = True,
        project_id: str = DEFAULT_PROJECT,
    ) -> EvidencePack:
        # GraphRAG owns both retrieval paths so graph expansion and the stored
        # evidence-plan metadata cannot diverge.
        if include_graph:
            return self.graphrag.retrieve(
                query,
                budget=budget,
                max_tokens=max_tokens,
                reason=reason,
                kinds=kinds,
                persist=persist,
                project_id=project_id,
            )
        return self.graphrag.vector_only(
            query,
            budget=budget,
            max_tokens=max_tokens,
            reason=reason,
            kinds=kinds,
            persist=persist,
            project_id=project_id,
        )

    def prune_evidence_packs(self, keep: int | None = None) -> int:
        """Keep the newest ``keep`` packs and delete the rest (ML-17 / GR-04)."""

        keep = self.config.evidence_pack_retention if keep is None else int(keep)
        if keep < 0:
            raise ValueError("keep must be non-negative")
        if keep == 0:
            cursor = self.con.execute("DELETE FROM evidence_pack")
            return int(cursor.rowcount)
        cursor = self.con.execute(
            "DELETE FROM evidence_pack WHERE id NOT IN ("
            "SELECT id FROM evidence_pack ORDER BY created_at DESC, rowid DESC LIMIT ?)",
            (keep,),
        )
        return int(cursor.rowcount)

    def derive_associative(self, project_id: str | None = None) -> dict[str, int]:
        """Derive rebuildable associative links from the typed graph.

        An associative record is a view over an edge, not a second source of
        truth: it names the edge and the source record, and it can be deleted
        and recreated without touching the graph or raw bytes. Each derived
        record keeps the edge's project; an alpha edge never becomes a default
        record that every project can read.
        """

        created = 0
        skipped = 0
        edges = self.graph.edges(
            project_id=project_id,
            all_projects=project_id is None,
        )
        for edge in edges:
            edge_project = clean_project_id(str(edge.get("project_id") or DEFAULT_PROJECT))
            src = self.graph.node(edge["src"], project_id=edge_project)
            dst = self.graph.node(edge["dst"], project_id=edge_project)
            if src is None or dst is None:
                continue
            content = f"{src['name']} ({src['type']}) --{edge['relation']}--> {dst['name']} ({dst['type']})"
            canonical = normalize_text(content)
            existing = self.records.find_by_hash(
                sha256_text(canonical), project_id=edge_project
            )
            if existing is not None and not existing["tombstoned"]:
                skipped += 1
                continue
            source_record = edge.get("source_record")
            source = (
                self.records.get(source_record, project_id=edge_project)
                if source_record
                else None
            )
            raw_id = source.get("raw_id") if source else None
            if raw_id is None:
                skipped += 1
                continue
            record_id = self.records.create(
                "associative",
                content,
                project_id=edge_project,
                raw_id=raw_id,
                confidence=float(edge.get("confidence", 0.5)),
                importance=0.55,
                tags=["derived", "associative"],
                summary=f"Graph link {edge['relation']}",
                meta={
                    "derived": True,
                    "edge_id": edge["id"],
                    "source_record": source_record,
                    "extractor_version": self.config.extractor_version,
                },
                extractor_version=self.config.extractor_version,
            )
            record = self.records.require(record_id, all_projects=True)
            self.vector.upsert(
                record_id,
                embed_documents(self.embedder, [content])[0],
                record["content_hash"],
            )
            created += 1
        return {"created": created, "skipped": skipped, "edges": len(edges)}

    def rebuild_associative(self, project_id: str | None = None) -> dict[str, int]:
        """Drop derived associative views and rebuild them from the graph."""

        rows = self.con.execute(
            "SELECT id, project_id FROM memory_record WHERE kind = 'associative' AND tombstoned = 0"
        ).fetchall()
        removed = 0
        for row in rows:
            if project_id is not None and str(row["project_id"]) != clean_project_id(project_id):
                continue
            record = self.records.get(
                row["id"], project_id=project_id if project_id is not None else None
            )
            if record is None or not (record.get("meta") or {}).get("derived"):
                continue
            self.forget(
                row["id"], reason="rebuild-associative", purge_raw=False, confirm=True
            )
            removed += 1
        result = self.derive_associative(project_id=project_id)
        result["removed"] = removed
        return result

    @property
    def graphrag(self):
        """The bounded graph-expansion retriever over this fabric's stores."""

        if self._graphrag is None:
            from .graphrag import GraphRAG

            self._graphrag = GraphRAG(self.retriever, self.graph, raw_store=self.raw)
        return self._graphrag

    def evidence(self, query: str, **kwargs: Any) -> dict[str, Any]:
        pack = self.pack(query, **kwargs)
        payload = pack.to_dict()
        payload["rendered"] = pack.rendered
        return payload

    # -- mutation -----------------------------------------------------------

    def edit(
        self,
        record_id: str,
        *,
        content: str | None = None,
        summary: str | None = None,
        confidence: float | None = None,
        tags: Sequence[str] | None = None,
        reason: str = "edit",
        actor: str = "human",
    ) -> dict[str, Any]:
        with self.transaction():
            before = self.records.require(record_id, all_projects=True)
            revision = self.records.edit(
                record_id,
                content=content,
                summary=summary,
                confidence=confidence,
                tags=tags,
                reason=reason,
                actor=actor,
            )
            after = self.records.require(record_id, all_projects=True)
            changed = normalize_text(after["content"]) != normalize_text(before["content"])
            if changed:
                self.vector.upsert(
                    record_id,
                    embed_documents(self.embedder, [after["content"]])[0],
                    after["content_hash"],
                )
            return {
                "record_id": record_id,
                "revision": revision,
                "changed": changed,
                "status": after["status"],
            }

    def _purge_assertions(self, record_id: str) -> int:
        """Delete the record's assertions and any contradiction that cites them."""

        rows = self.con.execute(
            "SELECT id FROM assertion WHERE record_id = ?", (record_id,)
        ).fetchall()
        assertion_ids = [row["id"] for row in rows]
        if not assertion_ids:
            return 0
        placeholders = ",".join("?" for _ in assertion_ids)
        self.con.execute(
            f"DELETE FROM contradiction WHERE assertion_a IN ({placeholders}) "
            f"OR assertion_b IN ({placeholders})",
            (*assertion_ids, *assertion_ids),
        )
        self.con.execute("DELETE FROM assertion WHERE record_id = ?", (record_id,))
        return len(assertion_ids)

    def _redact_evidence_packs(self, record_id: str) -> int:
        """Remove a forgotten record from every stored evidence pack.

        The pack row is kept as an audit trail, but its rendered text and item
        list are rebuilt without the forgotten record. Deleting the row instead
        would hide that the pack ever existed.
        """

        rows = self.con.execute(
            "SELECT id, query, budget, tokens, sources FROM evidence_pack"
        ).fetchall()
        redacted = 0
        for row in rows:
            try:
                items = json.loads(row["sources"] or "[]")
            except (TypeError, ValueError):
                continue
            if not isinstance(items, list):
                continue
            kept = [
                item
                for item in items
                if not (isinstance(item, dict) and item.get("record_id") == record_id)
            ]
            if len(kept) == len(items):
                continue
            rebuilt = [
                EvidenceItem(
                    record_id=str(item.get("record_id") or ""),
                    kind=str(item.get("kind") or "unknown"),
                    quote=str(item.get("quote") or ""),
                    summary=item.get("summary"),
                    confidence=float(item.get("confidence") or 0.0),
                    channels=list(item.get("channels") or []),
                    source_ids=list(item.get("source_ids") or []),
                    truncated=bool(item.get("truncated")),
                )
                for item in kept
                if isinstance(item, dict)
            ]
            # The stored numbers must describe the stored text, so recompute
            # both from the surviving items with the pack builder's arithmetic.
            tokens = sum(
                token_estimate(item.quote) + (token_estimate(item.summary) if item.summary else 0)
                for item in rebuilt
            )
            confidence = sum(item.confidence for item in rebuilt) / len(rebuilt) if rebuilt else 0.0
            rendered = render_evidence_pack(row["query"], row["budget"], rebuilt, tokens)
            self.con.execute(
                "UPDATE evidence_pack SET sources = ?, rendered = ?, tokens = ?, "
                "confidence = ? WHERE id = ?",
                (
                    json_dumps([item.to_dict() for item in rebuilt]),
                    rendered,
                    tokens,
                    confidence,
                    row["id"],
                ),
            )
            redacted += 1
        return redacted

    def _vault_note_path(self, record: dict[str, Any]) -> Path | None:
        """The mirror note for a record, using the mirror's own stem rule."""

        vault = getattr(self, "vault", None)
        root = getattr(vault, "vault", None)
        stem = getattr(vault, "_memory_stem", None)
        if root is None or not callable(stem):
            return None
        try:
            return Path(root) / "01-Memory" / f"{stem(record)}.md"
        except (IndexError, KeyError, TypeError, ValueError):
            # A tombstoned record can have an empty body, so the mirror's title
            # rule cannot build a stem. There is nothing left to remove.
            return None

    @staticmethod
    def _unlink_note(path: Path | None) -> str | None:
        """Delete one mirror note; a missing file or a read-only vault is a no-op."""

        if path is None:
            return None
        try:
            if not path.is_file():
                return None
            path.unlink()
        except OSError:
            return None
        return str(path)

    def forget(
        self,
        record_id: str,
        reason: str = "forget",
        purge_raw: bool = True,
        *,
        confirm: bool = False,
    ) -> dict[str, Any]:
        if confirm is not True:
            raise PermissionError(
                "forget requires explicit confirmation (confirm=True); nothing was deleted"
            )
        with self.transaction():
            record = self.records.require(record_id, all_projects=True)
            raw_ids = [source["raw_id"] for source in record.get("sources", [])]
            if record.get("raw_id") and record["raw_id"] not in raw_ids:
                raw_ids.append(record["raw_id"])
            self.records.tombstone(record_id, reason=reason)
            self.vector.delete(record_id)
            graph_result = self.graph.remove_record_mentions(record_id)
            assertions_removed = self._purge_assertions(record_id)
            packs_redacted = self._redact_evidence_packs(record_id)
            purged: list[str] = []
            if purge_raw:
                for raw_id in raw_ids:
                    if self.raw.refcount(raw_id) == 0 and self.raw.exists(raw_id):
                        self.raw.purge(raw_id, force=True)
                        purged.append(raw_id)
            audit = self.integrity.deletion_audit(record_id)
            note_path = self._vault_note_path(record)
            result = {
                "record_id": record_id,
                "deleted": True,
                "raw_purged": purged,
                "graph": graph_result,
                "assertions_removed": assertions_removed,
                "packs_redacted": packs_redacted,
                "audit": audit,
            }
        # The mirror note is removed only after the transaction commits, so a
        # rollback never leaves the store without its mirror.
        result["vault_note_removed"] = self._unlink_note(note_path)
        return result

    def supersede(self, old_id: str, new_id: str, reason: str = "superseded") -> None:
        with self.transaction():
            self.records.supersede(old_id, new_id, reason=reason)

    def add_fact(
        self,
        record_id: str,
        subject: str,
        predicate: str,
        object_: str,
        polarity: Any = 1,
        confidence: float = 0.6,
        subject_type: str = "concept",
        object_type: str = "concept",
    ) -> dict[str, Any]:
        with self.transaction():
            record = self.records.require(record_id, all_projects=True)
            project_id = str(record.get("project_id") or DEFAULT_PROJECT)
            assertion_id = add_assertion(
                self.con,
                record_id,
                subject,
                predicate,
                object_,
                _polarity(polarity),
                confidence,
                meta={"subject_type": subject_type, "object_type": object_type},
                project_id=project_id,
            )
            subject_node = self.graph.upsert_node(
                subject_type,
                subject,
                confidence=confidence,
                source_record=record_id,
                project_id=project_id,
            )
            object_node = self.graph.upsert_node(
                object_type,
                object_,
                confidence=confidence,
                source_record=record_id,
                project_id=project_id,
            )
            relation = predicate if _polarity(polarity) > 0 else f"not_{predicate}"
            edge_id = self.graph.add_edge(
                subject_node,
                object_node,
                relation,
                source_record=record_id,
                confidence=confidence,
                project_id=project_id,
            )
            return {"assertion_id": assertion_id, "edge_id": edge_id}

    # -- contradictions -----------------------------------------------------

    def contradictions(
        self, project_id: str = DEFAULT_PROJECT
    ) -> list[dict[str, Any]]:
        return list_open(self.con, project_id=project_id)

    def _mark_losing_edge(self, assertion_id: str) -> int:
        """Close the graph edge that the rejected assertion created (GK-02).

        Without this the graph keeps asserting both sides of a resolved
        contradiction, because ``add_edge`` only ever raises confidence.
        """

        row = self.con.execute(
            "SELECT record_id, predicate, polarity FROM assertion WHERE id = ?",
            (assertion_id,),
        ).fetchone()
        if row is None:
            return 0
        relation = str(row["predicate"])
        if int(row["polarity"]) < 0:
            relation = "not_" + relation
        relation_key = re.sub(r"[^a-z0-9_]+", "_", relation.casefold()).strip("_")
        cursor = self.con.execute(
            "UPDATE graph_edge SET status = 'contradicted' "
            "WHERE source_record = ? AND relation = ? AND status = 'asserted'",
            (row["record_id"], relation_key),
        )
        return int(cursor.rowcount)

    def resolve_contradiction(
        self, contradiction_id: str, resolution: str, winner: str | None = None
    ) -> dict[str, Any]:
        with self.transaction():
            row = self.con.execute(
                "SELECT assertion_a, assertion_b FROM contradiction WHERE id = ?",
                (contradiction_id,),
            ).fetchone()
            result = resolve_contradiction(self.con, contradiction_id, resolution, winner)
            if row is not None and winner in (row["assertion_a"], row["assertion_b"]):
                loser = row["assertion_b"] if winner == row["assertion_a"] else row["assertion_a"]
                result["edges_contradicted"] = self._mark_losing_edge(loser)
            return result

    def assertions(
        self, record_id: str, project_id: str | None = None
    ) -> list[dict[str, Any]]:
        if project_id is None:
            record = self.records.get(record_id, all_projects=True)
            project_id = str(record.get("project_id")) if record else None
        return assertions_for(self.con, record_id, project_id=project_id)

    # -- procedures ---------------------------------------------------------

    def add_procedure(
        self,
        name: str,
        steps: Sequence[str],
        trigger: str | None = None,
        preconditions: Sequence[str] = (),
        *,
        project_id: str = DEFAULT_PROJECT,
    ) -> str:
        """Compatibility writer for a bare procedure row."""

        return self.records.add_procedure(
            name, steps, trigger, preconditions, project_id=project_id
        )

    @staticmethod
    def _procedure_text(
        name: str,
        steps: Sequence[str],
        task: str,
        outcome: str,
        confidence: float,
        trigger: str | None,
        source: str | None = None,
    ) -> str:
        lines = [
            f"PROCEDURE: {name}",
            f"TASK: {task}",
            f"OUTCOME: {outcome}",
            f"CONFIDENCE: {confidence:.2f}",
        ]
        if trigger:
            lines.append(f"TRIGGER: {trigger}")
        if source:
            lines.append(f"SOURCE: {source}")
        lines.append("STEPS:")
        lines.extend(f"{index}. {step}" for index, step in enumerate(steps, start=1))
        return "\n".join(lines)

    def verify_record(
        self,
        record_id: str,
        live_value: str,
        *,
        source: str,
        source_kind: str,
        confidence: float = 1.0,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Reconcile an evidence record with a trusted live value.

        A file, code path or tool result is trusted. A model guess is not. If
        the live value differs, the old record is left in place, dated and
        marked superseded, and a new current record carries the live value plus
        a plain-word disagreement notice. The search path returns the live
        record, never the old one as current.
        """

        kind = str(source_kind or "").strip().casefold()
        if kind not in {"file", "code", "tool"}:
            raise ValueError("source_kind must be file, code or tool; a model guess is not evidence")
        clean_source = str(source or "").strip()
        if not clean_source:
            raise ValueError("source must name the file, code path or tool result")
        if kind in {"file", "code"}:
            source_path = Path(clean_source)
            if not source_path.is_absolute():
                source_path = self.config.root / source_path
            if kind == "file" and not source_path.is_file():
                raise ValueError(f"source file does not exist: {clean_source}")
            if kind == "code" and not source_path.exists():
                raise ValueError(f"source code path does not exist: {clean_source}")
        clean_live = str(live_value or "").strip()
        if not clean_live:
            raise ValueError("live_value must not be empty")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        old = self.records.require(str(record_id), all_projects=True)
        record_project = clean_project_id(str(old.get("project_id") or DEFAULT_PROJECT))
        if project_id is not None and clean_project_id(project_id) != record_project:
            raise ValueError(
                f"record {record_id} belongs to {record_project!r}, not {project_id!r}"
            )
        if old["tombstoned"]:
            raise ValueError(f"record {record_id} is tombstoned")
        if old["status"] != "active":
            raise ValueError(
                f"record {record_id} is {old['status']}; correct the current active record instead"
            )
        checked_at = now_iso()
        old_meta = dict(old.get("meta") or {})
        # A correction record's full text is the notice, not the claim. Compare
        # the stored live value when there is one, or every turn would correct
        # its own correction again.
        current_claim = str(old_meta.get("live_value") or old["content"])
        if normalize_text(current_claim) == normalize_text(clean_live):
            current_meta = {
                **old_meta,
                "checked_at": checked_at,
                "check_status": "verified",
                "changed_since": False,
                "source_kind": kind,
                "source_ref": clean_source,
            }
            self.con.execute(
                "UPDATE memory_record SET meta = ? WHERE id = ?",
                (json_dumps(current_meta), old["id"]),
            )
            return {
                "changed": False,
                "record_id": old["id"],
                "old_record_id": old["id"],
                "checked_at": checked_at,
                "source_kind": kind,
                "live_value": clean_live,
            }

        old_date = str(old.get("created_at") or "unknown")
        notice = (
            f"LIVE VALUE (verified from {kind}: {clean_source} at {checked_at}): {clean_live}\n"
            f"MEMORY CHECK: record {old['id']} was recorded {old_date} with confidence "
            f"{float(old['confidence']):.2f}. The current {kind} disagrees. The live value "
            f"above is used. The old record is kept as superseded and dated {checked_at}."
        )
        with self.transaction():
            observed = self.observe(
                notice,
                kind=old["kind"],
                project_id=record_project,
                source=clean_source,
                confidence=float(confidence),
                meta={
                    "check_status": "verified",
                    "checked_at": checked_at,
                    "changed_since": False,
                    "source_kind": kind,
                    "source_ref": clean_source,
                    "supersedes": old["id"],
                    "old_created_at": old_date,
                    "old_confidence": float(old["confidence"]),
                    "live_value": clean_live,
                    **{
                        key: old_meta[key]
                        for key in ("source_pattern", "live_template", "source_value_group")
                        if key in old_meta
                    },
                },
                extract=False,
                check_near=False,
                _transaction=False,
            )
            self.records.supersede(
                old["id"],
                observed["record_id"],
                reason="live source disagrees",
            )
            superseded_meta = {
                **old_meta,
                "checked_at": checked_at,
                "changed_since": True,
                "check_status": "superseded",
                "source_kind": kind,
                "source_ref": clean_source,
                "superseded_at": checked_at,
                "superseded_by": observed["record_id"],
                "superseded_reason": "live source disagrees",
                "live_value": clean_live,
            }
            self.con.execute(
                "UPDATE memory_record SET meta = ? WHERE id = ?",
                (json_dumps(superseded_meta), old["id"]),
            )
        return {
            "changed": True,
            "record_id": observed["record_id"],
            "old_record_id": old["id"],
            "checked_at": checked_at,
            "source_kind": kind,
            "live_value": clean_live,
        }

    def mark_record_unverified(self, record_id: str, reason: str) -> dict[str, Any]:
        """Keep a current record but mark that its live source could not be checked."""

        old = self.records.require(str(record_id), all_projects=True)
        if old["tombstoned"]:
            raise ValueError(f"record {record_id} is tombstoned")
        clean_reason = str(reason or "").strip()
        if not clean_reason:
            raise ValueError("an unverified record needs a plain reason")
        checked_at = now_iso()
        meta = {
            **dict(old.get("meta") or {}),
            "checked_at": checked_at,
            "check_status": "unverified",
            "changed_since": None,
            "check_reason": clean_reason,
        }
        self.con.execute(
            "UPDATE memory_record SET meta = ? WHERE id = ?",
            (json_dumps(meta), old["id"]),
        )
        return {"record_id": old["id"], "check_status": "unverified", "checked_at": checked_at}

    def save_procedure(
        self,
        name: str,
        steps: Sequence[str],
        *,
        task: str,
        outcome: str,
        confidence: float = 0.5,
        trigger: str | None = None,
        preconditions: Sequence[str] = (),
        source: str | None = None,
        project_id: str = DEFAULT_PROJECT,
    ) -> dict[str, Any]:
        """Save a procedure from a finished task and keep one current version.

        The procedure row is the rule table. The procedural memory record is
        the searchable arm that the serving prompt already reads. Same
        normalised name plus same body is a duplicate; same name plus a change
        creates a version and marks the old row with a date. An outcome change
        also marks the old row stale.
        """

        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("procedure name must not be empty")
        if not str(task or "").strip():
            raise ValueError("procedure task must not be empty")
        if not str(outcome or "").strip():
            raise ValueError("procedure outcome must not be empty")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        project_id = clean_project_id(project_id)
        clean_steps = [str(step).strip() for step in steps if str(step).strip()]
        if not clean_steps:
            raise ValueError("procedure needs at least one non-empty step")
        clean_preconditions = [
            str(item).strip() for item in preconditions if str(item).strip()
        ]
        key = self.records.procedure_key(clean_name)
        with self.transaction():
            current = next(
                (
                    row
                    for row in self.records.current_procedures(project_id=project_id)
                    if self.records.procedure_key(str(row["name"])) == key
                    and str(row.get("project_id")) == project_id
                ),
                None,
            )
            if current is not None:
                same = (
                    list(current["steps"]) == clean_steps
                    and str(current["task"]) == str(task).strip()
                    and str(current["outcome"]) == str(outcome).strip()
                    and float(current["confidence"]) == float(confidence)
                    and str(current.get("trigger") or "") == str(trigger or "")
                )
                if same:
                    return {
                        "created": False,
                        "duplicate": True,
                        "procedure_id": current["id"],
                        "record_id": current.get("record_id"),
                        "version": int(current["version"]),
                        "superseded": None,
                    }
            version = self.records.next_procedure_version(
                clean_name, project_id=project_id
            )
            content = self._procedure_text(
                clean_name,
                clean_steps,
                str(task).strip(),
                str(outcome).strip(),
                float(confidence),
                trigger,
                source=source,
            )
            observed = self.observe(
                content,
                kind="procedural",
                tags=("procedure",),
                summary=f"Procedure: {clean_name}",
                meta={
                    "procedure_name": clean_name,
                    "task": str(task).strip(),
                    "outcome": str(outcome).strip(),
                    "confidence": float(confidence),
                    "trigger": trigger,
                    "version": version,
                    "corpus": "procedural-memory",
                    "check_status": "verified" if source else "unverified",
                    "checked_at": now_iso(),
                    "changed_since": False if source else None,
                    "source_kind": "file" if source else None,
                    "source_ref": source,
                    "check_reason": None if source else "procedure has no live source",
                },
                source=source,
                project_id=project_id,
                extract=False,
                check_near=False,
            )
            procedure_id = self.records.insert_procedure(
                name=clean_name,
                version=version,
                trigger=trigger,
                steps=clean_steps,
                preconditions=clean_preconditions,
                task=str(task).strip(),
                outcome=str(outcome).strip(),
                confidence=float(confidence),
                record_id=observed["record_id"],
                project_id=project_id,
            )
            superseded: dict[str, Any] | None = None
            if current is not None:
                outcome_changed = str(current["outcome"]) != str(outcome).strip()
                reason = "outcome changed" if outcome_changed else "steps changed"
                self.records.supersede_procedure(
                    current["id"],
                    procedure_id,
                    stale=outcome_changed,
                    reason=reason,
                )
                superseded = {
                    "procedure_id": current["id"],
                    "version": int(current["version"]),
                    "stale": outcome_changed,
                    "reason": reason,
                }
            return {
                "created": True,
                "duplicate": False,
                "procedure_id": procedure_id,
                "record_id": observed["record_id"],
                "version": version,
                "superseded": superseded,
            }

    def record_procedure_outcome(self, procedure_id: str, success: bool) -> None:
        self.records.record_procedure_outcome(procedure_id, success)

    def procedures(self, project_id: str | None = DEFAULT_PROJECT) -> list[dict[str, Any]]:
        return self.records.procedures(project_id=project_id)

    def current_procedures(
        self, project_id: str | None = DEFAULT_PROJECT
    ) -> list[dict[str, Any]]:
        return self.records.current_procedures(project_id=project_id)

    def mark_procedure_stale(
        self,
        name_or_id: str,
        reason: str = "manual",
        *,
        project_id: str = DEFAULT_PROJECT,
    ) -> dict[str, Any]:
        rows = [
            row
            for row in self.records.procedures(project_id=project_id)
            if row["id"] == str(name_or_id)
            or self.records.procedure_key(str(row["name"]))
            == self.records.procedure_key(str(name_or_id))
        ]
        current = [row for row in rows if row["stale"] == 0 and not row["superseded_by"]]
        if not current:
            raise KeyError(f"no current procedure {name_or_id!r}")
        for row in current:
            self.records.mark_procedure_stale(str(row["id"]), reason)
        return {"stale": len(current), "reason": reason}

    def expire_stale_procedures(
        self, stale_after_days: int | None = None, *, project_id: str | None = None
    ) -> int:
        """Mark current procedures not used within the configured time stale."""

        days = self.config.procedure_stale_days if stale_after_days is None else int(stale_after_days)
        if days <= 0:
            return 0
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        expired = 0
        exact = clean_project_id(project_id) if project_id is not None else None
        for procedure in self.records.current_procedures(project_id=project_id):
            if exact is not None and str(procedure.get("project_id")) != exact:
                continue
            stamp = procedure.get("last_used_at") or procedure.get("created_at") or procedure.get("updated_at")
            if not stamp:
                continue
            try:
                used = datetime.strptime(str(stamp), "%Y-%m-%dT%H:%M:%SZ").replace(
                    tzinfo=timezone.utc
                )
            except ValueError:
                continue
            if used < cutoff:
                self.records.mark_procedure_stale(
                    str(procedure["id"]), f"not used for {days} days"
                )
                expired += 1
        return expired

    def erase_procedure(
        self,
        name_or_id: str,
        *,
        confirm: bool = False,
        project_id: str = DEFAULT_PROJECT,
    ) -> dict[str, Any]:
        """Erase every version by name, or one version by id, and every arm."""

        if confirm is not True:
            raise PermissionError(
                "erase_procedure requires explicit confirmation (confirm=True); "
                "nothing was deleted"
            )
        all_rows = self.records.procedures(project_id=project_id)
        target = next(
            (row for row in all_rows if row["id"] == str(name_or_id)),
            None,
        )
        key = self.records.procedure_key(
            str(target["name"]) if target is not None else str(name_or_id)
        )
        rows = [
            row
            for row in all_rows
            if self.records.procedure_key(str(row["name"])) == key
        ]
        if not rows:
            raise KeyError(f"no procedure {name_or_id!r}")
        record_ids = [str(row["record_id"]) for row in rows if row.get("record_id")]
        with self.transaction():
            for record_id in record_ids:
                try:
                    self.forget(
                        record_id,
                        reason="procedure erased",
                        purge_raw=True,
                        confirm=True,
                    )
                except KeyError:
                    continue
            deleted = self.records.delete_procedure_rows([str(row["id"]) for row in rows])
        return {"procedure_rows": deleted, "records": len(record_ids)}

    # -- upkeep -------------------------------------------------------------

    def pass_(self, reason: str = "manual") -> dict[str, Any]:
        return self.consolidator.run(reason=reason)

    def ingest_inbox(self) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "ingested": 0,
            "duplicates_skipped": 0,
            "errors": [],
        }
        with self.transaction():
            self.consolidator._ingest_inbox(stats)
        return stats

    def export_vault(self) -> dict[str, Any]:
        return self.vault.sync()

    def audit(self) -> dict[str, Any]:
        result = self.integrity.audit()
        result["report"] = self.integrity.write_report(result)
        return result

    # -- stats --------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        record_stats = self.records.stats()
        open_contradictions = contradiction_stats(self.con)
        passes = self.con.execute("SELECT COUNT(*) AS n FROM pass_run").fetchone()["n"]
        vectors = self.vector.stats()
        return {
            "version": VERSION,
            "root": str(self.config.root),
            "vault": str(self.config.vault),
            "database": str(self.config.db_path),
            "embedder": self.embedder.name,
            "records": record_stats["records"],
            "by_kind": record_stats["by_kind"],
            "disputed": record_stats["disputed"],
            "sessions": record_stats["sessions"],
            "procedures": record_stats["procedures"],
            "raw": self.raw.stats(),
            "lexical_documents": self.lexical.document_count(),
            "vectors": vectors,
            "graph": self.graph.stats(),
            "contradictions": open_contradictions,
            "passes": int(passes),
            "last_pass": (self.con.execute("SELECT MAX(id) AS n FROM pass_run").fetchone()["n"]),
        }


def open_memory(root: str | Path | None = None, embedder: Embedder | None = None) -> MemoryFabric:
    paths = ProjectPaths.from_env(root) if root else ProjectPaths.from_env()
    return MemoryFabric(MemoryConfig.from_paths(paths), embedder=embedder)


__all__ = [
    "MemoryFabric",
    "open_memory",
    "register_embedder",
    "graph_evidence_items",
    "VERSION",
]
