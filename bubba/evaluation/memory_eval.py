"""S0 memory retrieval evaluation: recall@5, recall@20 and latency.

This module measures the **current** memory store, not a synthetic one. It has
one hard safety rule: it never opens ``E:\\BubbaAI\\store`` for writing. A
direct read-only SQLite open of a WAL database still touches its ``-shm`` file,
so the runner copies the database and its WAL to a temporary snapshot on E:
(outside both project folders), folds the WAL into the copy, and reads the copy
with ``immutable=1``. The source file hashes and the snapshot hashes are written
into the result, so the measurement can be checked.

Metrics:

* ``recall@k`` -- share of questions with at least one gold record in the top k.
  Gold records are all records that carry the answer, including summaries.
* ``strict_all@k`` -- share of questions where every required record is in the
  top k. This is the honest number for multi-hop questions.
* ``mrr@20`` -- mean reciprocal rank of the first gold record.

State questions (working and procedural tiers) are checked against the store
directly and are not part of recall, because they are not record retrieval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sqlite3
import statistics
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..cognition.memory.config import MemoryConfig
from ..cognition.memory.embeddings import HashingEmbedder, VectorIndex
from ..cognition.memory.lexical import LexicalIndex
from ..cognition.memory.records import RecordStore
from ..cognition.memory.retrieval import Retriever

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUESTIONS = PROJECT_ROOT / "data" / "eval" / "memory" / "questions.jsonl"
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "memory-eval.json"
DEFAULT_OUT = PROJECT_ROOT / "data" / "eval" / "memory" / "results_s0.json"
K_VALUES = (5, 20)
MAX_K = max(K_VALUES)


def _norm(value: Any) -> str:
    """A comparison form: casefold, drop commas and quotes, collapse whitespace."""

    text = str(value or "").casefold().replace(",", "").replace('"', "")
    return " ".join(text.split())


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class EvalConfig:
    store_db: Path
    vector_dir: Path
    snapshot_root: Path

    @classmethod
    def from_file(cls, path: Path) -> EvalConfig:
        payload = json.loads(path.read_text(encoding="utf-8"))
        store_value = os.environ.get("BUBBA_MEMORY_DB") or payload.get("store_db")
        vector_value = os.environ.get("BUBBA_MEMORY_VECTORS") or payload.get("vector_dir")
        if not store_value or not vector_value:
            # The live path has one owner: memory_root in the serving config.
            # The evaluator is read-only and derives this path from it.
            serving = PROJECT_ROOT / "configs" / "serving-llamacpp.json"
            settings = json.loads(serving.read_text(encoding="utf-8"))
            memory_root = settings.get("memory_root")
            if not memory_root:
                raise ValueError(
                    f"{path} has no store path and {serving} has no memory_root"
                )
            store_value = str(Path(memory_root) / "store" / "memory.sqlite3")
            vector_value = str(Path(memory_root) / "store" / "vectors")
        store = Path(store_value)
        vectors = Path(vector_value)
        snapshots = Path(
            os.environ.get("BUBBA_EVAL_TMP")
            or payload.get("snapshot_root")
            or "E:/BubbaAIv2-tmp"
        )
        return cls(store, vectors, snapshots)

    def check(self) -> None:
        for label, path in (("store", self.store_db), ("vector directory", self.vector_dir)):
            if str(path.drive).upper() not in {"E:", "F:"}:
                raise ValueError(
                    f"the {label} must be on E: or F:, not {path.drive!r}"
                )
        if not self.store_db.is_file():
            raise FileNotFoundError(f"memory store not found: {self.store_db}")
        if not self.vector_dir.is_dir():
            raise FileNotFoundError(f"vector directory not found: {self.vector_dir}")
        try:
            inside = self.snapshot_root.resolve().is_relative_to(PROJECT_ROOT.resolve())
        except AttributeError:  # pragma: no cover - Python < 3.9
            inside = str(self.snapshot_root.resolve()).startswith(str(PROJECT_ROOT.resolve()))
        if inside:
            raise ValueError(
                "the snapshot root must be outside the project: the store is private data"
            )
        if str(self.snapshot_root.drive).upper() not in {"E:", "F:"}:
            raise ValueError(
                f"the snapshot root must be on E: or F:, not {self.snapshot_root.drive!r}"
            )


@dataclass
class EvalQuestion:
    id: str
    tier: str
    type: str
    question: str
    answer: str
    gold_record_ids: list[str] = field(default_factory=list)
    required_record_ids: list[str] = field(default_factory=list)
    answer_aliases: list[str] = field(default_factory=list)
    check: str = "content"
    state_key: str | None = None
    note: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvalQuestion:
        return cls(
            id=str(payload["id"]),
            tier=str(payload["tier"]),
            type=str(payload["type"]),
            question=str(payload["question"]),
            answer=str(payload["answer"]),
            gold_record_ids=[str(value) for value in payload.get("gold_record_ids", [])],
            required_record_ids=[
                str(value) for value in payload.get("required_record_ids", [])
            ],
            answer_aliases=[str(value) for value in payload.get("answer_aliases", [])],
            check=str(payload.get("check") or "content"),
            state_key=(str(payload["state_key"]) if payload.get("state_key") else None),
            note=str(payload.get("note") or ""),
        )


def load_question_file(
    path: Path, *, minimum: int = 1, maximum: int | None = None
) -> list[EvalQuestion]:
    """Load a labelled set; the size bounds are for the set, not one global rule."""

    questions: list[EvalQuestion] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                questions.append(EvalQuestion.from_dict(json.loads(line)))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: bad question: {error}") from error
    if len(questions) < minimum:
        raise ValueError(f"the labelled set must hold at least {minimum} questions, not {len(questions)}")
    if maximum is not None and len(questions) > maximum:
        raise ValueError(f"the labelled set must hold at most {maximum} questions, not {len(questions)}")
    ids = [question.id for question in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("question ids must be unique")
    return questions


def load_questions(path: Path = DEFAULT_QUESTIONS) -> list[EvalQuestion]:
    return load_question_file(path, minimum=100, maximum=150)


class ReadOnlyVectorIndex(VectorIndex):
    """A VectorIndex that only reads an existing shard.

    ``VectorIndex.__init__`` creates the folder, an empty shard and a
    ``meta.json``. That is right on a write path and wrong on a measurement of
    the owner's store, so this subclass sets the read attributes directly and
    inherits ``search`` unchanged. The matrix cache is explicitly off: this
    path must not build a resident copy or write anything to the shard folder.
    """

    def __init__(self, shard: Path, connection: sqlite3.Connection, model: str, dim: int) -> None:
        if not Path(shard).is_file():
            raise FileNotFoundError(f"vector shard not found: {shard}")
        self.model = model
        self.dim = int(dim)
        self.con = connection
        self.directory = Path(shard).parent
        self.path = Path(shard)
        self.lock_path = self.directory / "vectors.lock"
        self.meta_path = self.directory / "meta.json"
        self.matrix_cache_enabled = False
        # The opt-out is explicit. The attributes also make it safe to enable
        # the inherited cache later without a partial initialisation.
        self._matrix_cache = None
        self._matrix_cache_lock = threading.Lock()


def open_readonly(db_path: Path) -> sqlite3.Connection:
    """Open a snapshot database read-only and immutable; no journal is written."""

    path = Path(db_path).resolve()
    uri = f"file:{path.as_posix()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    return connection


def snapshot_store(config: EvalConfig) -> tuple[Path, dict[str, Any]]:
    """Copy the live database and its WAL to E:, fold the WAL, return the copy.

    The copy is opened read-write **once** to checkpoint the WAL, then closed.
    No connection ever opens the source for writing, and the caller deletes the
    snapshot when the run ends.
    """

    config.check()
    config.snapshot_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = config.snapshot_root / f"s0-{stamp}-{uuid.uuid4().hex[:8]}"
    target.mkdir(parents=True)
    try:
        return _copy_snapshot(config, target)
    except BaseException:
        # A private copy must not survive a failed run.
        shutil.rmtree(target, ignore_errors=True)
        raise


def _copy_snapshot(config: EvalConfig, target: Path) -> tuple[Path, dict[str, Any]]:
    source = config.store_db
    wal = Path(str(source) + "-wal")
    shm = Path(str(source) + "-shm")
    before = {
        "db_sha256": _sha256(source),
        "wal_sha256": _sha256(wal),
        "shm_exists": shm.exists(),
        "source_mtimes_ns": {
            "db": source.stat().st_mtime_ns,
            "wal": wal.stat().st_mtime_ns if wal.exists() else None,
        },
    }

    copy = target / "memory.sqlite3"
    shutil.copy2(source, copy)
    if wal.exists():
        shutil.copy2(wal, target / "memory.sqlite3-wal")

    connection = sqlite3.connect(str(copy))
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        checkpoint = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        quick = connection.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        connection.close()
    for suffix in ("-wal", "-shm"):
        leftover = Path(str(copy) + suffix)
        if leftover.exists():
            leftover.unlink()

    tables = {}
    check = open_readonly(copy)
    try:
        for table in (
            "memory_record",
            "raw_blob",
            "graph_node",
            "graph_edge",
            "assertion",
            "procedure",
            "session",
            "working_slot",
        ):
            tables[table] = int(check.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"])
    finally:
        check.close()

    after = {
        "db_sha256": _sha256(source),
        "wal_sha256": _sha256(wal),
        "shm_exists": shm.exists(),
        "source_mtimes_ns": {
            "db": source.stat().st_mtime_ns,
            "wal": wal.stat().st_mtime_ns if wal.exists() else None,
        },
    }
    if before != after:
        raise RuntimeError(
            "the source store changed while it was being copied; retry when no writer is active"
        )

    return target, {
        "source_db": str(source),
        "snapshot_db": str(copy),
        "source_db_sha256": before["db_sha256"],
        "source_wal_sha256": before["wal_sha256"],
        "source_shm_existed": before["shm_exists"],
        "snapshot_sha256": _sha256(copy),
        "checkpoint": list(checkpoint) if checkpoint is not None else None,
        "quick_check": quick,
        "tables": tables,
        "source_mtime_ns": before["source_mtimes_ns"],
    }


@contextmanager
def snapshot_connection(config: EvalConfig, *, keep_snapshot: bool = False):
    """Create, open and delete the private snapshot exactly once."""

    snapshot, provenance = snapshot_store(config)
    connection = None
    try:
        connection = open_readonly(snapshot / "memory.sqlite3")
        yield connection, provenance
    finally:
        if connection is not None:
            connection.close()
        if keep_snapshot:
            print(f"snapshot kept at {snapshot}")
        else:
            shutil.rmtree(snapshot, ignore_errors=True)


def build_retriever(
    config: EvalConfig,
    connection: sqlite3.Connection,
    *,
    embedder: Any | None = None,
    vector_index: Any | None = None,
) -> tuple[Retriever, Any]:
    embedder = embedder or HashingEmbedder()
    if vector_index is None:
        shard = config.vector_dir / embedder.name / "vectors.f32"
        vector_index = ReadOnlyVectorIndex(shard, connection, embedder.name, embedder.dim)
    memory_config = MemoryConfig(
        root=config.store_db.parent.parent,
        store=config.vector_dir.parent,
        vault=PROJECT_ROOT / "vault",
        inbox=PROJECT_ROOT / "inbox",
        reports=PROJECT_ROOT / "reports",
        db_path=Path(config.store_db),
        embedder=embedder.name,
    )
    retriever = Retriever(
        memory_config,
        RecordStore(connection),
        LexicalIndex(connection),
        embedder,
        connection,
        vector_index=vector_index,
    )
    return retriever, embedder


def _record(connection: sqlite3.Connection, record_id: str) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT id, content, created_at, tombstoned FROM memory_record WHERE id = ?",
        (record_id,),
    ).fetchone()
    return dict(row) if row is not None else None


def _answers(question: EvalQuestion) -> list[str]:
    values = [question.answer, *question.answer_aliases]
    return [value for value in values if value]


def _answer_in_text(question: EvalQuestion, text: str) -> bool:
    haystack = _norm(text)
    return any(_norm(value) and _norm(value) in haystack for value in _answers(question))


def _answer_in_record(question: EvalQuestion, record: dict[str, Any]) -> bool:
    if question.check == "created_at":
        return _norm(question.answer) in _norm(record.get("created_at"))
    if question.check == "record_id":
        return _norm(question.answer) == _norm(record.get("id"))
    return _answer_in_text(question, str(record.get("content") or ""))


STATE_KEYS = {
    "open_session_count": "SELECT COUNT(*) AS value FROM session WHERE status = 'open'",
    "open_session_label": "SELECT label AS value FROM session WHERE status = 'open' "
    "ORDER BY started_at DESC LIMIT 1",
    "open_session_started_at": "SELECT started_at AS value FROM session WHERE status = 'open' "
    "ORDER BY started_at DESC LIMIT 1",
    "open_session_status": "SELECT status AS value FROM session WHERE status = 'open' "
    "ORDER BY started_at DESC LIMIT 1",
    "working_slot_count": "SELECT COUNT(*) AS value FROM working_slot",
    "procedure_count": "SELECT COUNT(*) AS value FROM procedure",
}


def state_value(connection: sqlite3.Connection, key: str) -> str:
    if key in STATE_KEYS:
        row = connection.execute(STATE_KEYS[key]).fetchone()
        return str(row["value"]) if row is not None else ""
    if key == "day_span":
        row = connection.execute(
            "SELECT MIN(created_at) AS first, MAX(created_at) AS last FROM memory_record"
            " WHERE tombstoned = 0"
        ).fetchone()
        first = datetime.fromisoformat(str(row["first"]).replace("Z", "+00:00"))
        last = datetime.fromisoformat(str(row["last"]).replace("Z", "+00:00"))
        return str((last.date() - first.date()).days)
    if key == "busiest_day":
        row = connection.execute(
            "SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS n FROM memory_record"
            " WHERE tombstoned = 0 GROUP BY day ORDER BY n DESC, day ASC LIMIT 1"
        ).fetchone()
        return str(row["day"]) if row is not None else ""
    if key == "latest_record_time":
        row = connection.execute(
            "SELECT MAX(created_at) AS value FROM memory_record WHERE tombstoned = 0"
        ).fetchone()
        return str(row["value"]) if row is not None else ""
    raise KeyError(f"unknown state key {key!r}")


def validate_questions(
    questions: Sequence[EvalQuestion],
    connection: sqlite3.Connection,
) -> dict[str, Any]:
    """Check every label against the store before any score is computed."""

    errors: list[str] = []
    by_tier: dict[str, int] = {}
    by_type: dict[str, int] = {}
    for question in questions:
        by_tier[question.tier] = by_tier.get(question.tier, 0) + 1
        by_type[question.type] = by_type.get(question.type, 0) + 1
        if question.state_key:
            actual = state_value(connection, question.state_key)
            if _norm(actual) != _norm(question.answer):
                errors.append(
                    f"{question.id}: state {question.state_key!r} is {actual!r}, "
                    f"not {question.answer!r}"
                )
            if question.gold_record_ids:
                errors.append(f"{question.id}: a state question must not name record ids")
            continue
        if not question.gold_record_ids:
            errors.append(f"{question.id}: no gold record ids")
            continue
        if not set(question.required_record_ids) <= set(question.gold_record_ids):
            errors.append(f"{question.id}: required ids are not a subset of gold ids")
        records = {}
        for record_id in question.gold_record_ids:
            record = _record(connection, record_id)
            if record is None:
                errors.append(f"{question.id}: gold record {record_id} does not exist")
                continue
            if record["tombstoned"]:
                errors.append(f"{question.id}: gold record {record_id} is tombstoned")
            records[record_id] = record
        required = question.required_record_ids or question.gold_record_ids[:1]
        if not any(_answer_in_record(question, records[record_id]) for record_id in records):
            errors.append(
                f"{question.id}: answer {question.answer!r} is not in any gold record"
            )
        if question.type == "multi_hop" and len(required) < 2:
            errors.append(f"{question.id}: a multi-hop question needs 2+ required records")
    return {
        "ok": not errors,
        "errors": errors,
        "count": len(questions),
        "by_tier": dict(sorted(by_tier.items())),
        "by_type": dict(sorted(by_type.items())),
        "retrieval_questions": sum(1 for question in questions if not question.state_key),
        "state_questions": sum(1 for question in questions if question.state_key),
    }


def hit_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> bool:
    return bool(set(ranked[:k]) & set(gold))


def strict_at_k(ranked: Sequence[str], required: Iterable[str], k: int) -> bool:
    wanted = set(required)
    return bool(wanted) and wanted <= set(ranked[:k])


def first_relevant_rank(ranked: Sequence[str], gold: Iterable[str]) -> int | None:
    gold = set(gold)
    for rank, record_id in enumerate(ranked, start=1):
        if record_id in gold:
            return rank
    return None


def latency_stats(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "count": len(ordered),
        "mean": round(statistics.fmean(ordered), 4),
        "p50": round(statistics.median(ordered), 4),
        "p95": round(ordered[p95_index], 4),
        "max": round(ordered[-1], 4),
    }


def _group(rows: Sequence[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(str(row[key]), []).append(row)
    summary: dict[str, dict[str, Any]] = {}
    for name, items in sorted(groups.items()):
        summary[name] = {
            "questions": len(items),
            "recall_at_5": round(sum(1 for item in items if item["hit_at_5"]) / len(items), 4),
            "recall_at_20": round(sum(1 for item in items if item["hit_at_20"]) / len(items), 4),
        }
    return summary


def run_questions(
    questions: Sequence[EvalQuestion],
    retriever: Retriever,
    connection: sqlite3.Connection,
    *,
    fusion: str = "legacy",
) -> dict[str, Any]:
    # Warm the two channels once; the first query pays import and page-cache cost.
    retriever.search("warm up the lexical and vector channels", limit=MAX_K)

    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    for question in questions:
        if question.state_key:
            actual = state_value(connection, question.state_key)
            rows.append(
                {
                    "id": question.id,
                    "tier": question.tier,
                    "type": question.type,
                    "question": question.question,
                    "kind": "state",
                    "answer": question.answer,
                    "actual": actual,
                    "ok": _norm(actual) == _norm(question.answer),
                    "latency_ms": 0.0,
                }
            )
            continue
        started = time.perf_counter()
        hits = retriever.search(question.question, limit=MAX_K, fusion=fusion)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latencies.append(elapsed_ms)
        ranked = [hit.record_id for hit in hits]
        # A conditional merge returns the union of two lists; MRR@20 must not
        # reward a gold record at rank 21-40. The other arms return 20, so this
        # is the same number for them.
        rank = first_relevant_rank(ranked[:MAX_K], question.gold_record_ids)
        # The same question through each channel alone, for the S0 diagnosis.
        # These calls are not part of the measured latency.
        lexical_ranked = [
            record_id
            for record_id, _score in retriever.lexical.search(question.question, limit=MAX_K)
        ]
        vector_ranked = [
            record_id
            for record_id, _score in retriever.vector_index.search(
                retriever.embedder.embed([question.question])[0], limit=MAX_K
            )
        ]
        rows.append(
            {
                "id": question.id,
                "tier": question.tier,
                "type": question.type,
                "question": question.question,
                "kind": "record",
                "answer": question.answer,
                "gold_record_ids": list(question.gold_record_ids),
                "required_record_ids": list(question.required_record_ids),
                "ranked": ranked,
                "list_length": len(ranked),
                "hit_at_5": hit_at_k(ranked, question.gold_record_ids, 5),
                "hit_at_20": hit_at_k(ranked, question.gold_record_ids, 20),
                "strict_all_at_5": strict_at_k(
                    ranked, question.required_record_ids or question.gold_record_ids, 5
                ),
                "strict_all_at_20": strict_at_k(
                    ranked, question.required_record_ids or question.gold_record_ids, 20
                ),
                "first_relevant_rank": rank,
                "lexical_ranked": lexical_ranked,
                "vector_ranked": vector_ranked,
                "lexical_hit_at_5": hit_at_k(lexical_ranked, question.gold_record_ids, 5),
                "lexical_hit_at_20": hit_at_k(lexical_ranked, question.gold_record_ids, 20),
                "lexical_strict_all_at_5": strict_at_k(
                    lexical_ranked, question.required_record_ids or question.gold_record_ids, 5
                ),
                "lexical_strict_all_at_20": strict_at_k(
                    lexical_ranked, question.required_record_ids or question.gold_record_ids, 20
                ),
                "vector_hit_at_5": hit_at_k(vector_ranked, question.gold_record_ids, 5),
                "vector_hit_at_20": hit_at_k(vector_ranked, question.gold_record_ids, 20),
                "vector_strict_all_at_20": strict_at_k(
                    vector_ranked, question.required_record_ids or question.gold_record_ids, 20
                ),
                "latency_ms": round(elapsed_ms, 4),
            }
        )

    record_rows = [row for row in rows if row["kind"] == "record"]
    state_rows = [row for row in rows if row["kind"] == "state"]
    total = len(record_rows)
    failures = [
        {
            "id": row["id"],
            "tier": row["tier"],
            "type": row["type"],
            "question": row["question"],
            "gold_record_ids": row["gold_record_ids"],
            "top_20": row["ranked"][:20],
        }
        for row in record_rows
        if not row["hit_at_20"]
    ]
    misses_at_5 = [
        {
            "id": row["id"],
            "type": row["type"],
            "question": row["question"],
            "first_relevant_rank": row["first_relevant_rank"],
        }
        for row in record_rows
        if row["hit_at_20"] and not row["hit_at_5"]
    ]
    # Standard MRR: a question with no relevant record counts as zero, so the
    # mean is over every retrieval question, not only the successful ones.
    rrs = [
        1.0 / row["first_relevant_rank"] if row["first_relevant_rank"] is not None else 0.0
        for row in record_rows
    ]
    lexical_rrs = [
        1.0 / rank if (rank := first_relevant_rank(row["lexical_ranked"], row["gold_record_ids"])) else 0.0
        for row in record_rows
    ]
    vector_rrs = [
        1.0 / rank if (rank := first_relevant_rank(row["vector_ranked"], row["gold_record_ids"])) else 0.0
        for row in record_rows
    ]
    lexical_misses = [row["id"] for row in record_rows if not row["lexical_hit_at_20"]]
    lost_by_fusion = [
        row["id"]
        for row in record_rows
        if row["lexical_hit_at_20"] and not row["hit_at_20"]
    ]
    return {
        "definition": (
            "recall@k is the share of questions with at least one gold record in the top k; "
            "strict_all@k requires every required record in the top k; "
            "mrr@20 counts a miss as zero and divides by every retrieval question"
        ),
        "records": {"questions": total},
        "recall_at_5": round(sum(1 for row in record_rows if row["hit_at_5"]) / total, 4)
        if total
        else 0.0,
        "recall_at_20": round(sum(1 for row in record_rows if row["hit_at_20"]) / total, 4)
        if total
        else 0.0,
        "strict_all_at_5": round(
            sum(1 for row in record_rows if row["strict_all_at_5"]) / total, 4
        )
        if total
        else 0.0,
        "strict_all_at_20": round(
            sum(1 for row in record_rows if row["strict_all_at_20"]) / total, 4
        )
        if total
        else 0.0,
        "mrr_at_20": round(sum(rrs) / total, 4) if total else 0.0,
        "latency_ms": latency_stats(latencies),
        "channels": {
            "lexical_only_recall_at_5": round(
                sum(1 for row in record_rows if row["lexical_hit_at_5"]) / total, 4
            )
            if total
            else 0.0,
            "lexical_only_recall_at_20": round(
                sum(1 for row in record_rows if row["lexical_hit_at_20"]) / total, 4
            )
            if total
            else 0.0,
            "vector_only_recall_at_5": round(
                sum(1 for row in record_rows if row["vector_hit_at_5"]) / total, 4
            )
            if total
            else 0.0,
            "vector_only_recall_at_20": round(
                sum(1 for row in record_rows if row["vector_hit_at_20"]) / total, 4
            )
            if total
            else 0.0,
            "lexical_only_strict_all_at_20": round(
                sum(1 for row in record_rows if row["lexical_strict_all_at_20"]) / total, 4
            )
            if total
            else 0.0,
            "lexical_only_mrr_at_20": round(sum(lexical_rrs) / total, 4) if total else 0.0,
            "vector_only_strict_all_at_20": round(
                sum(1 for row in record_rows if row["vector_strict_all_at_20"]) / total, 4
            )
            if total
            else 0.0,
            "vector_only_mrr_at_20": round(sum(vector_rrs) / total, 4) if total else 0.0,
            "fused_lost_lexical_hits_at_20": len(lost_by_fusion),
            "fused_lost_lexical_ids": lost_by_fusion,
            "lexical_only_misses_at_20": lexical_misses,
        },
        "by_type": _group(record_rows, "type"),
        "by_tier": _group(record_rows, "tier"),
        "failed_at_20": len(failures),
        "failures": failures,
        "missed_at_5_but_found_by_20": len(misses_at_5),
        "misses_at_5": misses_at_5,
        "state_checks": state_rows,
        "state_passed": sum(1 for row in state_rows if row["ok"]),
        "state_total": len(state_rows),
        "questions": rows,
    }


def evaluate_connection(
    config: EvalConfig,
    questions: Sequence[EvalQuestion],
    connection: sqlite3.Connection,
    provenance: dict[str, Any],
    *,
    fusion: str = "legacy",
    validation: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate on an already-open snapshot; the caller owns its lifetime."""

    validation = validation or validate_questions(questions, connection)
    if not validation["ok"]:
        raise ValueError("the question set does not match the store:\n" + "\n".join(
            validation["errors"][:20]
        ))
    retriever, embedder = build_retriever(config, connection)
    vector_rows = {
        row["model"]: int(row["n"])
        for row in connection.execute(
            "SELECT model, COUNT(*) AS n FROM vector_entry GROUP BY model ORDER BY model"
        )
    }
    record_count = int(
        connection.execute("SELECT COUNT(*) AS n FROM memory_record").fetchone()["n"]
    )
    active_vectors = int(
        connection.execute(
            "SELECT COUNT(*) AS n FROM vector_entry WHERE model = ?",
            (embedder.name,),
        ).fetchone()["n"]
    )
    result = run_questions(questions, retriever, connection, fusion=fusion)
    result["store"] = {
        "records": record_count,
        "by_kind": {
            row["kind"]: int(row["n"])
            for row in connection.execute(
                "SELECT kind, COUNT(*) AS n FROM memory_record"
                " WHERE tombstoned = 0 GROUP BY kind ORDER BY kind"
            )
        },
        "active_embedder": embedder.name,
        "vector_rows": vector_rows,
        "records_with_active_vector": active_vectors,
        "records_without_active_vector": record_count - active_vectors,
    }
    return result, validation


def evaluate(
    config: EvalConfig,
    questions: Sequence[EvalQuestion],
    *,
    keep_snapshot: bool = False,
    fusion: str = "legacy",
) -> dict[str, Any]:
    with snapshot_connection(config, keep_snapshot=keep_snapshot) as (connection, provenance):
        result, validation = evaluate_connection(
            config, questions, connection, provenance, fusion=fusion
        )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": provenance,
        "fusion": fusion,
        "question_set": validation,
        **{key: value for key, value in result.items() if key != "questions"},
        "questions": result["questions"],
    }


def _print_summary(result: dict[str, Any]) -> None:
    latency = result["latency_ms"]
    print(f"questions: {result['question_set']['count']} ({result['records']['questions']} retrieval)")
    print(
        f"recall@5: {result['recall_at_5']:.4f}   recall@20: {result['recall_at_20']:.4f}   "
        f"mrr@20: {result['mrr_at_20']:.4f}"
    )
    print(
        f"strict all@5: {result['strict_all_at_5']:.4f}   "
        f"strict all@20: {result['strict_all_at_20']:.4f}"
    )
    print(
        f"latency ms: mean {latency['mean']}  p50 {latency['p50']}  "
        f"p95 {latency['p95']}  max {latency['max']}"
    )
    print(f"failed at 20: {result['failed_at_20']}   missed at 5 but found by 20: {result['missed_at_5_but_found_by_20']}")
    channels = result["channels"]
    print(
        f"channels at 20: lexical {channels['lexical_only_recall_at_20']:.4f} "
        f"(strict {channels['lexical_only_strict_all_at_20']:.4f})  "
        f"vector {channels['vector_only_recall_at_20']:.4f}  "
        f"fused lost lexical hits: {channels['fused_lost_lexical_hits_at_20']}"
    )
    print(
        f"state checks: {result['state_passed']}/{result['state_total']} passed"
    )
    for name, row in result["by_type"].items():
        print(f"  {name:12s} n={row['questions']:3d}  recall@5 {row['recall_at_5']:.3f}  recall@20 {row['recall_at_20']:.3f}")
    print(f"store: {result['store']}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S0 memory retrieval evaluation")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--validate", action="store_true", help="check labels only")
    parser.add_argument(
        "--run", action="store_true", help="run the measurement (the default when --validate is absent)"
    )
    parser.add_argument("--keep-snapshot", action="store_true")
    parser.add_argument(
        "--fusion",
        choices=("legacy", "safe"),
        default="legacy",
        help="legacy reproduces the S0 baseline; safe is the S1 ranking",
    )
    args = parser.parse_args(argv)

    questions = load_questions(args.questions)
    config = EvalConfig.from_file(args.config)
    with snapshot_connection(config, keep_snapshot=args.keep_snapshot) as (connection, provenance):
        report = validate_questions(questions, connection)
        if args.validate:
            print(json.dumps({**report, "source": provenance}, indent=2, ensure_ascii=False))
        if not report["ok"]:
            if args.run:
                raise ValueError("the question set does not match the store:\n" + "\n".join(
                    report["errors"][:20]
                ))
            return 1
        if args.run or not args.validate:
            result, _ = evaluate_connection(
                config,
                questions,
                connection,
                provenance,
                fusion=args.fusion,
                validation=report,
            )
            # The one-snapshot path must produce the same shape as evaluate().
            result["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            result["source"] = provenance
            result["fusion"] = args.fusion
            result["question_set"] = report
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            _print_summary(result)
            print(f"wrote {args.out}")
    return 0


__all__ = [
    "DEFAULT_CONFIG",
    "DEFAULT_OUT",
    "DEFAULT_QUESTIONS",
    "EvalConfig",
    "EvalQuestion",
    "ReadOnlyVectorIndex",
    "evaluate",
    "evaluate_connection",
    "first_relevant_rank",
    "hit_at_k",
    "latency_stats",
    "load_question_file",
    "load_questions",
    "main",
    "open_readonly",
    "run_questions",
    "snapshot_connection",
    "snapshot_store",
    "state_value",
    "strict_at_k",
    "validate_questions",
]


if __name__ == "__main__":
    raise SystemExit(main())
