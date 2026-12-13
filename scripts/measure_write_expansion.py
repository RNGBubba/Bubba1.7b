"""S15: measure deterministic write-time expansion and field weighting.

The experiment runs on copies of the real store. It does not write the live
store, and it does not change the embedder or the production lexical index.

The candidate lexical channel is a separate FTS5 table with a zero-weight
path column, plus heading, phrases and body. The grid is measured under the
current ``vector_first`` fusion, the ``safe`` hybrid, and lexical-only so a
lexical change is visible even when the vector list fills the top 20. The
expansion is built by ``bubba.cognition.memory.expansion.expand_record``: no
model, network or dictionary is used for the new text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bubba.cognition.memory.api import MemoryFabric  # noqa: E402
from bubba.cognition.memory.embeddings import BgeEmbedder  # noqa: E402
from bubba.cognition.memory.expansion import Expansion, expand_record  # noqa: E402
from bubba.cognition.memory.lexical import build_match_query  # noqa: E402
from bubba.cognition.memory.real_store import _config_for  # noqa: E402

SOURCE = ROOT / "real-store" / "store"
FROZEN = ROOT / "data" / "eval" / "memory" / "real_questions_frozen_2026-12-12_100.json"
OUT = ROOT / "data" / "eval" / "memory" / "write_expansion_grid.json"
WORK = ROOT / ".cache" / "s15-expansion"
EXPECTED_SOURCE = "b887be6dfea09631ba3cb7b6efc2a17e312bc09068f619198502a22fe5387157"

WEIGHTS: tuple[tuple[str, float, float, float, float], ...] = (
    ("h1-p0-b1", 1.0, 0.0, 1.0, 1.0),
    ("h1-p1-b1", 1.0, 1.0, 1.0, 1.0),
    ("h2-p1-b1", 2.0, 1.0, 1.0, 1.0),
    ("h1-p2-b1", 1.0, 2.0, 1.0, 1.0),
    ("h2-p2-b1", 2.0, 2.0, 1.0, 1.0),
    ("h2-p1-b1-both1.25", 2.0, 1.0, 1.0, 1.25),
    ("h1-p1-b1-both1.25", 1.0, 1.0, 1.0, 1.25),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_records() -> tuple[list[dict[str, Any]], dict[str, Any], float]:
    source_db = SOURCE / "memory.sqlite3"
    if not source_db.is_file():
        raise SystemExit(f"source store not found: {source_db}")
    digest = _sha256(source_db)
    if digest != EXPECTED_SOURCE:
        raise SystemExit(f"source store hash is {digest}, expected {EXPECTED_SOURCE}")
    connection = sqlite3.connect(f"file:{source_db.resolve().as_posix()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for row in connection.execute(
            "SELECT id, content, meta FROM memory_record "
            "WHERE tombstoned = 0 AND status IN ('active','disputed') ORDER BY id"
        ):
            meta = json.loads(row["meta"] or "{}")
            expansion = expand_record(
                str(row["content"]),
                path=str(meta.get("path") or ""),
                heading=str(meta.get("heading") or ""),
            )
            rows.append(
                {
                    "record_id": str(row["id"]),
                    "content": str(row["content"]),
                    "path": str(meta.get("path") or ""),
                    "heading": str(meta.get("heading") or ""),
                    "expansion": expansion,
                }
            )
    finally:
        connection.close()
    if len(rows) != 6103:
        raise SystemExit(f"expected 6103 records, got {len(rows)}")
    return rows, {
        "db_sha256": digest,
        "db_bytes": source_db.stat().st_size,
        "records": len(rows),
    }, round(time.perf_counter() - started, 3)


def _build_index(store: Path, rows: Sequence[dict[str, Any]], *, expanded: bool) -> dict[str, Any]:
    connection = sqlite3.connect(store / "memory.sqlite3")
    connection.execute("PRAGMA journal_mode=WAL")
    started = time.perf_counter()
    try:
        connection.executescript(
            """
            DROP TABLE IF EXISTS s15_lexical;
            DROP TABLE IF EXISTS s15_doc;
            CREATE TABLE s15_doc(
              rowid INTEGER PRIMARY KEY,
              record_id TEXT NOT NULL UNIQUE,
              path TEXT NOT NULL,
              heading TEXT NOT NULL,
              phrases TEXT NOT NULL,
              body TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE s15_lexical USING fts5(
              path, heading, phrases, body,
              content='s15_doc',
              content_rowid='rowid',
              tokenize='porter unicode61'
            );
            """
        )
        for position, row in enumerate(rows, start=1):
            expansion: Expansion = row["expansion"]
            connection.execute(
                "INSERT INTO s15_doc(rowid, record_id, path, heading, phrases, body) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    position,
                    row["record_id"],
                    row["path"],
                    row["heading"],
                    expansion.phrases if expanded else "",
                    expansion.body,
                ),
            )
        connection.execute("INSERT INTO s15_lexical(s15_lexical) VALUES('rebuild')")
        connection.commit()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connection.execute("VACUUM")
    finally:
        connection.close()
    return {
        "expanded": expanded,
        "build_seconds": round(time.perf_counter() - started, 3),
        "db_bytes_after": (store / "memory.sqlite3").stat().st_size,
        "store_bytes_after": sum(
            item.stat().st_size for item in store.rglob("*") if item.is_file()
        ),
    }


class FieldLexical:
    """FTS5 search with separate heading, phrase and body weights.

    The source path is a zero-weight column, so a path token cannot receive a
    heading match. The both-match boost uses exact FTS matches in the
    heading-or-phrase columns and the body column, including the Porter
    tokenizer.
    """

    def __init__(
        self,
        connection: sqlite3.Connection,
        *,
        heading_weight: float,
        phrase_weight: float,
        body_weight: float,
        both_boost: float,
    ) -> None:
        self.con = connection
        self.heading_weight = float(heading_weight)
        self.phrase_weight = float(phrase_weight)
        self.body_weight = float(body_weight)
        self.both_boost = float(both_boost)

    def _match_ids(
        self,
        expression: str,
        kinds: Iterable[str] | None,
        project_id: str,
    ) -> set[str]:
        sql = (
            "SELECT d.record_id AS record_id "
            "FROM s15_lexical JOIN s15_doc d ON d.rowid = s15_lexical.rowid "
            "JOIN memory_record r ON r.id = d.record_id "
            "WHERE s15_lexical MATCH ? AND r.status IN ('active','disputed') "
            "AND r.tombstoned = 0 AND r.project_id IN (?, ?)"
        )
        parameters: list[Any] = [expression, "default", "shared"]
        if kinds:
            kinds = tuple(kinds)
            sql += " AND r.kind IN ({})".format(",".join("?" * len(kinds)))
            parameters.extend(kinds)
        return {str(row["record_id"]) for row in self.con.execute(sql, parameters).fetchall()}

    def search(
        self,
        query: str,
        limit: int = 50,
        kinds: Iterable[str] | None = None,
        project_id: str = "default",
    ) -> list[tuple[str, float]]:
        match = build_match_query(query)
        if not match:
            return []
        weights = f"0.0, {self.heading_weight}, {self.phrase_weight}, {self.body_weight}"
        sql = (
            f"SELECT d.record_id AS record_id, bm25(s15_lexical, {weights}) AS rank "
            "FROM s15_lexical JOIN s15_doc d ON d.rowid = s15_lexical.rowid "
            "JOIN memory_record r ON r.id = d.record_id "
            "WHERE s15_lexical MATCH ? AND r.status IN ('active','disputed') "
            "AND r.tombstoned = 0 AND r.project_id IN (?, ?)"
        )
        parameters: list[Any] = [match, "default", "shared"]
        if kinds:
            kinds = tuple(kinds)
            sql += " AND r.kind IN ({})".format(",".join("?" * len(kinds)))
            parameters.extend(kinds)
        sql += " ORDER BY rank LIMIT ?"
        parameters.append(max(1, int(limit) * 6))
        both_expression = (
            f"{{heading phrases}} : ({match}) AND body : ({match})"
        )
        both = self._match_ids(both_expression, kinds, project_id)
        ranked: list[tuple[str, float]] = []
        for row in self.con.execute(sql, parameters).fetchall():
            record_id = str(row["record_id"])
            boost = self.both_boost if record_id in both else 1.0
            ranked.append((record_id, -float(row["rank"]) * boost))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[: max(1, int(limit))]


def _quality(
    rows: Sequence[dict[str, Any]], control: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    control_by_id = {row["id"]: row for row in control}
    result: dict[str, Any] = {}
    for split in ("same_words", "different_words"):
        part = [row for row in rows if row["split"] == split]
        old = [row for row in control if row["split"] == split]
        old_by_id = {row["id"]: row for row in old}
        result[split] = {
            "questions": len(part),
            "r5": round(sum(1 for row in part if row["hit_at_5"]) / len(part), 6),
            "r20": round(sum(1 for row in part if row["hit_at_20"]) / len(part), 6),
            "r5_lost": [
                row["id"]
                for row in part
                if old_by_id[row["id"]]["hit_at_5"] and not row["hit_at_5"]
            ],
            "r20_lost": [
                row["id"]
                for row in part
                if old_by_id[row["id"]]["hit_at_20"] and not row["hit_at_20"]
            ],
            "r5_gained": [
                row["id"]
                for row in part
                if not old_by_id[row["id"]]["hit_at_5"] and row["hit_at_5"]
            ],
            "r20_gained": [
                row["id"]
                for row in part
                if not old_by_id[row["id"]]["hit_at_20"] and row["hit_at_20"]
            ],
        }
    changed = [
        row["id"]
        for row in rows
        if set(row["top20"]) != set(control_by_id[row["id"]]["top20"])
    ]
    result["changed_top20"] = len(changed)
    result["changed_same_top20"] = len(
        [
            row
            for row in rows
            if row["split"] == "same_words"
            and set(row["top20"]) != set(control_by_id[row["id"]]["top20"])
        ]
    )
    result["changed_ids"] = changed
    return result


def _run(
    fabric: MemoryFabric,
    questions: Sequence[dict[str, Any]],
    *,
    label: str,
    lexical: FieldLexical | None = None,
    fusion: str = "vector_first",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if lexical is not None:
        fabric.retriever.lexical = lexical
    retriever = fabric.retriever
    for _ in range(2):
        retriever.search("memory store", limit=20, fusion=fusion)
    rows: list[dict[str, Any]] = []
    times: list[float] = []
    for question in questions:
        started = time.perf_counter()
        hits = retriever.search(question["question"], limit=20, fusion=fusion)[:20]
        times.append((time.perf_counter() - started) * 1000.0)
        top20 = [str(hit.record_id) for hit in hits]
        gold = set(str(item) for item in question["gold_ids"])
        rows.append(
            {
                "id": question["id"],
                "split": question["split"],
                "top20": top20,
                "hit_at_5": bool(set(top20[:5]) & gold),
                "hit_at_20": bool(set(top20) & gold),
                "first_relevant_rank": next(
                    (index for index, record_id in enumerate(top20, start=1) if record_id in gold),
                    None,
                ),
            }
        )
    ordered = sorted(times)
    result = {
        "label": label,
        "fusion": fusion,
        "search_ms": {
            "median": round(ordered[len(ordered) // 2], 3),
            "p95": round(ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)], 3),
        },
    }
    return rows, result


def _run_lexical(
    lexical: Any,
    questions: Sequence[dict[str, Any]],
    *,
    label: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pure lexical ranking: no BGE call and no vector channel."""

    for _ in range(2):
        lexical.search("memory store", limit=20)
    rows: list[dict[str, Any]] = []
    times: list[float] = []
    for question in questions:
        started = time.perf_counter()
        hits = lexical.search(question["question"], limit=20)[:20]
        times.append((time.perf_counter() - started) * 1000.0)
        top20 = [str(record_id) for record_id, _score in hits]
        gold = set(str(item) for item in question["gold_ids"])
        rows.append(
            {
                "id": question["id"],
                "split": question["split"],
                "top20": top20,
                "hit_at_5": bool(set(top20[:5]) & gold),
                "hit_at_20": bool(set(top20) & gold),
                "first_relevant_rank": next(
                    (index for index, record_id in enumerate(top20, start=1) if record_id in gold),
                    None,
                ),
            }
        )
    ordered = sorted(times)
    return rows, {
        "label": label,
        "fusion": "lexical_only",
        "search_ms": {
            "median": round(ordered[len(ordered) // 2], 3),
            "p95": round(ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)], 3),
        },
    }


def _summary_row(
    label: str,
    expansion: str,
    weights: tuple[float, float, float, float],
    result: dict[str, Any],
    quality: dict[str, Any],
    control_quality: dict[str, Any],
) -> dict[str, Any]:
    same = quality["same_words"]
    different = quality["different_words"]
    control_same = control_quality["same_words"]
    control_different = control_quality["different_words"]
    # One lost same-words question is a loss, even when another question is
    # gained and the average rises. The lost lists are the strict gate.
    same_no_loss = not same["r5_lost"] and not same["r20_lost"]
    qualifies = (
        different["r5"] > control_different["r5"]
        and same["r5"] >= control_same["r5"]
        and same["r20"] >= control_same["r20"]
        and different["r20"] >= control_different["r20"]
        and same_no_loss
        and result["search_ms"]["median"] <= 150
        and result["search_ms"]["p95"] <= 250
    )
    return {
        "cell": label,
        "expansion": expansion,
        "weights": {
            "heading": weights[0],
            "phrases": weights[1],
            "body": weights[2],
            "both_boost": weights[3],
        },
        "quality": quality,
        "search_ms": result["search_ms"],
        "qualifies": bool(qualifies),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", action="store_true", help="keep the copied stores")
    args = parser.parse_args()
    if ROOT.name != "BubbaAIv2":
        raise SystemExit(f"refusing: {ROOT} is not the BubbaAIv2 project root")
    if not FROZEN.is_file():
        raise SystemExit(f"frozen questions not found: {FROZEN}")
    if WORK.exists():
        shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    questions = json.loads(FROZEN.read_text(encoding="utf-8"))["questions"]
    if len(questions) != 100:
        raise SystemExit(f"expected 100 questions, got {len(questions)}")
    rows, source, expansion_seconds = _load_records()
    control_store = WORK / "control"
    expanded_store = WORK / "expanded"
    shutil.copytree(SOURCE, control_store)
    shutil.copytree(SOURCE, expanded_store)
    control_index = _build_index(control_store, rows, expanded=False)
    expanded_index = _build_index(expanded_store, rows, expanded=True)

    # The BGE model is loaded once. It is the unchanged production embedder.
    embedder = BgeEmbedder()
    control_config = _config_for(ROOT, control_store)
    expanded_config = _config_for(ROOT, expanded_store)
    control_fabric = MemoryFabric(control_config, embedder=embedder)
    expanded_fabric = MemoryFabric(expanded_config, embedder=embedder)
    fabrics = [control_fabric, expanded_fabric]
    controls: dict[str, dict[str, Any]] = {}
    grids: dict[str, list[dict[str, Any]]] = {
        "vector_first": [],
        "lexical_only": [],
        "safe": [],
    }
    try:
        control_rows, control_result = _run(
            control_fabric, questions, label="current-control", fusion="vector_first"
        )
        control_quality = _quality(control_rows, control_rows)
        controls["vector_first"] = {
            "label": "current-control",
            "fusion": "vector_first",
            "quality": control_quality,
            "search_ms": control_result["search_ms"],
            "rows": control_rows,
        }
        lexical_rows, lexical_result = _run_lexical(
            control_fabric.retriever.lexical, questions, label="lexical-control"
        )
        lexical_control_quality = _quality(lexical_rows, lexical_rows)
        controls["lexical_only"] = {
            "label": "lexical-control",
            "fusion": "lexical_only",
            "quality": lexical_control_quality,
            "search_ms": lexical_result["search_ms"],
            "rows": lexical_rows,
        }
        safe_rows, safe_result = _run(
            control_fabric, questions, label="safe-control", fusion="safe"
        )
        safe_control_quality = _quality(safe_rows, safe_rows)
        controls["safe"] = {
            "label": "safe-control",
            "fusion": "safe",
            "quality": safe_control_quality,
            "search_ms": safe_result["search_ms"],
            "rows": safe_rows,
        }

        for expansion, fabric in (
            ("control", control_fabric),
            ("expanded", expanded_fabric),
        ):
            for name, heading, phrases, body, both in WEIGHTS:
                cell = f"{expansion}:{name}"
                lexical = FieldLexical(
                    fabric.con,
                    heading_weight=heading,
                    phrase_weight=phrases,
                    body_weight=body,
                    both_boost=both,
                )
                for mode, runner in (
                    ("vector_first", lambda: _run(
                        fabric, questions, label=cell, lexical=lexical, fusion="vector_first"
                    )),
                    ("safe", lambda: _run(
                        fabric, questions, label=cell, lexical=lexical, fusion="safe"
                    )),
                    ("lexical_only", lambda: _run_lexical(
                        lexical, questions, label=cell
                    )),
                ):
                    candidate_rows, result = runner()
                    # Every cell is compared with today's vector-first control,
                    # not with the diagnostic's own starting point.
                    quality = _quality(candidate_rows, controls["vector_first"]["rows"])
                    row = _summary_row(
                        cell,
                        expansion,
                        (heading, phrases, body, both),
                        result,
                        quality,
                        controls["vector_first"]["quality"],
                    )
                    row["rows"] = candidate_rows
                    grids[mode].append(row)
                    print(
                        f"{mode} {cell}: same {quality['same_words']['r5']:.3f}/"
                        f"{quality['same_words']['r20']:.3f} diff "
                        f"{quality['different_words']['r5']:.3f}/"
                        f"{quality['different_words']['r20']:.3f} "
                        f"q50 {result['search_ms']['median']:.1f} "
                        f"q95 {result['search_ms']['p95']:.1f}",
                        flush=True,
                    )
    finally:
        for fabric in fabrics:
            fabric.close()

    adopted = [row for row in grids["vector_first"] if row["qualifies"]]
    candidates = [row for row in grids["safe"] + grids["lexical_only"] if row["qualifies"]]
    adopted.sort(
        key=lambda row: (
            row["quality"]["different_words"]["r5"],
            row["quality"]["same_words"]["r5"],
            row["quality"]["different_words"]["r20"],
        ),
        reverse=True,
    )
    candidates.sort(
        key=lambda row: (
            row["quality"]["different_words"]["r5"],
            row["quality"]["same_words"]["r5"],
            row["quality"]["different_words"]["r20"],
        ),
        reverse=True,
    )
    phrases = [row["expansion"].phrases for row in rows]
    extra_chars = sum(len(value) for value in phrases)
    extra_bytes = sum(len(value.encode("utf-8")) for value in phrases)
    payload = {
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": source,
        "frozen": str(FROZEN.relative_to(ROOT)),
        "question_count": len(questions),
        "rule": {
            "module": "bubba/cognition/memory/expansion.py",
            "key_phrases": "repeated content n-grams, capitalized phrases, hyphen/space variants",
            "acronyms": "parenthetical expansions whose initials match the acronym; only when the expansion is not already present",
            "variants": "simple plural/singular and suffix-stem forms; no model",
            "generated_fields": ["heading", "phrases", "body"],
        },
        "expansion": {
            "seconds": expansion_seconds,
            "per_record_ms": round(expansion_seconds * 1000.0 / len(rows), 4),
            "records_with_phrases": sum(1 for row in rows if row["expansion"].phrases),
            "phrase_chars": extra_chars,
            "phrase_bytes": extra_bytes,
            "key_phrase_count": sum(len(row["expansion"].key_phrases) for row in rows),
            "acronym_count": sum(len(row["expansion"].acronyms) for row in rows),
            "variant_count": sum(len(row["expansion"].variants) for row in rows),
        },
        "index": {
            "control": control_index,
            "expanded": expanded_index,
            "db_growth_bytes": expanded_index["db_bytes_after"]
            - control_index["db_bytes_after"],
        },
        "control": controls["vector_first"],
        "controls": controls,
        "grid": grids["vector_first"],
        "grids": grids,
        "adopted": adopted[0] if adopted else None,
        "adoption_candidates": candidates,
        "finding": (
            "A cell qualifies against the current vector-first control."
            if adopted
            else "Null result against today's control: every cell lost a same-words answer, failed the latency gate, or could not change the vector-first top 20."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("source", "expansion", "index", "control", "finding")}, indent=2))
    print(f"wrote {OUT}")
    if not args.keep:
        shutil.rmtree(WORK, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
