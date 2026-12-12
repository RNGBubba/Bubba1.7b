"""Build and measure the separate real-content memory store.

The live 222-record store is a proof fixture and stays untouched. This module
builds a second store from the real words in ``real_corpus.py``. It uses the
same record and vector paths as the live store, with a distinct config profile,
and it never opens ``<root>/store/memory.sqlite3`` for writing.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from ...config import ProjectPaths
from .api import MemoryFabric
from .config import MemoryConfig
from .embeddings import BgeEmbedder, embed_documents
from .real_corpus import CHUNK_CHARS, OVERLAP, RealChunk, iter_real_chunks

BGE = "bge-small-en-v1.5"
BATCH_SIZE = 32


def store_bytes(path: Path) -> int:
    return sum(
        item.stat().st_size
        for item in Path(path).rglob("*")
        if item.is_file()
    )


def _record_id(chunk: RealChunk) -> str:
    return "rec_real_" + chunk.body_hash[:16]


def _config_for(
    root: Path,
    store: Path,
    *,
    embedder: str = BGE,
    fusion: str = "vector_first",
) -> MemoryConfig:
    project = ProjectPaths.from_env(root)
    store = Path(store).resolve()
    live = (Path(root).resolve() / "store").resolve()
    if store == live:
        raise ValueError("the real-content store must not be the live store")
    return MemoryConfig(
        root=Path(root).resolve(),
        store=store,
        vault=project.vault,
        inbox=project.inbox,
        reports=project.reports,
        db_path=store / "memory.sqlite3",
        embedder=embedder,
        fusion=fusion,
    )


def real_config(root: Path) -> MemoryConfig:
    return MemoryConfig.from_paths(
        ProjectPaths.from_env(root), config_name="memory-real.json"
    )


def ingest_chunks(
    config: MemoryConfig,
    chunks: Iterable[RealChunk],
    *,
    limit: int = 10_000,
    batch_size: int = BATCH_SIZE,
    chunk_chars: int = CHUNK_CHARS,
    overlap: int = OVERLAP,
    keep_heading: bool = True,
    required: bool = True,
) -> dict[str, Any]:
    """Write up to ``limit`` unique chunks and return measured facts."""

    if limit < 1:
        raise ValueError("limit must be positive")
    config.ensure()
    if config.store.resolve() == (config.root / "store").resolve():
        raise ValueError("refusing to ingest into the live store path")
    started = time.perf_counter()
    fabric = MemoryFabric(config, embedder=BgeEmbedder())
    seen: set[str] = set()
    source_paths: set[str] = set()
    written = 0
    duplicates = 0
    candidates = 0
    batch: list[RealChunk] = []
    try:
        for chunk in chunks:
            candidates += 1
            source_paths.add(chunk.path)
            if chunk.body_hash in seen:
                duplicates += 1
                continue
            seen.add(chunk.body_hash)
            batch.append(chunk)
            if len(batch) < batch_size:
                continue
            remaining = limit - written
            if remaining <= 0:
                break
            written += _write_batch(fabric, batch[:remaining])
            batch.clear()
            if written >= limit:
                break
        if batch and written < limit:
            written += _write_batch(fabric, batch[: limit - written])
    finally:
        fabric.close()
    elapsed = time.perf_counter() - started
    if required and written < limit:
        raise RuntimeError(
            f"only {written} unique chunks were available; {limit} were requested"
        )
    return {
        "ok": True,
        "embedder": BGE,
        "store": str(config.store),
        "db": str(config.db_path),
        "vector_root": str(config.store / "vectors"),
        "serving_root": str(config.store.parent),
        "records": written,
        "active_records": written,
        "candidates_seen": candidates,
        "duplicates_skipped": duplicates,
        "beyond_cap": 0,
        "store_bytes": store_bytes(config.store),
        "ingest_seconds": round(elapsed, 3),
        "chunk_chars": int(chunk_chars),
        "chunk_overlap": int(overlap),
        "keep_heading": bool(keep_heading),
        "source_files": len(source_paths),
    }


def _write_batch(fabric: MemoryFabric, batch: Sequence[RealChunk]) -> int:
    if not batch:
        return 0
    vectors = embed_documents(fabric.embedder, [chunk.text for chunk in batch])
    written = 0
    with fabric.transaction():
        prepared: list[tuple[str, Any, str]] = []
        for chunk, vector in zip(batch, vectors, strict=True):
            record_id = _record_id(chunk)
            if fabric.records.get(record_id) is not None:
                continue
            fabric.records.create(
                "semantic",
                chunk.text,
                tags=("real-corpus",),
                meta={**chunk.meta(), "source": chunk.source_label},
                extractor_version="real-corpus-1",
                record_id=record_id,
                check_near=False,
            )
            record = fabric.records.require(record_id)
            prepared.append((record_id, vector, str(record["content_hash"])))
        if prepared:
            fabric.vector.upsert_many(prepared)
            written = len(prepared)
    return written


def build_store(
    root: Path,
    *,
    limit: int,
    store: Path | None = None,
    config_name: str = "memory-real.json",
    clear: bool = True,
    chunk_chars: int = CHUNK_CHARS,
    overlap: int = OVERLAP,
    keep_heading: bool = True,
    required: bool = True,
    corpus_root: Path | None = None,
) -> dict[str, Any]:
    """Build a real store from scratch and return its manifest facts.

    ``corpus_root`` can point at a frozen copy of the source tree while
    ``root`` still supplies the project config and guard paths. This is how
    the chunk arms read one fixed corpus.
    """

    root = Path(root).resolve()
    corpus = Path(corpus_root).resolve() if corpus_root is not None else root
    if store is None:
        config = real_config(root)
    else:
        config = _config_for(root, store)
    if clear and config.store.exists():
        shutil.rmtree(config.store)
    chunks = iter_real_chunks(
        corpus,
        dedupe=False,
        chunk_chars=chunk_chars,
        overlap=overlap,
        keep_heading=keep_heading,
    )
    result = ingest_chunks(
        config,
        chunks,
        limit=limit,
        chunk_chars=chunk_chars,
        overlap=overlap,
        keep_heading=keep_heading,
        required=required,
    )
    result["config_name"] = config_name
    result["chunks_source"] = "vault, README, repo docs, code comments, plans, reports, toolbox"
    return result


def load_real_fabric(root: Path) -> tuple[MemoryFabric, MemoryConfig]:
    config = real_config(root)
    return MemoryFabric(config, embedder=BgeEmbedder()), config


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return round(ordered[index], 3)


def measure_store(
    root: Path,
    *,
    store: Path,
    target: int,
    questions: Sequence[str],
    adds: int = 50,
    base_store: Path | None = None,
) -> dict[str, Any]:
    """Build a real prefix, then warm and measure add and search.

    The add sample is 50 normal ``observe`` calls on real chunks that were not
    in the store. The first three writes and searches are discards. Search is
    measured before the add sample, at exactly ``target`` records.
    """

    root = Path(root).resolve()
    tmp_store = Path(store).resolve()
    if base_store is not None:
        source_store = Path(base_store).resolve()
        if tmp_store.exists():
            shutil.rmtree(tmp_store)
        shutil.copytree(source_store, tmp_store)
        build = {
            "ok": True,
            "store": str(tmp_store),
            "db": str(tmp_store / "memory.sqlite3"),
            "serving_root": str(tmp_store.parent),
            "records": target,
            "store_bytes": store_bytes(tmp_store),
            "ingest_seconds": None,
            "source": "copy of the built real store",
        }
    else:
        build = build_store(root, limit=target, store=tmp_store, clear=True)
    config = _config_for(root, tmp_store)
    fabric = MemoryFabric(config, embedder=BgeEmbedder())
    try:
        # Warm the encoder and the SQLite page cache. These are not timed.
        for _ in range(3):
            fabric.embedder.embed_documents(["warm up the memory encoder " * 3])
        for query in list(questions)[:3]:
            fabric.search(query, limit=5)

        search_times: list[float] = []
        search_started = time.perf_counter()
        for query in questions:
            start = time.perf_counter()
            fabric.search(query, limit=20)
            search_times.append((time.perf_counter() - start) * 1000.0)
        search_elapsed = (time.perf_counter() - search_started) * 1000.0

        # Use real held-out chunks as the 50 add records. The chunk list starts
        # after the target, so no synthetic marker is reused. At 10,000 the
        # tail of the corpus repeats bodies from the first 10,000 (mostly code
        # comments); an add that hits the duplicate gate is not a write and
        # must not be timed as one. Pick the first 50 bodies that are absent
        # from the store and are not repeated inside the held-out sample.
        held: list[RealChunk] = []
        held_seen: set[str] = set()
        held_scanned = 0
        for index, chunk in enumerate(iter_real_chunks(root), start=1):
            if index <= target:
                continue
            held_scanned += 1
            if chunk.body_hash in held_seen:
                continue
            held_seen.add(chunk.body_hash)
            if fabric.records.get(_record_id(chunk)) is not None:
                continue
            held.append(chunk)
            if len(held) >= adds:
                break
        if len(held) < adds:
            raise RuntimeError(
                f"only {len(held)} unique held-out chunks; {adds} needed"
            )
        add_times: list[float] = []
        for index, chunk in enumerate(held, start=1):
            start = time.perf_counter()
            fabric.observe(
                chunk.text,
                kind="semantic",
                source=chunk.source_label,
                record_id=f"rec_bench_{target}_{index:03d}",
                meta=chunk.meta(),
                extract=False,
                check_near=False,
            )
            add_times.append((time.perf_counter() - start) * 1000.0)
        if len(add_times) != adds:
            raise RuntimeError(f"only {len(add_times)} adds were timed; {adds} needed")
        counts = {
            "active_records": int(
                fabric.con.execute(
                    "SELECT COUNT(*) FROM memory_record "
                    "WHERE tombstoned = 0 AND status = 'active'"
                ).fetchone()[0]
            ),
            "all_records": int(
                fabric.con.execute("SELECT COUNT(*) FROM memory_record").fetchone()[0]
            ),
            "bge_rows": int(
                fabric.con.execute(
                    "SELECT COUNT(*) FROM vector_entry WHERE model = ?", (BGE,)
                ).fetchone()[0]
            ),
            "all_vector_rows": int(
                fabric.con.execute("SELECT COUNT(*) FROM vector_entry").fetchone()[0]
            ),
        }
        if counts["active_records"] != target + adds:
            raise RuntimeError(
                f"expected {target + adds} records after {adds} adds; "
                f"found {counts['active_records']}"
            )
        return {
            "target": target,
            "before_adds": build,
            "search_ms": {
                "count": len(search_times),
                "median": _percentile(search_times, 0.5),
                "p95": _percentile(search_times, 0.95),
                "total": round(search_elapsed, 3),
            },
            "add_ms": {
                "count": len(add_times),
                "median": _percentile(add_times, 0.5),
                "p95": _percentile(add_times, 0.95),
            },
            "after_adds": counts,
            "adds": adds,
            "held_out_scanned": held_scanned,
            "warmup": "three document encodes and three searches before timing",
        }
    finally:
        fabric.close()
        shutil.rmtree(tmp_store, ignore_errors=True)


__all__ = [
    "BGE",
    "build_store",
    "ingest_chunks",
    "load_real_fabric",
    "measure_store",
    "real_config",
    "store_bytes",
]
