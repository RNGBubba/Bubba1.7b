"""Pluggable embeddings and an append-only, memory-mapped vector index.

The default embedder is deterministic feature hashing: word unigrams, word
bigrams and character three-grams, signed-hashed into a fixed dimension, with
sublinear term weighting and L2 normalization. It needs no download and gives
the system a working lexical retrieval baseline on day one. It is **not** a
semantic model: it matches strings, not meaning (AI-14). A model-backed embedder
can be registered under the reserved name ``semantic``; asking for it before one
is registered raises a clear error instead of quietly falling back.

Any subsystem can register a better embedder (``register_embedder``). The next
pass notices that records were embedded with another model or an older content
hash and re-embeds exactly those records. When the trained Bubba core exists, its
hidden states can be registered as the embedder without changing this store.

Vectors live in ``store/vectors/<model>/vectors.f32``, an append-only float32
shard. ``vector_entry`` is the authoritative id -> row map. Deleted rows are
garbage until compaction rewrites the shard.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ...log import get_logger
from .config import visible_projects
from ...util import (
    atomic_write_bytes,
    json_dumps,
    normalize_text,
    now_iso,
    sha256_text,
    stable_int,
)

LOG = get_logger("memory.embeddings")
# One warning per shard and model per process (N-ML-02).
_WARNED_STALE: set[str] = set()

# Character shingles stop here; the cap is logged instead of silently applied
# (GR-12).
_MAX_SHINGLE_CHARS = 24_000

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)

# One lock per shard path, shared by every VectorIndex in this process, plus an
# OS file lock so a second process cannot append during a compaction.
_SHARD_LOCKS: dict[str, threading.Lock] = {}
_SHARD_LOCKS_GUARD = threading.Lock()
_BLOCK_BYTES = 4 * 1024 * 1024
# A resident exact matrix is 9.4 MB at 6,103 rows. Cap it so a 262k-row shard
# falls back to the bounded block reader instead of taking about 402 MB.
MAX_MATRIX_BYTES = 64 * 1024 * 1024


def _thread_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _SHARD_LOCKS_GUARD:
        lock = _SHARD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SHARD_LOCKS[key] = lock
        return lock


def _os_lock(handle) -> None:  # pragma: no cover - platform specific
    try:
        import msvcrt
    except ImportError:
        try:
            import fcntl
        except ImportError:
            return
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        return
    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)


def _os_unlock(handle) -> None:  # pragma: no cover - platform specific
    try:
        import msvcrt
    except ImportError:
        try:
            import fcntl
        except ImportError:
            return
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return
    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


@dataclass
class _MatrixCache:
    """One contiguous copy of the live shard and its row metadata."""

    signature: tuple[int, int, int]
    record_ids: list[str]
    project_codes: np.ndarray
    project_names: tuple[str, ...]
    matrix: np.ndarray


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Deterministic **lexical** feature hashing; no download, GPU or network.

    This is not a semantic model (AI-14). The ``-v3`` suffix marks the shingle
    change from every-second 4-grams to every 3-gram (GR-12): the index keys on
    the name, so an existing store re-embeds into a fresh shard instead of
    mixing two shingle schemes. The old ``vectors/hashing-<dim>/`` shard is
    abandoned and can be deleted.
    """

    def __init__(self, dim: int = 1024, seed: int = 17) -> None:
        if dim < 32:
            raise ValueError("dim must be >= 32")
        self.name = f"hashing-{dim}-v3"
        self.dim = int(dim)
        self.seed = int(seed)

    def _features(self, text: str) -> dict[str, float]:
        canonical = normalize_text(text).casefold()
        words = _WORD_RE.findall(canonical)
        features: dict[str, float] = {}
        for word in words:
            features["w:" + word] = features.get("w:" + word, 0.0) + 1.0
        for first, second in zip(words, words[1:], strict=False):
            key = "b:" + first + " " + second
            features[key] = features.get(key, 0.0) + 1.0
        compact = " ".join(words)
        if len(compact) > _MAX_SHINGLE_CHARS:
            LOG.warning(
                "text is %d characters; character shingles are capped at %d",
                len(compact),
                _MAX_SHINGLE_CHARS,
            )
        limit = min(len(compact), _MAX_SHINGLE_CHARS)
        # Every 3-gram. The old stride of two skipped half the text and made a
        # one-character shift look like a different document (GR-12).
        for index in range(max(0, limit - 2)):
            key = "c:" + compact[index : index + 3]
            features[key] = features.get(key, 0.0) + 1.0
        return features

    def embed_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for feature, count in self._features(text).items():
            hashed = stable_int(f"{self.seed}:{feature}")
            index = hashed % self.dim
            sign = 1.0 if (hashed >> 63) & 1 else -1.0
            vector[index] += sign * (1.0 + math.log(count))
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed_one(text) for text in texts])


BGE_NAME = "bge-small-en-v1.5"
BGE_MODEL = "BAAI/bge-small-en-v1.5"
BGE_DIM = 384
# The live model cache stays on E:. ``fastembed`` uses this path for the ONNX
# weights and for any temporary download.
_DEFAULT_BGE_CACHE = Path(__file__).resolve().parents[3].parent / "BubbaAIv2-cache" / "fastembed"


class BgeEmbedder:
    """The live 384-dimension BGE embedder, loaded lazily through FastEmbed.

    FastEmbed is optional at import time: the memory package still opens with
    the hash embedder for tests and for a machine that has no model. Asking for
    this embedder without the package gives a clear error instead of a silent
    lexical fallback. The model cache and every temporary path are pinned to E:.
    """

    name = BGE_NAME
    dim = BGE_DIM
    model = BGE_MODEL
    checkpoint = "Qdrant/bge-small-en-v1.5-onnx-Q"

    def __init__(self, cache_dir: Path | None = None, threads: int = 4) -> None:
        self.cache_dir = Path(cache_dir or _DEFAULT_BGE_CACHE).resolve()
        if str(self.cache_dir.drive).upper() not in {"E:", "F:"}:
            raise ValueError(f"the model cache must be on E: or F:, not {self.cache_dir.drive!r}")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = self.cache_dir.parent / "tmp"
        pinned = {
            "FASTEMBED_CACHE_PATH": self.cache_dir,
            "HF_HOME": self.cache_dir.parent / "hf",
            "HF_HUB_CACHE": self.cache_dir.parent / "hf" / "hub",
            "HUGGINGFACE_HUB_CACHE": self.cache_dir.parent / "hf" / "hub",
            "TMP": temp_dir,
            "TEMP": temp_dir,
            "TMPDIR": temp_dir,
        }
        for name, value in pinned.items():
            path = Path(value)
            if str(path.drive).upper() not in {"E:", "F:"}:
                raise ValueError(f"{name} must be on E: or F:, not {path.drive!r}")
            path.mkdir(parents=True, exist_ok=True)
            os.environ[name] = str(path)
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on the venv
            raise RuntimeError(
                "the live BGE embedder needs fastembed in this environment; "
                "run the serving process with the S1 venv or install fastembed on E:"
            ) from exc
        kwargs: dict[str, Any] = {"model_name": BGE_MODEL, "threads": threads}
        try:
            self._model = TextEmbedding(cache_dir=str(self.cache_dir), **kwargs)
        except TypeError:  # older FastEmbed reads the cache from the environment
            self._model = TextEmbedding(**kwargs)
        self._query = getattr(self._model, "query_embed", self._model.embed)
        self.resolved_model = str(getattr(self._model, "model_name", BGE_MODEL))

    def _normalise(self, matrix: np.ndarray, expected: int) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.shape != (expected, self.dim):
            raise ValueError(
                f"BGE returned {matrix.shape}, expected ({expected}, {self.dim})"
            )
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a search query with the model's query encoder."""

        return self._normalise(np.asarray(list(self._query([text])), dtype=np.float32), 1)[0]

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed record text with the document encoder, never the query one."""

        values = list(texts)
        if not values:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._normalise(
            np.asarray(list(self._model.embed(values)), dtype=np.float32), len(values)
        )

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        values = list(texts)
        if not values:
            return np.zeros((0, self.dim), dtype=np.float32)
        if len(values) == 1:
            return self.embed_query(values[0]).reshape(1, self.dim)
        return self.embed_documents(values)


class CallableEmbedder:
    """Adapter for any AI subsystem that already computes embeddings."""

    def __init__(self, name: str, dim: int, function: Callable[[Sequence[str]], np.ndarray]):
        if not name:
            raise ValueError("embedder name must not be empty")
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.name = name
        self.dim = int(dim)
        self._function = function

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.asarray(self._function(list(texts)), dtype=np.float32)
        if matrix.shape != (len(texts), self.dim):
            raise ValueError(
                f"embedder {self.name!r} returned {matrix.shape}, expected "
                f"({len(texts)}, {self.dim})"
            )
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms


_EMBEDDERS: dict[str, Embedder] = {}
_DEFAULT = HashingEmbedder()
_EMBEDDERS[_DEFAULT.name] = _DEFAULT


def register_embedder(embedder: Embedder) -> None:
    if not isinstance(embedder, Embedder):
        raise TypeError("embedder must implement name, dim and embed(texts)")
    if not embedder.name:
        raise ValueError("embedder name must not be empty")
    existing = _EMBEDDERS.get(embedder.name)
    if existing is not None and existing is not embedder:
        if getattr(existing, "dim", None) != embedder.dim:
            raise ValueError(
                f"embedder {embedder.name!r} is already registered with dimension "
                f"{getattr(existing, 'dim', None)}"
            )
    _EMBEDDERS[embedder.name] = embedder


SEMANTIC_EMBEDDER = "semantic"

_SEMANTIC_HELP = (
    "the 'semantic' embedder is not configured: no model-backed embedder is "
    "registered. Call register_embedder(CallableEmbedder('semantic', dim, fn)) "
    "first. The default hashing embedder is lexical feature hashing, not a "
    "semantic model (AI-14)."
)


def get_embedder(name: str | None = None) -> Embedder:
    name = name or _DEFAULT.name
    if name not in _EMBEDDERS:
        if name == SEMANTIC_EMBEDDER:
            raise KeyError(_SEMANTIC_HELP)
        if name == BGE_NAME:
            # Load the live model on first use, not when the package imports.
            register_embedder(BgeEmbedder())
        else:
            raise KeyError(f"unknown embedder {name!r}; registered: {sorted(_EMBEDDERS)}")
    return _EMBEDDERS[name]


def list_embedders() -> list[str]:
    return sorted(_EMBEDDERS)


def embed_query(embedder: Embedder, text: str) -> np.ndarray:
    """Use a query encoder when the embedder has one; otherwise use ``embed``."""

    method = getattr(embedder, "embed_query", None)
    if callable(method):
        return np.asarray(method(text), dtype=np.float32).reshape(-1)
    return np.asarray(embedder.embed([text])[0], dtype=np.float32).reshape(-1)


def embed_documents(embedder: Embedder, texts: Sequence[str]) -> np.ndarray:
    """Use a document encoder when the embedder has one; otherwise use ``embed``."""

    values = list(texts)
    method = getattr(embedder, "embed_documents", None)
    if callable(method):
        return np.asarray(method(values), dtype=np.float32)
    return np.asarray(embedder.embed(values), dtype=np.float32)


class VectorIndex:
    """Append-only float32 vector shard with SQLite row mapping."""

    def __init__(
        self,
        store_dir: Path,
        connection: sqlite3.Connection,
        model: str,
        dim: int,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.model = model
        self.dim = int(dim)
        self.con = connection
        self.directory = Path(store_dir) / "vectors" / model
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "vectors.f32"
        self.lock_path = self.directory / "vectors.lock"
        if not self.path.exists():
            atomic_write_bytes(self.path, b"")
        self.meta_path = self.directory / "meta.json"
        self._matrix_cache: _MatrixCache | None = None
        self._matrix_cache_lock = threading.Lock()
        # The cached exact stage is the default. An explicit false keeps the
        # old per-query shard path for a controlled before/after measurement.
        self.matrix_cache_enabled = True
        self._write_meta_if_changed()
        self._warn_about_other_models()

    def _warn_about_other_models(self) -> None:
        """Say once when the store holds vectors only under another embedder (N-ML-02).

        A rename keys the index on a new name, so the old rows are never read
        again and the vector channel is silently empty until a pass re-embeds.
        """

        try:
            active = int(
                self.con.execute(
                    "SELECT COUNT(*) FROM vector_entry WHERE model = ?", (self.model,)
                ).fetchone()[0]
            )
            others = self.con.execute(
                "SELECT model, COUNT(*) FROM vector_entry WHERE model != ? "
                "GROUP BY model ORDER BY model",
                (self.model,),
            ).fetchall()
        except sqlite3.OperationalError:
            return
        if active or not others:
            return
        # A shard that is gone from disk is dead weight, not work to do.
        vectors = Path(self.directory).parent
        present = [
            (str(name), int(count)) for name, count in others if (vectors / str(name)).is_dir()
        ]
        if not present:
            return
        key = f"{self.directory}|{self.model}"
        if key in _WARNED_STALE:
            return
        _WARNED_STALE.add(key)
        LOG.warning(
            "the vector index has no vectors for the active embedder %r: %d rows exist "
            "only under %s. The vector channel stays empty until a consolidation pass "
            "re-embeds. Retire the old shard with "
            "scripts/retire_embedder_shard.py --store <store>.",
            self.model,
            sum(count for _, count in present),
            ", ".join(f"{name} ({count} rows)" for name, count in present),
        )

    def _write_meta_if_changed(self) -> None:
        """Write ``meta.json`` only when it is missing or describes another index.

        Opening an existing index is a read; it must not touch the file (ML-21).
        """

        current: dict | None = None
        if self.meta_path.exists():
            try:
                loaded = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                loaded = None
            if isinstance(loaded, dict):
                current = loaded
        if (
            current is not None
            and current.get("model") == self.model
            and int(current.get("dim", 0)) == self.dim
        ):
            return
        created_at = (current or {}).get("created_at") or now_iso()
        atomic_write_bytes(
            self.meta_path,
            (
                json_dumps({"model": self.model, "dim": self.dim, "created_at": created_at}) + "\n"
            ).encode(),
        )

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Serialise shard writes across threads and processes (ML-13)."""

        lock = _thread_lock(self.path)
        with lock:
            handle = open(self.lock_path, "a+b")
            try:
                if handle.tell() == 0 and self.lock_path.stat().st_size == 0:
                    handle.write(b"\0")
                    handle.flush()
                _os_lock(handle)
                try:
                    yield
                finally:
                    _os_unlock(handle)
            finally:
                handle.close()

    # -- writes -------------------------------------------------------------

    def _row_count(self) -> int:
        size = self.path.stat().st_size
        if size % (self.dim * 4):
            raise RuntimeError(
                f"{self.path} is {size} bytes, not a multiple of {self.dim * 4}; "
                "the vector shard is corrupt"
            )
        return size // (self.dim * 4)

    def _invalidate_matrix_cache(self) -> None:
        with self._matrix_cache_lock:
            self._matrix_cache = None

    def upsert(self, record_id: str, vector: np.ndarray, content_hash: str) -> int:
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self.dim:
            raise ValueError(f"vector has dimension {vector.shape[0]}, expected {self.dim}")
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            raise ValueError("refusing to store an all-zero embedding")
        vector = vector / norm
        row_bytes = self.dim * 4
        with self._locked():
            row = self._row_count()
            with open(self.path, "ab") as handle:
                handle.write(vector.tobytes())
                handle.flush()
                os.fsync(handle.fileno())
            expected = (row + 1) * row_bytes
            size = self.path.stat().st_size
            if size != expected:
                # The shard grew or shrank under us. Drop the bytes we just
                # wrote and append again from a fresh row count.
                with open(self.path, "r+b") as handle:
                    handle.truncate(row * row_bytes)
                row = self._row_count()
                with open(self.path, "ab") as handle:
                    handle.write(vector.tobytes())
                    handle.flush()
                    os.fsync(handle.fileno())
            self.con.execute(
                "INSERT INTO vector_entry(model, record_id, content_hash, dim, row, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(model, record_id) DO UPDATE SET "
                "content_hash = excluded.content_hash, dim = excluded.dim, "
                "row = excluded.row, created_at = excluded.created_at",
                (self.model, record_id, content_hash, self.dim, row, now_iso()),
            )
        self._invalidate_matrix_cache()
        return row

    def upsert_many(
        self, entries: Sequence[tuple[str, np.ndarray, str]]
    ) -> int:
        """Append several vectors with one fsync and map each row.

        The real-content ingest writes thousands of records. One fsync per
        vector made that path needlessly slow. The mapping and the block are
        still written together; a failure before the mapping raises and the
        caller's transaction rolls the rows back. The caller owns the shard
        truncation if a failure happens after the append.
        """

        prepared: list[tuple[str, str, np.ndarray]] = []
        for record_id, vector, content_hash in entries:
            value = np.asarray(vector, dtype=np.float32).reshape(-1)
            if value.shape[0] != self.dim:
                raise ValueError(
                    f"vector has dimension {value.shape[0]}, expected {self.dim}"
                )
            norm = float(np.linalg.norm(value))
            if norm == 0:
                raise ValueError("refusing to store an all-zero embedding")
            prepared.append((str(record_id), str(content_hash), value / norm))
        if not prepared:
            return 0
        row_bytes = self.dim * 4
        with self._locked():
            start = self._row_count()
            block = b"".join(value.tobytes() for _record_id, _hash, value in prepared)
            with open(self.path, "ab") as handle:
                handle.write(block)
                handle.flush()
                os.fsync(handle.fileno())
            expected = (start + len(prepared)) * row_bytes
            if self.path.stat().st_size != expected:
                with open(self.path, "r+b") as handle:
                    handle.truncate(start * row_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
                raise RuntimeError("the vector shard changed during a batch append")
            timestamp = now_iso()
            for index, (record_id, content_hash, _vector) in enumerate(prepared):
                self.con.execute(
                    "INSERT INTO vector_entry(model, record_id, content_hash, dim, row, "
                    "created_at) VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(model, record_id) DO UPDATE SET "
                    "content_hash = excluded.content_hash, dim = excluded.dim, "
                    "row = excluded.row, created_at = excluded.created_at",
                    (
                        self.model,
                        record_id,
                        content_hash,
                        self.dim,
                        start + index,
                        timestamp,
                    ),
                )
        self._invalidate_matrix_cache()
        return len(prepared)

    def delete(self, record_id: str) -> None:
        self.con.execute(
            "DELETE FROM vector_entry WHERE model = ? AND record_id = ?",
            (self.model, record_id),
        )
        self._invalidate_matrix_cache()

    def truncate(self, rows: int) -> dict[str, int]:
        """Truncate the shard to ``rows`` and remove mappings beyond it.

        A failed write that appended a row before raising must not leave an
        orphan. The caller calls this inside its still-open database transaction;
        the failing record's row is uncommitted, so the rollback and this shard
        truncation agree on the same boundary. It is a no-op when no bytes were
        appended.
        """

        rows = int(rows)
        if rows < 0:
            raise ValueError("rows must be non-negative")
        row_bytes = self.dim * 4
        with self._locked():
            before = self._row_count()
            if rows > before:
                raise ValueError(f"cannot truncate from {before} rows to {rows}")
            if rows < before:
                with open(self.path, "r+b") as handle:
                    handle.truncate(rows * row_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
            self.con.execute(
                "DELETE FROM vector_entry WHERE model = ? AND row >= ?",
                (self.model, rows),
            )
            self._invalidate_matrix_cache()
            return {"before": before, "after": rows}

    def entry(self, record_id: str) -> dict | None:
        row = self.con.execute(
            "SELECT * FROM vector_entry WHERE model = ? AND record_id = ?",
            (self.model, record_id),
        ).fetchone()
        return dict(row) if row is not None else None

    # -- search -------------------------------------------------------------

    def _cache_signature(self) -> tuple[int, int, int]:
        stat = self.path.stat()
        version = int(self.con.execute("PRAGMA data_version").fetchone()[0])
        return (stat.st_size, stat.st_mtime_ns, version)

    def _matrix(self) -> _MatrixCache:
        """Load the shard and row metadata once; reload if the store moves."""

        signature = self._cache_signature()
        with self._matrix_cache_lock:
            cached = self._matrix_cache
            if cached is not None and cached.signature == signature:
                return cached
            rows = self.con.execute(
                "SELECT v.record_id, v.row, COALESCE(r.project_id, '') AS project_id "
                "FROM vector_entry v LEFT JOIN memory_record r ON r.id = v.record_id "
                "WHERE v.model = ? ORDER BY v.row",
                (self.model,),
            ).fetchall()
            total = self._row_count()
            record_ids = [str(row["record_id"]) for row in rows]
            project_names = tuple(sorted({str(row["project_id"]) for row in rows}))
            project_index = {name: index for index, name in enumerate(project_names)}
            project_codes = np.asarray(
                [project_index[str(row["project_id"])] for row in rows],
                dtype=np.int16,
            )
            if rows:
                row_numbers = np.asarray([int(row["row"]) for row in rows], dtype=np.int64)
                if int(row_numbers.max()) >= total:
                    raise RuntimeError("vector_entry points past the end of the shard")
                shard = np.memmap(
                    self.path,
                    mode="r",
                    dtype=np.float32,
                    shape=(total, self.dim),
                )
                try:
                    matrix = np.asarray(shard[row_numbers], dtype=np.float32).copy()
                finally:
                    del shard
            else:
                matrix = np.zeros((0, self.dim), dtype=np.float32)
            cached = _MatrixCache(
                signature=signature,
                record_ids=record_ids,
                project_codes=project_codes,
                project_names=project_names,
                matrix=matrix,
            )
            self._matrix_cache = cached
            return cached

    def search(
        self,
        query_vector: np.ndarray,
        limit: int = 50,
        allowed_ids: Iterable[str] | None = None,
        project_id: str | None = None,
    ) -> list[tuple[str, float]]:
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.dim:
            raise ValueError(f"query has dimension {query.shape[0]}, expected {self.dim}")
        norm = float(np.linalg.norm(query))
        if norm == 0:
            return []
        query = query / norm
        if (
            not self.matrix_cache_enabled
            or self.path.stat().st_size > MAX_MATRIX_BYTES
        ):
            return self._search_shard(query, limit, allowed_ids, project_id)
        return self._search_matrix(query, limit, allowed_ids, project_id)

    def _search_matrix(
        self,
        query: np.ndarray,
        limit: int,
        allowed_ids: Iterable[str] | None,
        project_id: str | None,
    ) -> list[tuple[str, float]]:
        """Exact search over the one contiguous copy of the shard."""

        cache = self._matrix()
        if not cache.record_ids:
            return []
        mask = np.ones(len(cache.record_ids), dtype=bool)
        if project_id is not None:
            first, second = visible_projects(project_id)
            visible = [
                cache.project_names.index(name)
                for name in (first, second)
                if name in cache.project_names
            ]
            if not visible:
                return []
            mask &= np.isin(cache.project_codes, visible)
        if allowed_ids is not None:
            allowed = set(allowed_ids)
            mask &= np.fromiter(
                (record_id in allowed for record_id in cache.record_ids),
                dtype=bool,
                count=len(cache.record_ids),
            )
        indices = np.flatnonzero(mask)
        if not len(indices):
            return []
        scores = cache.matrix[indices] @ query
        limit = max(1, min(int(limit), len(indices)))
        if limit < len(scores):
            top = np.argpartition(-scores, limit - 1)[:limit]
        else:
            top = np.arange(len(scores))
        top = top[np.argsort(-scores[top])]
        return [(cache.record_ids[indices[index]], float(scores[index])) for index in top]

    def _search_shard(
        self,
        query: np.ndarray,
        limit: int,
        allowed_ids: Iterable[str] | None,
        project_id: str | None,
    ) -> list[tuple[str, float]]:
        """The old per-query shard path, kept for the index comparison."""

        if project_id is None:
            rows = self.con.execute(
                "SELECT record_id, row FROM vector_entry WHERE model = ? ORDER BY row",
                (self.model,),
            ).fetchall()
        else:
            first, second = visible_projects(project_id)
            rows = self.con.execute(
                "SELECT v.record_id, v.row FROM vector_entry v "
                "JOIN memory_record r ON r.id = v.record_id "
                "WHERE v.model = ? AND r.project_id IN (?, ?) ORDER BY v.row",
                (self.model, first, second),
            ).fetchall()
        if not rows:
            return []
        allowed = set(allowed_ids) if allowed_ids is not None else None
        entries = [
            (row["record_id"], int(row["row"]))
            for row in rows
            if allowed is None or row["record_id"] in allowed
        ]
        if not entries:
            return []
        total_rows = self._row_count()
        row_numbers = np.array([entry[1] for entry in entries], dtype=np.int64)
        if row_numbers.max() >= total_rows:
            raise RuntimeError("vector_entry points past the end of the shard")
        scores = self._scores(row_numbers, total_rows, query)
        limit = max(1, min(int(limit), len(entries)))
        if limit < len(scores):
            top = np.argpartition(-scores, limit - 1)[:limit]
        else:
            top = np.arange(len(scores))
        top = top[np.argsort(-scores[top])]
        return [(entries[index][0], float(scores[index])) for index in top]

    def _scores(self, row_numbers: np.ndarray, total_rows: int, query: np.ndarray) -> np.ndarray:
        """Score the requested rows in bounded blocks (GR-11).

        The shard is memory-mapped and read a few megabytes at a time, so a
        262k-row index never becomes one resident copy per query. The arithmetic
        is the same float32 dot product as a whole-matrix multiply.
        """

        row_bytes = self.dim * 4
        block = max(1, _BLOCK_BYTES // row_bytes)
        scores = np.empty(len(row_numbers), dtype=np.float32)
        matrix = np.memmap(self.path, mode="r", dtype=np.float32, shape=(total_rows, self.dim))
        try:
            for start in range(0, len(row_numbers), block):
                chunk = row_numbers[start : start + block]
                scores[start : start + len(chunk)] = np.asarray(matrix[chunk]) @ query
        finally:
            del matrix
        return scores

    # -- maintenance --------------------------------------------------------

    def missing_or_stale(self, record_id: str, content_hash: str) -> bool:
        entry = self.entry(record_id)
        return (
            entry is None or entry["content_hash"] != content_hash or int(entry["dim"]) != self.dim
        )

    def dead_ratio(self) -> float:
        total = self._row_count()
        if total == 0:
            return 0.0
        live = int(
            self.con.execute(
                "SELECT COUNT(*) AS n FROM vector_entry WHERE model = ?", (self.model,)
            ).fetchone()["n"]
        )
        return max(0.0, 1.0 - live / float(total))

    def rebuild(self, records: Iterable[tuple[str, str]]) -> dict[str, int]:
        """Re-embed every record into a fresh shard (ML-23).

        ``repair()`` can only truncate and drop entries. This is the path that
        puts the vectors back: the caller passes ``(record_id, text)`` pairs,
        usually from ``memory_record``, and the shard is rewritten in one go.
        """

        embedder = get_embedder(self.model)
        body = bytearray()
        written: list[tuple[str, str, int]] = []
        row_bytes = self.dim * 4
        for record_id, text in records:
            vector = embed_documents(embedder, [text])[0]
            norm = float(np.linalg.norm(vector))
            if vector.shape[0] != self.dim or norm == 0:
                continue
            written.append((str(record_id), sha256_text(text), len(body) // row_bytes))
            body += (vector / norm).tobytes()
        with self._locked():
            self.con.execute("DELETE FROM vector_entry WHERE model = ?", (self.model,))
            for record_id, content_hash, row in written:
                self.con.execute(
                    "INSERT INTO vector_entry(model, record_id, content_hash, dim, row, "
                    "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (self.model, record_id, content_hash, self.dim, row, now_iso()),
                )
            atomic_write_bytes(self.path, bytes(body))
        self._invalidate_matrix_cache()
        return {"rows": len(written)}

    def compact(self) -> dict[str, int]:
        with self._locked():
            rows = self.con.execute(
                "SELECT record_id, row, content_hash FROM vector_entry "
                "WHERE model = ? ORDER BY row",
                (self.model,),
            ).fetchall()
            total = self._row_count()
            if not rows:
                atomic_write_bytes(self.path, b"")
                return {"before": total, "after": 0}
            highest = max(int(row["row"]) for row in rows)
            if highest >= total:
                raise RuntimeError(
                    "vector_entry points past the end of the shard; run repair() first"
                )
            if highest + 1 == total:
                # No gaps, so there is nothing to reclaim. Rewriting here would
                # drop a row another connection appended but has not committed
                # yet, which is exactly the ML-13 race.
                return {"before": total, "after": total}
            matrix = np.memmap(self.path, mode="r", dtype=np.float32, shape=(total, self.dim))
            try:
                vectors = np.asarray(matrix[[int(row["row"]) for row in rows]])
            finally:
                del matrix
            temporary = self.path.with_suffix(".tmp")
            temporary.write_bytes(vectors.astype(np.float32).tobytes())
            os.replace(temporary, self.path)
            self._invalidate_matrix_cache()
            for index, row in enumerate(rows):
                self.con.execute(
                    "UPDATE vector_entry SET row = ? WHERE model = ? AND record_id = ?",
                    (index, self.model, row["record_id"]),
                )
            return {"before": total, "after": len(rows)}

    def repair(self) -> dict[str, object]:
        """Make a corrupt or resized shard usable again (GR-10).

        A partial trailing row is truncated, and every entry that points past the
        new end is dropped. The records stay; only the vector mapping is lost, so
        the next pass re-embeds them.
        """

        row_bytes = self.dim * 4
        with self._locked():
            size = self.path.stat().st_size
            complete = size // row_bytes
            truncated = size - complete * row_bytes
            if truncated:
                with open(self.path, "r+b") as handle:
                    handle.truncate(complete * row_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
            dropped = int(
                self.con.execute(
                    "SELECT COUNT(*) AS n FROM vector_entry WHERE model = ? AND row >= ?",
                    (self.model, complete),
                ).fetchone()["n"]
            )
            self.con.execute(
                "DELETE FROM vector_entry WHERE model = ? AND row >= ?",
                (self.model, complete),
            )
            self._invalidate_matrix_cache()
            return {
                "bytes_before": size,
                "rows_after": complete,
                "truncated_bytes": truncated,
                "entries_dropped": dropped,
                "repaired": bool(truncated or dropped),
            }

    def stats(self) -> dict[str, object]:
        return {
            "model": self.model,
            "dim": self.dim,
            "rows": self._row_count(),
            "live": int(
                self.con.execute(
                    "SELECT COUNT(*) AS n FROM vector_entry WHERE model = ?", (self.model,)
                ).fetchone()["n"]
            ),
            "bytes": self.path.stat().st_size,
            "dead_ratio": round(self.dead_ratio(), 4),
        }
