---
title: Store Layout and Honesty
tags: [memory, store, safety, retention]
status: in progress
updated: 2026-12-12
path: bubba/cognition/memory/db.py
---

The store is one SQLite database plus raw blobs and vector shards under `store/`, guarded so a test can never write to the owner's live data.

## The files

```
store/
  memory.sqlite3        the database, WAL mode
  memory.sqlite3-wal    the write-ahead log
  raw/                  hash-addressed raw text, one blob per hash
  vectors/              vector shards and their meta.json
vault/                  the hand-written notes
vault/01-Memory/        the machine mirror of records (git-ignored)
vault/02-Entities/      the machine mirror of graph nodes (git-ignored)
vault/03-Sessions/      session notes (git-ignored)
vault/04-Retrieval/     retrieval notes (git-ignored)
vault/05-Project/       project notes (git-ignored)
vault/06-Contradictions/ contradiction notes (git-ignored)
inbox/                  files to ingest
reports/                generated reports
```

Measured 2026-12-12: `store/` exists in the new folder with the live **223-active-record BGE store** (224 `memory_record` rows including one tombstone, 223 BGE rows, one procedure); `inbox/` and `reports/` exist but hold no memory data. The old `E:/BubbaAI/store` copy still exists and is not written by v2. The one live path value is `memory_root` in `configs/serving-llamacpp.json`; `MemoryReader` appends `store/memory.sqlite3`.

The separate real content store has the same layout under `E:/BubbaAIv2/real-store/store/`; its config is `configs/memory-real.json` (`store_dir: "real-store/store"`). S7 rebuilt it with the adopted **256/32** chunk rule from one frozen source snapshot: **6,103** records and 6,103 BGE rows (**34,933,325** bytes) with the same database, raw and vector layout. It is not the live 223 store and no serving config points at it. See [[S7 Chunk Rule 2026-12-12]].

## The guard

`store/memory.sqlite3` is the owner's data. Three layers stop a test from changing it:

1. `assert_not_live_store(path)` raises on a read-write open of the live path.
2. `guard.install()` wraps `sqlite3.connect`, so even a direct connect is checked.
3. `BUBBA_STORE_GUARD=1` makes `db.connect` check in a process that never installed the guard.

`BUBBA_ALLOW_LIVE_STORE=1` is the deliberate escape hatch for the owner's own app or a maintenance script. A read-only URI (`mode=ro`) is always allowed, because reading is not the risk.

## Why the viewer copies the store

The store runs in WAL mode. A read-only SQLite open of a WAL database still writes a `-shm` file, and on Windows that open failed. The Internals viewer therefore copies `memory.sqlite3` and its `-wal` with plain file reads, folds the WAL into the copy, runs `quick_check`, and reads the copy only. It never opens the live store with SQLite.

## The nightly pass

Planned, in this order: consolidate, summarise, prune vectors, check summaries. Each step writes what it did, so a quiet night and a broken night look different.

## Open issues

- The memory vault mirror writes its own folder names into `vault/`, beside the hand-written notes. The folders are git-ignored, and the mirror is not enabled by the site in this pass. A future decision should either move the mirror under `store/vault/` or give it a clear name.
- Vector compaction keeps 30% of shards. That ratio is a default from the plan, not a measured optimum.
