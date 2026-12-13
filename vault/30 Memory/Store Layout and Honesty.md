---
title: Store Layout and Honesty
tags: [memory, store, safety, retention]
status: in progress
updated: 2026-12-12
summary: The store files, write rules and source honesty rules.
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

Measured 2026-12-12 after S8 and the S9 migration: `store/` exists in the new folder with the live **224-active-record BGE store** (228 `memory_record` rows: 224 active, three superseded, one tombstone; 227 BGE rows; one procedure); `inbox/` and `reports/` exist but hold no memory data. The database is schema **4**; every record, fact, node, edge and procedure has a `project_id`, and all existing rows are in `default`. The old `E:/BubbaAI/store` copy still exists and is not written by v2. The one live path value is `memory_root` in `configs/serving-llamacpp.json`; `MemoryReader` appends `store/memory.sqlite3`.

The separate real content store has the same layout under `E:/BubbaAIv2/real-store/store/`; its config is `configs/memory-real.json` (`store_dir: "real-store/store"`). S7 rebuilt it with the adopted **256/32** chunk rule from one frozen source snapshot: **6,103** records and 6,103 BGE rows (**34,933,325** bytes) with the same database, raw and vector layout. It is not the live 223 store and no serving config points at it. See [[S7 Chunk Rule 2026-12-12]].

## Records are evidence, not truth

The live value wins. `MemoryFabric.verify_record(record_id, live_value, source=..., source_kind=...)` accepts only a **file**, **code** path or **tool** result; `source_kind="model"` raises `ValueError` and writes nothing. If the live value matches, the record keeps its content and gets a new `checked_at`, `check_status="verified"` and `changed_since=false`. If it differs, the old record keeps its exact text, gets `status="superseded"` and a dated `superseded_at`, and a new current record carries the live value. The new text names the old record id and states in plain words that the current source disagrees. The serving reader passes this text unchanged; the serving module only exposes the live-check switch and does not rewrite it. A record that cannot be checked keeps `check_status="unverified"` and is prefixed **UNVERIFIED MEMORY** by `MemoryFabric.search`.

**The turn check is automatic.** `MemoryFabric.search` checks a current hit that has a `source_ref` with `source_kind="file"` or `"code"`, or a fresh normal `meta.source` that resolves to a real file, once per turn. It reads under a 50 ms worker deadline and a 512 KB cap, extracts the fresh value with the record's `source_pattern` (or a stored `live_value`), stamps an unchanged record, or calls `verify_record` for a changed one before packing. A path with no extraction rule, a missing path or a failed check marks the record unverified; it is not guessed. The real turn proof on a copied live store corrected `rec_bfce59ff9f6cff72` to `rec_7abcddf71b786448` and the CPU answer returned 2 without a manual call; the check added 33.0 ms median to the warm search. **The 11.045 s CPU answer is the CPU model, not the check**; the check is 0.033 s of that time. See [[S8 Memory Honesty 2026-12-12]].

The live proof on 2026-12-12 wrote the S4 222 claim as a real record, used it as the old value, and used the current README 224 line as the fresh file; the first correction at 223 was kept and then corrected to 224 when the proof's own write changed the count. The old 222 claim record is `rec_4e311a196777c945` (written for the proof; superseded and kept); the 223 correction `rec_f68ad25bb2c918d5` and the long 224 correction `rec_466b43e2c0fea544` are also kept and superseded, and the current concise 224 record is `rec_351a96cd3f36a5f9`. The active count went 223 → 224. The answer prompt contained `LIVE VALUE`, `MEMORY CHECK` and the old id. See [[S8 Memory Honesty 2026-12-12]].

## Projects

`default` is the one project that owns the migrated live rows. `shared` is the small explicit scope for standing rules and requirements; it reaches every project, and nothing else does. A normal reader in project A reads `project_id IN (A, shared)`; asking for `shared` returns only `shared`. The lexical and vector indexes, graph nodes and edges, facts, contradictions, procedures, GraphRAG and `MemoryReader` all pass the project through. Record deduplication and graph-node identity are scoped, so the same text or name in A and B stays separate. The migration kept 228 records, 39 facts, 41 nodes, 36 edges and one procedure with identical before/after counts. The real proof answered `ALPHA-731` in A without a beta code and restored the live store; see [[S9 Project Memory 2026-12-12]].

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
