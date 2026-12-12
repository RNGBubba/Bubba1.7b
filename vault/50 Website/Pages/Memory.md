---
title: Memory
tags: [website, page, memory]
status: partial
updated: 2026-12-12
path: TrainWebsite/web/site/pages.js
route: /memory
api: /api/v2
---

# Memory

Memory shows the store and the cognitive work the plan allows. It is live at `/memory`.

## What the page shows

- Store status, integrity, path, table counts and the honest split: active records, tombstones and procedures.
- The graph reader and node detail, only when the store is readable. The reader uses the tables the store actually has: `graph_node` and `graph_edge`.
- The live records: id, kind, source and a short preview.
- A delete control that needs the exact record id typed. It deletes only after the typed id matches.
- Contradictions, history, J-Space capture, Graph RAG and a memory snapshot.

## The honest state today

The store is present. At the last read on 2026-12-12T19:07Z, `/api/v2/memory/status` returned:

```json
{"available": true, "integrity": "ok", "path": "E:\\BubbaAIv2\\store\\memory.sqlite3", "tables": {"memory_record": 228, "procedure": 1, "graph_node": 41, "graph_edge": 36, "vector_entry": 449}, "counts": {"active_records": 224, "superseded_records": 3, "tombstones": 1, "live_records": 227, "procedures": 1, "current_procedures": 1}}
```

At the first read of this pass it had **223 active records** and **one tombstone**; `memory_record` was **224 rows: 223 active plus one tombstone**. The store is live: the memory owner's capacity run wrote four records and superseded three old ones while the pass ran, so the last read has **224 active records, 3 superseded records, one tombstone and 228 rows**. It also has **one procedure row** (`prc_dc0d3956caa8931c`, record `rec_367e229dab420b31`), current and not stale; the reader puts it into the turn path. The page reads this split from `/api/v2/memory/status`, not from a typed number. It has 41 graph nodes and 36 edges. The browser proof screenshot was taken at 222 live records; its turns wrote one more. The store moved from schema version 1 to 2 on 2026-12-12; `schema.sql` no longer creates `idx_procedure_current` before migration 2 adds the columns, and the migration did not change the content counts.

The graph reader was fixed on 2026-12-12. `/api/v2/memory/graph` now returns 41 nodes and 36 edges, with the note `Read from graph_node: 41 nodes and 36 edges in the store.` The page shows both counts and the node table. Screenshot: `proofs/memory-graph-20261212b.png`.

## Delete

`DELETE /api/v2/memory/records/{id}` requires a JSON body whose `confirm` is the exact record id. A missing or different value returns `400 confirm_required` and deletes nothing. The route removes the record in one raw SQLite transaction: it tombstones the `memory_record`, deletes its `doc`/raw text rows and every `vector_entry` row for the id. It returns the id, kind, source and the number of lexical and vector rows removed, and the page says what was removed. It does not use the memory package's `forget` path because that path's current confirmation/return shape does not match this route; the raw transaction is the measured path this pass. The schema is readable again after the migration fix, so this is a design choice, not a workaround. The page never deletes on one click: choose the row, type the id, then press delete.

The test copies the real store to a temp root and deletes there. It proves the wrong id leaves `tombstoned = 0`, and the exact id leaves no `doc` row and no `vector_entry` row. The live store was not deleted from.

## Calls

`GET /api/v2/memory/status`, `/memory/graph`, `/memory/records`, `/memory/contradictions`, `/memory/history`; `DELETE /memory/records/{id}`; `POST /memory/captures`, `/memory/rag`, `/memory/snapshot`.

## Tested and seen

- `/memory` returns 200. `GET /memory/status` returned `available:true` with the path above on the real server.
- The graph card showed `41 nodes`, `36 edges` and the table of 41 rows from `graph_node` in the browser. Screenshot: `proofs/memory-graph-20261212b.png`.
- A corrupt store is detected by `PRAGMA quick_check`; the graph route reports `memory_corrupt`.
- The record list reads only live rows; it showed 223 at the first read and 227 after the owner's writes. The page shows the first 50.
- The store card showed 223 active records, 1 tombstone and 1 current procedure at the first read, then 224 active, 3 superseded and 1 tombstone after the writes. The numbers come from `/memory/status`; they are not typed into the page. A test builds a small store, changes it, and checks the page numbers follow it: `TrainWebsite/tests/test_site_rebuild.py`.
- The delete test covers the typed-id refusal, both search arms, the tombstone and the removed message. See `TrainWebsite/tests/test_site_rebuild.py`.

Back to [[50 Website]].

## Open

- J-Space capture, Graph RAG and the memory snapshot still return `503 not_built`; the page says so.
- The node-detail route still returns `404` for a node id; the page shows the graph table, not a node-detail panel.
- The Chat page now uses memory. Its records are shown on the answer, an answer with no record id is marked unsourced, and a cited id that serving did not use is marked **unknown id** with the real used ids kept below. A stopped tool turn keeps the marker. That path is documented in [[Chat]].
