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

- Store status, integrity, path and table counts.
- The graph reader and node detail, only when the store is readable.
- Contradictions, history, J-Space capture, Graph RAG and a memory snapshot.

## The honest state today

The store is present. Measured on 2026-12-12, `/api/v2/memory/status` returned:

```json
{"available": true, "integrity": "ok", "path": "E:\\BubbaAIv2\\store\\memory.sqlite3", "tables": {"memory_record": 223, "graph_node": 41, "graph_edge": 36, "vector_entry": 444}}
```

It has 222 records and 444 vector entries (`memory_record` is 223 including the schema row), 41 graph nodes and 36 edges. The graph route still returns `{"items":[],"total":0,"note":"The store has no graph_nodes table yet."}`; the store's table is `graph_node`, so the reader and the store disagree on the name. That mismatch is open, not an empty store.

## Calls

`GET /api/v2/memory/status`, `/memory/graph`, `/memory/contradictions`, `/memory/history`; `POST /memory/captures`, `/memory/rag`, `/memory/snapshot`.

## Tested and seen

- `/memory` returns 200. `GET /memory/status` returned `available:true` with the path above on the real server.
- The graph route returns `200` with an empty list and the note "The store has no graph_nodes table yet"; it does not invent rows. The store actually has a `graph_node` table (41 rows), so the reader's table name is the open mismatch.
- A corrupt store is detected by `PRAGMA quick_check`; the graph route reports `memory_corrupt`.
- The page was not shown with a real graph because the reader returns no rows.

Back to [[50 Website]].

## Open

- The graph reader looks for `graph_nodes`, but the store's table is `graph_node` (41 rows, 36 edges). Fix the reader's table name, then show the real graph.
- The Chat page still sends `memory:false`; the memory store is present but the Chat path does not use it.
- J-Space capture, Graph RAG and the memory snapshot return `503 not_built`.
