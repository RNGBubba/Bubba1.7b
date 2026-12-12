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

The store is **not there**. The route returns:

```json
{"available": false, "integrity": "missing", "path": "E:\\BubbaAIv2\\store\\memory.sqlite3", "tables": {}}
```

The page says that plainly and lists the expected path. It shows no rows and does not copy the old store. The old store is in `E:\BubbaAI`, and the new home does not alias it.

## Calls

`GET /api/v2/memory/status`, `/memory/graph`, `/memory/contradictions`, `/memory/history`; `POST /memory/captures`, `/memory/rag`, `/memory/snapshot`.

## Tested and seen

- `/memory` returns 200. `GET /memory/status` returns `available:false` with the path above on the real server.
- The graph route returns `503 memory_unavailable` while the store is missing; it does not return empty rows dressed as a graph.
- A corrupt store is detected by `PRAGMA quick_check`; the graph route reports `memory_corrupt`.
- The page was not shown with a real graph because there is no store to show.

Back to [[50 Website]].

## Open

- J-Space capture, Graph RAG and memory snapshot return `503 not_built`.
- The graph tables are not present in this home, so the graph viewer has no data.
- The store must be created by the memory workstream; the page must not create or invent it.
