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

- A **Project scope** card: the current project, a switch to another project, the line `Project default + shared. A turn sees its own project plus shared records and never another project's.`, and the scoped live-record count. The chosen project is kept in `localStorage` as `bubba.memoryProject`, shared by the Memory and Chat pages.
- Store status, integrity, path, table counts and the honest split: active records, tombstones and procedures. These store counts are labelled as the whole store; the scoped record count is in the Records card.
- The graph reader, only when the store is readable. It shows `Project default + shared` above the graph, uses one project plus `shared`, and says `No nodes in shared.` for an empty shared scope. The reader uses the tables the store actually has: `graph_node` and `graph_edge`.
- The live records for the chosen project plus `shared`: id, kind, source and a short preview. The header says how many are shown of the scoped live total.
- A delete control that needs the exact record id typed. It deletes only after the typed id matches.
- Contradictions, history, J-Space capture, Graph RAG and a memory snapshot.

## The honest state today

The store is present. At the last read on 2026-12-12T19:07Z, `/api/v2/memory/status` returned:

```json
{"available": true, "integrity": "ok", "path": "E:\\BubbaAIv2\\store\\memory.sqlite3", "tables": {"memory_record": 228, "procedure": 1, "graph_node": 41, "graph_edge": 36, "vector_entry": 449}, "counts": {"active_records": 224, "superseded_records": 3, "tombstones": 1, "live_records": 227, "procedures": 1, "current_procedures": 1}}
```

At the first read of this pass it had **223 active records** and **one tombstone**; `memory_record` was **224 rows: 223 active plus one tombstone**. The store is live: the memory owner's capacity run wrote four records and superseded three old ones while the pass ran, so the last read has **224 active records, 3 superseded records, one tombstone and 228 rows**. It also has **one procedure row** (`prc_dc0d3956caa8931c`, record `rec_367e229dab420b31`), current and not stale; the reader puts it into the turn path. The page reads this split from `/api/v2/memory/status`, not from a typed number. It has 41 graph nodes and 36 edges. The browser proof screenshot was taken at 222 live records; its turns wrote one more. The store moved from schema version 1 to 2 on 2026-12-12; `schema.sql` no longer creates `idx_procedure_current` before migration 2 adds the columns, and the migration did not change the content counts.

The graph reader was fixed on 2026-12-12. `/api/v2/memory/graph` was then made project-aware: it requires `project_id`, returns that project plus `shared`, and returns `per_project:true`. The admin whole-store read is explicit: `all_projects=true` and no project. On the live store, `project_id=default` returned `41` nodes, `36` edges and `227` records; the page showed `Project default + shared` and `50 shown of 227 live in default + shared`. Screenshot: `TrainWebsite/artifacts/project-scope/01-memory-default.png`. Switching to `shared` showed `Project shared only`, `0 live records in shared only` and `No nodes in shared.` Screenshot: `02-memory-shared.png`.

## Delete

`DELETE /api/v2/memory/records/{id}` requires a JSON body whose `confirm` is the exact record id. A missing or different value returns `400 confirm_required` and deletes nothing. The route removes the record in one raw SQLite transaction: it tombstones the `memory_record`, deletes its `doc`/raw text rows and every `vector_entry` row for the id. It returns the id, kind, source and the number of lexical and vector rows removed, and the page says what was removed. It does not use the memory package's `forget` path because that path's current confirmation/return shape does not match this route; the raw transaction is the measured path this pass. The schema is readable again after the migration fix, so this is a design choice, not a workaround. The page never deletes on one click: choose the row, type the id, then press delete.

The test copies the real store to a temp root and deletes there. It proves the wrong id leaves `tombstoned = 0`, and the exact id leaves no `doc` row and no `vector_entry` row. The live store was not deleted from.

## Calls

`GET /api/v2/memory/status`, `/memory/projects`, `/memory/graph?project_id=`, `/memory/records?project_id=`, `/memory/contradictions`, `/memory/history`; `DELETE /memory/records/{id}`; `POST /memory/captures`, `/memory/rag`, `/memory/snapshot`.

`GET /memory/graph` requires `project_id`; no project returns `400 project_id is required; pass all_projects=true only for an explicit whole-store admin read`. `all_projects=true` alone is the whole-store admin view. The scoped response has `per_project:true`, `project_id`, `shared:true`, `counts` (`nodes`, `edges`, `records`), `nodes`, `edges` and `meta`. Both a project and `all_projects=true` returns 400. The limit is 1 to 500.

## Tested and seen

- `/memory` returns 200. `GET /memory/status` returned `available:true` with the path above on the real server.
- The project control was seen in the browser with no model: `default` and `shared` were the two live choices. Default showed `Project default + shared`, 41 nodes, 36 edges, 227 records and `50 shown of 227 live in default + shared`; shared showed `Project shared only`, 0 records and `No nodes in shared.` Screenshots: `TrainWebsite/artifacts/project-scope/01-memory-default.png`, `02-memory-shared.png`.
- A stale `bubba.memoryProject=ghost` was seen in the browser: the page resolved the project before fetching, switched to `default`, and showed the real 227 records, not 0. Screenshot: `04-memory-stale-project.png`.
- If the record endpoint does not answer, the card says `The record count could not be read; no count is claimed.` and the list says `The record list was not read.` It does not print 0 as fact.
- `TrainWebsite/tests/test_project_scope.py`: **8 passed**. It proves both graph routes refuse two scopes, the exact missing-project error, the old route's admin read and limit validation, A/B node and edge separation with a shared node reaching both, counts matching the store, the page project label, `_chat_save` storing the turn project, the Chat turn keeping its project, and a corrupt snapshot returning 503 rather than the whole store. The A/B store is built in a temp root; the live store is read only.
- A corrupt store is detected by `PRAGMA quick_check`; the graph route reports `memory_corrupt`.
- The record list reads only live rows for the chosen project and shared; it showed 223 at the first read and 227 after the owner's writes. The page shows the first 50 and states the scoped total.
- The store card showed 223 active records, 1 tombstone and 1 current procedure at the first read, then 224 active, 3 superseded and 1 tombstone after the writes. The numbers come from `/memory/status`; they are not typed into the page. A test builds a small store, changes it, and checks the page numbers follow it: `TrainWebsite/tests/test_site_rebuild.py`.
- The delete test covers the typed-id refusal, both search arms, the tombstone and the removed message. See `TrainWebsite/tests/test_site_rebuild.py`.

Back to [[50 Website]].

## Open

- J-Space capture, Graph RAG and the memory snapshot still return `503 not_built`; the page says so.
- The node-detail route still returns `404` for a node id; the page shows the graph table, not a node-detail panel.
- The real Chat turn used project alpha on 2026-12-12: it answered `ALPHA-731`, used only the alpha record and saved `This turn ran as Project alpha + shared.` The proof restored the store with 0 proof rows.
- The Chat page now uses memory. Each used record is listed under the answer with its id, project, day, first line, score, matched words and live-check state; a check that did not run says not re-checked; an attempted failed check says when it ran and why it did not verify. No records says whether the answer came from weights or refused. A cited id that serving did not use is flagged with the real used ids kept. The list is not a card or panel. A stopped tool turn keeps the marker. That path is documented in [[Chat]].
