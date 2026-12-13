---
title: Pages and API
tags: [website, pages, api]
status: live
updated: 2026-12-12
path: TrainWebsite/app/main.py
---

# Pages and API

The rebuilt site has eight daily pages, the first-run Setup page and one API prefix, `/api/v2`. The old `/api` prefix and the old static files remain only for the carried tests; the new pages do not call them.

## The pages

| Page | Route | Main reads | Main writes |
| --- | --- | --- | --- |
| Setup | `/setup` | setup checks, first-run flag | run safe setup steps, finish setup |
| Start | `/` | health, models, datasets, runs, snapshots, budget, doctor | stop the active job by its kind |
| Train | `/train` | defaults, models, datasets, runs, checkpoints, snapshots | create/resume run, recover, import/preview/delete dataset, stop/delete run |
| Serve | `/serve` | engines, serve status, serve health, models, estimate, fixed-eval reports | start, stop, set GGUF path |
| Chat | `/chat` | sessions, model list, memory state | create/rename/delete session, send/stream, stop |
| Code | `/code` | tree, file, changes | save, revert, create task |
| Memory | `/memory` | store status, graph, records, contradictions, history | delete record, snapshot, capture, Graph RAG |
| Eval | `/eval` | defaults, jobs, dashboard | preview, start, stop, dashboard |
| Settings | `/settings` | settings, processes, models, health | patch settings, set folders, rescan, stop an owned process |

## The API groups, measured

The app registers **203 method routes** in total on 2026-12-12. The rebuilt `site_api.py` registers **103** method routes under `/api/v2`; the old group keeps **100** routes under `/api`; the rest are page and asset routes. The count was measured from the live FastAPI route table after the Setup routes were added.

| `/api/v2` group | Examples |
| --- | --- |
| System | health, setup, doctor, settings, processes |
| Models | list, one, rescan |
| Datasets | list, search, info, preview, download, import, delete |
| Train | defaults, create, list, detail, checkpoints, recover, status, metrics, logs, stop, delete, export |
| Snapshots | list with source run and lineage dependency, rollback, delete, backup budget |
| Serve | engines, status, health, estimate, start, stop, GGUF path, fixed eval reports |
| Chat | sessions, messages, stream, stop, memory state, tools (switch and folder) |
| Memory | status, graph, node, records, delete, contradictions, history, snapshot, capture, RAG |
| Code | tree, file, save, changes, revert, tasks |
| Eval | defaults, preview, jobs, stop, dashboard |

Measured 2026-12-12 from the FastAPI route table. The count is a fact about this code, not a claim that every route has a finished worker.

## The shapes that do not change

- Errors use one envelope: `{"error": {code, message, action, field, details}, "request_id": ...}`. Every v2 non-2xx, including query validation, uses it.
- `POST`, `PUT`, `PATCH` and `DELETE` on v2 require `X-TrainWebsite: 1`; there is no login.
- The server binds `127.0.0.1` only. No auth, no users.
- One card lease: train, serve and capture are exclusive; eval is a consumer of a running server. The eval consumer path is built: a fixed eval starts `run_eval.py --base-url` against that server and never starts a second model.
- The context rule is one budget: the request may reach 256,000; above it the site refuses with a plain limit message. The training form allows 4,096 to 32,768, warns above 8,192, and never blocks at 32,768. The serving window is 4,096 to 262,144; above 32,768 the Serve page warns and still starts.

## Old routes

`/api` keeps its old shapes for the carried tests. A page never calls it. The old `/eval` static file is not served; the new page route is registered first. Old page files remain on disk for those tests.

## Known open parts

- The doctor, export/merge, GGUF export, EvalScope, dashboard, J-Space, Graph RAG and code-task workers return a plain `not_built` error. Snapshot rollback, delete and the lineage refusal are built on the app's `snapshots` path; the page names the snapshot, model and source run before a change.
- The llama.cpp release path is live: a real start, a real health, one real chat answer and a real stop ran on 2026-12-12. A second start is refused, and the page shows the server's own state and command. PyTorch is selectable and untested against a real folder on this pass.
- Chat tools are live: one switch, one folder, the serving owner's one loop and the steps on the page; a real turn read `toolbox/docs/q7-notes.txt` (31-F) on 2026-12-12. PyTorch says tools are off in one line.
- Chat Stop is server-side: a fresh page can stop the live stream, the partial reply is saved with `stopped:true`, and the next turn works. The fixed eval runner is built with a GGUF/PyTorch transport; a 1-item GGUF run scored 1/1. J-Space and GGUF export stay open.
- Chat memory is on when the store and serving's own probe both agree; the page sends `memory:true` and lists each used record under the answer with its id, project, day, first line, score, matched words and live-check state. A record whose check did not run says not re-checked; an attempted check that failed says when it ran and why it did not verify; no records says whether the answer came from weights or refused. A cited id serving did not use is flagged, never called sourced. The list is under the answer, not a card or panel. The VRAM line is live and sourced.
- The graph reader reads `graph_node` and `graph_edge`; the page shows 41 nodes and 36 edges. Memory delete needs the exact id typed and removes the lexical and vector arms.
- Train resume passes `RunConfig.resume_from` through `train_create`; every page load runs `trainer/recover.py` for live runs and never marks a live pid dead. The serving launcher now picks the S1 venv because it has both the backend and FastEmbed; without it, serving's own health reports memory false with the import reason.
- The 300-item fixed set is shown on `/eval` with its real count and the GGUF transport. It was not run in this pass; mrbubba starts it.
