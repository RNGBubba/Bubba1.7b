---
title: Pages and API
tags: [website, pages, api]
status: in progress
updated: 2026-12-12
path: TrainWebsite/app/main.py
---

The site has twelve sections in one page shell plus two separate pages, and every page reads and writes through the JSON API under `/api`.

## The sections

| Section | What it shows |
|---|---|
| Overview | The machine, the project and the last runs |
| Datasets | Search the Hub, preview, download, import a local folder, check disk space |
| New Run | Model, dataset, context, steps, batch, adapter settings, with estimates before you press go |
| Runs | Every run, its state, loss, speed, memory, live log and metrics |
| Export | Merge or GGUF from a run's checkpoint, with the exact serve command |
| Server | Pick a model and a context, choose PyTorch or llama.cpp, watch tokens a second and cache size |
| Chat | Talk to the served model, with the memory panel that shows which records fed the answer |
| Code | Agentic work on the same server: propose, approve, apply, revert |
| Eval | Run the eval sets beside training, with a local EvalScope path |
| Internals | J-Space, the graph, Graph RAG trace and history |
| Snapshots | Every snapshot, its token count, rollback and delete |
| Doctor | The 4-bit, CUDA and environment check |

Separate pages: `internals.html` and `eval.html`.

## The API groups, measured

`app/main.py` registers 102 routes. By prefix:

| Group | Routes |
|---|---:|
| Internals | 17 |
| Code | 16 |
| Datasets | 12 |
| Runs | 11 |
| Serving | 9 |
| Chat | 8 |
| Eval | 8 |
| Snapshots | 3 |
| Everything else (health, models, gpu, doctor, paths, processes, overview, target, form, exports, EvalScope, fixed eval) | 18 |

Measured 2026-12-12 by counting `@app.<method>(` decorators. The count is a fact about this code, not a claim that every route is useful.

## The shapes that do not change

- Errors use `{"error": {"message", "type", "code"}}`, with `detail` kept as an alias.
- Mutating requests need `X-TrainWebsite: 1` and a same-origin `Origin` when one is present.
- The site binds loopback only. There is no auth.
- One GPU tenant at a time: a run, a J-Space capture and a training start refuse each other with 409.

## Known old-base parts

- `/api/models` and `/api/serving/models` read `configs/model-names.json`, which is not in the new home. Until the rebuild, a folder with no table entry shows its folder name.
- The Server and Chat pages still offer the old model ids. With an empty export list they show nothing to pick.
- The estimate is built for the old geometry classes. It must be rebuilt for LFM3.
