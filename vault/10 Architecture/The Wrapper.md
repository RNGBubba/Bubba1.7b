---
title: The Wrapper
tags: [architecture, wrapper, memory, jspace]
status: in progress
updated: 2026-12-12
path: bubba/cognition
---

The wrapper is the Python process that gives the model memory, a knowledge graph, J-Space readouts and retrieval, and it costs no video memory because it never loads the model's weights.

## What is inside

| Module | Job | State |
|---|---|---|
| `bubba/cognition/memory/` | Records, facts, vectors, graph, retrieval, retention | Built; store empty |
| `bubba/cognition/jspace/` | Logit lens, Jacobian row, steering, hooks | Built; needs a model to run |
| `bubba/cognition/cognitive_router.py` | Picks a path for a request: answer, look up, plan | Built; one plan branch imports the old model router |
| `bubba/cognition/workspace.py` | A small working set of slots for the current task | Built |
| `bubba/cognition/compression.py` | Compresses long context | Built |
| `bubba/cognition/gnn.py` | Graph helpers | Built |
| `bubba/cognition/runtime.py` | Ties the router, workspace and store together | Built |

## The loop

1. Rewrite the question: clean it, expand aliases, add the topic of the last two turns.
2. Run three searches: keywords, meaning, and graph expansion.
3. Fuse the three lists into one ranking.
4. Re-rank the top 40 and keep 12.
5. Pack them under a token budget, best item last.
6. Answer, then write back one record and any new sourced fact.

The full rules are in [[Retrieval]] and [[Memory Tiers]].

## What costs no video memory

The wrapper runs on the CPU. The embedder runs on the CPU. The database and the vectors live on `E:`. Nothing in this folder imports torch at import time, so the memory service starts on a machine with no CUDA at all. J-Space loads torch only when a capture runs, and a capture borrows the model, so it is refused while a training run holds the card.

## Known gaps

- `cognitive_router.py` lazily imports `bubba.modeling.router` for plan feasibility. That module is the old base's router and is not here. The import is inside the function, so the package imports cleanly, but that branch cannot run until it is replaced.
- The memory vault mirror writes its own folder names (`01-Memory`, `02-Entities`, …) into `vault/`. Those folders are git-ignored. See [[Store Layout and Honesty]].
