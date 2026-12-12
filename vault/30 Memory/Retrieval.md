---
title: Retrieval
tags: [memory, retrieval, rag]
status: in progress
updated: 2026-12-12
path: bubba/cognition/memory/retrieval.py
---

Retrieval turns a question into a small, sourced pack of evidence under a hard token budget, and it records what it used so an answer can be checked.

## The turn loop

1. **Rewrite.** Clean the question, expand aliases and add the topic of the last two turns.
2. **Search three ways.** Keyword search, meaning search and graph expansion.
3. **Fuse.** Merge the three lists into one ranking. The fusion is reciprocal-rank style: the code returns one fused score, not three raw ranks.
4. **Re-rank.** Take the top 40 and keep 12.
5. **Pack.** Fit the 12 under a token budget, best item last, so the model reads the strongest evidence closest to the question.
6. **Write back.** One record, and any new fact that has a source.

## The budgets

| Budget | Tokens | Rule |
|---|---:|---|
| `cheap` | 2,048 | Short lookups |
| `standard` | 8,192 | The normal turn |
| `deep` | 253,952 | Needs a written reason of 12 characters or more |

The budget is a hard limit, not a target. `stopped_short` says the pack ran out of room.

## Sources are not optional

Every item carries its source ids and its channels. A pack with no source is a bug, not an answer. When nothing is found, the pack is empty and the reply says so.

## The graph channel

Up to 12 records seed a two-hop walk. The walk reads at most 60 nodes and 100 edges and emits at most 6 graph items. An edge item names the relation and both ends, so a reader can see why it was included.

## Measured targets

| Item | Target | Kind |
|---|---:|---|
| Recall at 20 | 85% or better on 150 labelled questions | Target |
| Mixed-set correctness | 60% or better | Target |
| Retrieval time | under 170 ms | Target |
| Standard answer | under 8 s | Target |
| Stale facts left open | zero | Target |

None of these is measured in this pass. The new store is empty.

## The state of meaning search

Today the active embedder is a hash embedder and the old store's 49 vectors belong to a retired name, so the vector channel returned no rows and fusion was lexical only. In the new folder the store is empty, so there are no vectors at all. The fix is S1: install `bge-small-en-v1.5`, embed on the CPU, and write one vector per item. Until then, do not claim meaning search works.
