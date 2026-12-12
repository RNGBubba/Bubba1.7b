---
title: Memory Tiers
tags: [memory, tiers]
status: in progress
updated: 2026-12-12
path: bubba/cognition/memory/api.py
---

Memory has four tiers: the turns in the window, the record of what happened, the facts and notes, and the named procedures, and each has one job and one retention rule.

## Working memory

The last 6 turns, the current task and the ids already shown. It lives in the model's context window and is rebuilt each turn. It is not a table.

## Episodic memory

One record per turn, file read, tool result or decision. Append only. Each record has a kind, a title, the text, a source, a time, a project and a confidence. Raw text is stored as a hash-addressed blob, so the same text is stored once.

The record's detail is enough to answer "when did we decide this" and "which file did that come from".

## Semantic memory

Two tables:

- **Notes**: one distilled line, with a source and a confidence.
- **Facts**: subject, verb, object, true-from, true-until, recorded-at, invalidated-at, source and confidence. Facts feed the graph.

Semantic memory is the only tier the graph reads. A note can be edited; a fact can only be closed and replaced.

## Procedural memory

Name, trigger, steps and success count. Found by exact trigger, not by meaning. It has zero rows today.

Zero rows is a state, not a gap in the code: the tables, the reader, the tests and this note exist. The plan requires it as part of the done line, and it is.

## Retention

- A record is never edited in place. A correction is a new record that points at the old one.
- A fact that changes is closed with a date. The erratum stays visible.
- Decay is a weight in ranking, never a delete.
- Evidence packs are an audit trail: the newest 20 are kept, older ones are pruned on a consolidation pass.
- An automatic session with no record activity for 3600 seconds is closed on a pass, so its working memory can be promoted.

## What is not built

- The real embedder. See [[Retrieval]].
- Facts with all four dates wired through the write path. The columns exist; the writer is the S3 step.
- A per-project graph. Today the graph is shared by every project, and the API says so in one line.
