---
title: 30 Memory
tags: [index, memory]
status: in progress
updated: 2026-12-12
path: bubba/cognition/memory
---

The memory system stores what happened, what is true and what to do next, then finds the right pieces under a hard token budget and shows its sources.

Read in this order:

- [[Memory Tiers]]: working, episodic, semantic and procedural memory.
- [[Retrieval]]: the six-step turn loop and the three search channels.
- [[Facts and Dates]]: four dates, an erratum and no deletes.
- [[The Graph]]: nodes, relations and how a fact becomes an edge.
- [[Store Layout and Honesty]]: the files, the guard, the write policy and the nightly pass.

## The state today

- The code is here: SQLite store, vectors, graph, retrieval, contradictions, consolidation, daemon and MCP server.
- The store is empty. This folder is new, and nothing was copied from the old store.
- The embedder is still the hash embedder. The plan's `bge-small-en-v1.5` is not installed, so meaning search is not real yet.
- Procedural memory has zero rows and is wired: tables, a reader and tests. [[Memory Tiers]] says what that means.

## The one rule

The model may propose a fact. It may never write one as true. A fact needs a source, the source needs to be kept, and a correction is visible forever.
