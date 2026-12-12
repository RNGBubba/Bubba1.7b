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
- [[S0 Baseline 2026-12-12]]: the first measured recall and latency, and what fails.
- [[S1 Fusion and Embedder 2026-12-12]]: the fusion cause and fix, the three columns and the embedder cost.
- [[S2 Paraphrase and Reranker 2026-12-12]]: the 49 re-embed, the no-shared-word paraphrase set and the rejected reranker.

## The state today

- The code is here: SQLite store, vectors, graph, retrieval, contradictions, consolidation, daemon and MCP server.
- The store in this new folder has no file yet. The S0 and S1 runs read the old store at `E:\BubbaAI\store\memory.sqlite3` through deleted snapshots; they do not copy the data here.
- S0 measured on 2026-12-12: recall@5 12.06%, recall@20 31.21%. Lexical search alone finds 99.29% at 20. The hash vector channel was the bottleneck, not the store. S1 fixed the fusion on 2026-12-12: recall@5 97.16%, recall@20 99.29%, 1 failure, with the old hash vector. The real BGE adds 0.0211 MRR and no recall on this set. [[S1 Fusion and Embedder 2026-12-12]] has the three columns; [[S0 Baseline 2026-12-12]] has the baseline.
- S2 measured on 2026-12-12: re-embedding the 49 old records on a snapshot closes `S0-SEM-038` (1→0, rank 1) and lifts the 141 store-word questions to **99.29% @5 and 100% @20** with the 222-record BGE index. On 40 no-shared-word paraphrases, the BGE vector channel finds **77.5% @20**, but the keyword-first fused path finds **35%**: the rule protects lexical noise and pushes out 17 of the 31 vector hits. The reranker is rejected (about 2 s mean, and paraphrase recall@5 and MRR fell). The live store is unchanged.
- The live store still uses the hash embedder. `bge-small-en-v1.5` is installed on E: for the S1 and S2 evaluations on the old store; it is not yet the new store's embedder. The 49 re-embed is an in-memory snapshot measurement, not a live write. The new store has no vectors.
- Procedural memory has zero rows and is wired: tables, a reader and tests. [[Memory Tiers]] says what that means.

## The one rule

The model may propose a fact. It may never write one as true. A fact needs a source, the source needs to be kept, and a correction is visible forever.
