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
- [[S3 Conditional Fusion, Live 49 and Expansion 2026-12-12]]: the conditional merge, the 222 BGE live write and the rejected expansion.

## The state today

- The code is here: SQLite store, vectors, graph, retrieval, contradictions, consolidation, daemon and MCP server.
- The store in this new folder has no file yet. The S0 and S1 runs read the old store at `E:\BubbaAI\store\memory.sqlite3` through deleted snapshots; they do not copy the data here.
- S0 measured on 2026-12-12: recall@5 12.06%, recall@20 31.21%. Lexical search alone finds 99.29% at 20. The hash vector channel was the bottleneck, not the store. S1 fixed the fusion on 2026-12-12: recall@5 97.16%, recall@20 99.29%, 1 failure, with the old hash vector. The real BGE adds 0.0211 MRR and no recall on this set. [[S1 Fusion and Embedder 2026-12-12]] has the three columns; [[S0 Baseline 2026-12-12]] has the baseline.
- S2 measured on 2026-12-12: re-embedding the 49 old records on a snapshot closes `S0-SEM-038` (1→0, rank 1) and lifts the 141 store-word questions to **99.29% @5 and 100% @20** with the 222-record BGE index. On 40 no-shared-word paraphrases, the BGE vector channel finds **77.5% @20**, but the keyword-first fused path finds **35%**: the rule protects lexical noise and pushes out 17 of the 31 vector hits. The reranker is rejected (about 2 s mean, and paraphrase recall@5 and MRR fell).
- S3 measured on 2026-12-12: the conditional rule keeps the safe top 20 and appends the vector top-20 hits when the keyword hit is confident, and lets the vector list lead when it is weak. On BGE it is **99.29/100 store and 37.5/70 paraphrase**; on hash it is **0/2.5 paraphrase**, so the live hash default stays safe. The live store now has all **222 BGE vectors**; the live BGE path verifies **141/141 @20**, `S0-SEM-038` rank 1. The hash path still has the 49 old rows. PRF expansion is rejected (35/77.5 against 42.5/77.5, 3.3× slower); the reranker is out for good.
- The live app still uses the hash embedder. `bge-small-en-v1.5` is installed on E: and now holds 222 live vectors, but switching the default embedder is a decision. The new store in this folder still has no file; the live store is the old one at `E:\BubbaAI\store\memory.sqlite3`.
- Procedural memory has zero rows and is wired: tables, a reader and tests. [[Memory Tiers]] says what that means.

## The one rule

The model may propose a fact. It may never write one as true. A fact needs a source, the source needs to be kept, and a correction is visible forever.
