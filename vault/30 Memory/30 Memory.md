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
- [[S3 Conditional Fusion, Live 49 and Expansion 2026-12-12]]: the conditional merge, the first 222 BGE write and the rejected expansion.
- [[S4 Live Writable Store 2026-12-12]]: the v2 move, BGE as the live embedder, vector-first and runtime write/forget.
- [[S5 Real Content Memory 2026-12-12]]: the separate 10,000-record real store, 40 real questions, corrected capacity, restart, serving, readiness and the closed cleanups.

## The state today

- The live store is `E:/BubbaAIv2/store/memory.sqlite3`, with the BGE shard at `store/vectors/bge-small-en-v1.5/vectors.f32`. The old `E:/BubbaAI/store` copy still exists and is not written by v2. The one path value is `memory_root` in `configs/serving-llamacpp.json`; the memory reader appends `store/memory.sqlite3`.
- The live embedder is **BGE** (`bge-small-en-v1.5`, 384 dimensions). `configs/memory.json` sets it, plus `vector_first` as the live fusion rule. The old hash arm is still in the store (222 rows); BGE has 222 live rows.
- S3 measured the live store before the move at **99.29% @5 and 100% @20**, 0 failures, with `S0-SEM-038` rank 1. S4 repeated the 222-record BGE index on the v2 copy: **1.000 @20** store, `S0-SEM-038` rank 1.
- S4 measured the vector-first union against conditional on the same 222-record index. Store R@20 was tied at **1.000**; paraphrase R@20 rose from **0.700** conditional to **0.775** vector-first. Vector-first is adopted. It gives up store R@5 (0.9716 against 0.9929) and store MRR (0.8731 against 0.8853); the accepted gate was R@20 on both sets. Expansion and the reranker stay off.
- The store is writable. `MemoryFabric.observe` stores text, kind, source and a caller id; the keyword row and the BGE vector must both exist before it returns. A live proof wrote `rec_runtime_proof_20261212T105321Z`, found it as the top hit through both channels, refused an unconfirmed forget, then removed it and compacted the BGE shard `223 -> 222`.
- Forget requires `confirm=True`. The CLI requires `--yes`; the MCP schema requires `confirm`; the memory side refuses a missing or false value. The site has no memory-delete control today; the memory tools are the only delete surface. A site confirm dialog is a site-owner item, not a memory-code change.
- The exact-text duplicate rule is data-backed: the 222 active records have **0** exact duplicate groups and **4** near-copy pairs at 0.9. Exact text reuses the existing record; a one-word variant is a new record, not a silent merge. The near detector still records the relationship when it sees it.
- The real content store is separate: `E:/BubbaAIv2/real-store/store/memory.sqlite3`, config `configs/memory-real.json`. It holds **10,000** chunks (10,000 BGE rows, 53,768,269 bytes) from the vault, README, docs and code comments, built with 96-character chunks and 16 overlap; **11** exact duplicate bodies were skipped and **2,591** later chunks were beyond the 10,000 cap. The build ingest took **464.5 s**.
- On 40 real project questions the real store scores **R@5 70.0%, R@20 85.0%, MRR 0.5619**; the same-word half is **90/95%**, the different-word half **50/75%**. The weak half is the paraphrased half, not the store size. A fresh process loads the saved store and BGE in **0.855 s** and answers a real question whose top hit is the gold heading. The full tables, the one serving answer and the corrected 50-add capacity run are in [[S5 Real Content Memory 2026-12-12]]; the old 230.8/175.8 ms pair was a one-add cold measurement and is withdrawn.
- The capacity numbers and the full proof tables are in [[S4 Live Writable Store 2026-12-12]] and [[S5 Real Content Memory 2026-12-12]].

## The one rule

The model may propose a fact. It may never write one as true. A fact needs a source, the source needs to be kept, and a correction is visible forever.
