---
title: 90 Log
tags: [index, log]
status: done
updated: 2026-12-12
path: vault/90 Log
---

One dated note per change pass, newest first, so a reader can see what changed, why, and what broke.

- [[2026-12-12 Release Chain]]: one short run goes train through the site, save, merge, GGUF with the build's converter, serve through `bubba.serving`, and answer `7391` where the base cannot; 123.4 s end to end, with the expert arm cut and the trust record bound to a weight hash.
- [[2026-12-12 S3 Conditional Fusion and Live 49]]: the conditional rule is adopted for BGE (99.29/100 store, 37.5/70 paraphrase) but not hash (0/2.5); the 222 BGE vectors are written to the live store (141/141 @20, before/after hashes), expansion is rejected, and the reranker is out for good.
- [[2026-12-12 S2 Paraphrase and Reranker]]: the 49 re-embed closes S0-SEM-038 on a snapshot, the no-shared-word set exposes the keyword-first cost (BGE vector 77.5% vs fused 35%), and the 2 s reranker is rejected.
- [[2026-12-12 Trainer Phase 2 Close]]: the trainer starts under the torch interpreter from config, the page warns above 8,192 with the measured cost, and a real 2-step run through the site finished. Its MoE guard was cut the same day; see Release Chain.
- [[2026-12-12 S1 Fusion and Embedder]]: the sum-RRF cause, the safe fusion, the three measured columns and the BGE cost.
- [[2026-12-12 Site Rebuild]]: the eight rebuilt pages, the 40/7 suite, the 51-row parity audit and the open defects.
- [[2026-12-12 Trainer Phase 2]]: every layer type trains, the geometry comes from the model, the base is hashed, the result file is always written, and the cache defect is measured.
- [[2026-12-12 S0 Memory Baseline]]: 150 labelled questions, the read-only runner and the first measured recall and latency.
- [[2026-12-12 The New Home]]: the move, the vault, the README and the first real test run.
