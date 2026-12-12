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
- [[S5 Real Content Memory 2026-12-12]]: the 10,000-record real store, 40 real questions, corrected capacity, restart, serving, readiness and the closed cleanups. The 10,000-record numbers are historical after S7.
- [[S6 Procedural Memory 2026-12-12]]: the procedure table, writer, turn-path reader, duplicate/supersession, stale and erase rules, and the live served proof.
- [[S7 Chunk Rule 2026-12-12]]: the four-arm chunk measurement, the adopted 256/32 rule, the rebuilt 6,103-record store, final recall, restart and served answer.

## The state today

- The live store is `E:/BubbaAIv2/store/memory.sqlite3`, schema version **2**, with the BGE shard at `store/vectors/bge-small-en-v1.5/vectors.f32`. The old `E:/BubbaAI/store` copy still exists and is not written by v2. The one path value is `memory_root` in `configs/serving-llamacpp.json`; the memory reader appends `store/memory.sqlite3`.
- The live embedder is **BGE** (`bge-small-en-v1.5`, 384 dimensions). `configs/memory.json` sets it, plus `vector_first` as the live fusion rule. The live store has **223 active records** and **223 BGE rows**; `memory_record` has **224 total** with one tombstone, and the old hash arm has 222 rows.
- **Procedural memory is built and live.** The store has **1 current procedure** and **0 stale**. `prc_dc0d3956caa8931c` / record `rec_367e229dab420b31` is “Correct the memory capacity measurement”, version 1, outcome `success`, confidence 0.9, five ordered steps, `last_used_at` `2026-12-12T13:42:45Z`, `use_count` 2. The writer added one active record and one BGE row after a verified backup: **222 → 223** active, procedures **0 → 1**, `by_kind.procedural` **0 → 1**. The served answer named the procedure and all five steps; see [[S6 Procedural Memory 2026-12-12]].
- The one-current-row rule is by normalized name (casefold plus collapsed whitespace). A changed body creates a version, keeps the old row with `superseded_by`/`superseded_at`, and marks the old record `superseded`. An outcome change marks the old row stale. Stale rows (unused for `procedure_stale_days = 90`, or outcome changed) are never returned as current; `expire_stale_procedures` applies the age rule on the read path. `erase_procedure` needs `confirm=True` and removes every version's record, document, FTS rows and vector.
- The store is writable. `MemoryFabric.observe` stores text, kind, source and a caller id; the keyword row and the BGE vector must both exist before it returns. S4's live proof wrote `rec_runtime_proof_20261212T105321Z`, found it as the top hit through both channels, refused an unconfirmed forget, then removed it and compacted the BGE shard `223 -> 222`.
- Forget requires `confirm=True`. The CLI requires `--yes`; the MCP schema requires `confirm`; the memory side refuses a missing or false value. Erase for a procedure uses the same rule. The site has no memory-delete control today; that confirm dialog is a site-owner item, not a memory-code change.
- The exact-text duplicate rule is data-backed: the active records have **0** exact duplicate groups and **4** near-copy pairs at 0.9. Exact text reuses the existing record; a one-word variant is a new record, not a silent merge. A procedure duplicate is decided by normalized name, not by record text.
- The real content store is separate: `E:/BubbaAIv2/real-store/store/memory.sqlite3`, config `configs/memory-real.json`. S7 rebuilt it with the adopted **256/32** chunk rule and the heading kept, from one frozen 388-file snapshot (`e6793f9a…`): **6,103** records, **6,103** BGE rows, **34,933,325** bytes. The arm build took **505.940 s** and the final rebuild **303.560 s**; **13** exact duplicate bodies were skipped and **0** chunks were beyond the 10,000 cap. S5's 10,000-record, 96/16 numbers are historical.
- On the rebuilt real store, the same 40 real project questions score **R@5 75.0%, R@20 77.5%, MRR 0.4627** overall; same-word **95/95%**, different-word **55/60%**. The adoption gate was different-word R@5 rising from 45% to 55% while same-word R@5 rose from 90% to 95%; 512/64 failed the same-word floor and the no-heading arm failed badly. A fresh process loads the saved store in **0.663 s** and hits the gold heading on `real-same-03`; one served answer on the rebuilt store names a used record. See [[S7 Chunk Rule 2026-12-12]].
- The capacity numbers remain the S5 96/16, 10,000-record table; they were not re-run for the 6,103 store. Do not transfer them.

## The one rule

The model may propose a fact. It may never write one as true. A fact needs a source, the source needs to be kept, and a correction is visible forever.
