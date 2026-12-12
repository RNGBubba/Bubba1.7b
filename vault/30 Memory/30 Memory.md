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
- [[S8 Memory Honesty 2026-12-12]]: the live-value rule, the dated correction, the unverified mark, the fail-first tests, the real 222→223 proof and the live-store capacity numbers.
- [[S9 Project Memory 2026-12-12]]: schema 4, the `default` and `shared` scopes, the live migration, 16 project tests and the restored live proof.
- [[S10 Paraphrase Retrieval 2026-12-12]]: the frozen 40-question real set, the paraphrase arms, the fixed latency gate and why no arm was adopted.

## The state today

- The live store is `E:/BubbaAIv2/store/memory.sqlite3`, schema version **4**, with the BGE shard at `store/vectors/bge-small-en-v1.5/vectors.f32`. Every project-owned row now carries `project_id`; all 228 existing records, 39 facts, 41 nodes, 36 edges and one procedure are in **`default`**, and `shared` is the explicit scope that reaches every project. The migration kept every table count and the backup is `backups/20261212-143854`. The old `E:/BubbaAI/store` copy still exists and is not written by v2. The one path value is `memory_root` in `configs/serving-llamacpp.json`; the memory reader appends `store/memory.sqlite3` and takes the project from `memory_project` / the turn payload.
- The live embedder is **BGE** (`bge-small-en-v1.5`, 384 dimensions). `configs/memory.json` sets it, plus `vector_first` as the live fusion rule. The live store has **224 active records** and **227 BGE rows**; `memory_record` has **228 total** (224 active, three superseded, one tombstone), and the old hash arm has 222 rows. The S8 honesty chain starts at the old 222 claim record (`rec_4e311a196777c945`, written for the proof, superseded and kept), passes through the 223 correction (`rec_f68ad25bb2c918d5`) and the long 224 correction (`rec_466b43e2c0fea544`), both superseded and kept, and ends at the current concise 224 record (`rec_351a96cd3f36a5f9`).
- **Procedural memory is built and live.** The store has **1 current procedure** and **0 stale**. `prc_dc0d3956caa8931c` / record `rec_367e229dab420b31` is “Correct the memory capacity measurement”, version 1, outcome `success`, confidence 0.9, five ordered steps, `last_used_at` `2026-12-12T13:42:45Z`, `use_count` 2. The writer added one active record and one BGE row after a verified backup: **222 → 223** active, procedures **0 → 1**, `by_kind.procedural` **0 → 1**. The served answer named the procedure and all five steps; see [[S6 Procedural Memory 2026-12-12]].
- The one-current-row rule is by normalized name (casefold plus collapsed whitespace). A changed body creates a version, keeps the old row with `superseded_by`/`superseded_at`, and marks the old record `superseded`. An outcome change marks the old row stale. Stale rows (unused for `procedure_stale_days = 90`, or outcome changed) are never returned as current; `expire_stale_procedures` applies the age rule on the read path. `erase_procedure` needs `confirm=True` and removes every version's record, document, FTS rows and vector.
- The store is writable. `MemoryFabric.observe` stores text, kind, source and a caller id; the keyword row and the BGE vector must both exist before it returns. S4's live proof wrote `rec_runtime_proof_20261212T105321Z`, found it as the top hit through both channels, refused an unconfirmed forget, then removed it and compacted the BGE shard `223 -> 222`.
- Forget requires `confirm=True`. The CLI requires `--yes`; the MCP schema requires `confirm`; the memory side refuses a missing or false value. Erase for a procedure uses the same rule. The site has no memory-delete control today; that confirm dialog is a site-owner item, not a memory-code change.
- The exact-text duplicate rule is data-backed: the active records have **0** exact duplicate groups and **4** near-copy pairs at 0.9. Exact text reuses the existing record; a one-word variant is a new record, not a silent merge. A procedure duplicate is decided by normalized name, not by record text.
- The real content store is separate: `E:/BubbaAIv2/real-store/store/memory.sqlite3`, config `configs/memory-real.json`. S7 rebuilt it with the adopted **256/32** chunk rule and the heading kept, from one frozen 388-file snapshot (`e6793f9a…`): **6,103** records, **6,103** BGE rows, **34,933,325** bytes. The arm build took **505.940 s** and the final rebuild **303.560 s**; **13** exact duplicate bodies were skipped and **0** chunks were beyond the 10,000 cap. S5's 10,000-record, 96/16 numbers are historical.
- On the rebuilt real store, the same 40 real project questions score **R@5 75.0%, R@20 77.5%, MRR 0.4627** overall; same-word **95/95%**, different-word **55/60%**. The adoption gate was different-word R@5 rising from 45% to 55% while same-word R@5 rose from 90% to 95%; 512/64 failed the same-word floor and the no-heading arm failed badly. A fresh process loads the saved store in **0.663 s** and hits the gold heading on `real-same-03`; one served answer on the rebuilt store names a used record. See [[S7 Chunk Rule 2026-12-12]].
- **The real paraphrase gap is still open.** S10 froze 20 same-words and 20 different-words questions against the 6,103-record 256/32 store. The control is **95/95 same** and **55/60 different**; its latest search was **92.0 ms median / 106.9 ms p95** (earlier runs were 93.2 / 117.5 and 125.4 / 172.6). No arm cleared both recall and the fixed **150/250 ms** gate. The closest was the int8 TinyBERT top-10 reranker: **95/95 same, 60/60 different**, but **247.0 / 337.4 ms** (an earlier run was 191.3 / 248.9); the full reranker was **95/100 same, 60/70 different** at **3.0 / 4.5 s**. The live `vector_first` path stays. See [[S10 Paraphrase Retrieval 2026-12-12]].
- **Live capacity was measured on the live snapshot at 223 active records (2026-12-12).** 50 real adds: median **23.877 ms**, p95 **43.643 ms**; the copy had 273 active after the adds. 40 real searches at 223: median **9.900 ms**, p95 **11.816 ms**. BGE ran on the CPU and the live database was opened read-only; the add writes went to a verified copy. Result `data/eval/memory/live_capacity.json`. The S5 96/16 table is **historical** and is not the live number.
- **Honesty is built.** A new observation is marked `unverified` until a file, code or tool result checks it. `MemoryFabric.verify_record` updates the check date when the value is unchanged and creates a dated correction when it differs; the old record stays as `superseded` with `superseded_at`, never deleted. The correction text carries `LIVE VALUE` and `MEMORY CHECK`, so the existing reader prompt states that an older record disagrees. A model source is refused. Unchecked records are prefixed `UNVERIFIED MEMORY` in search results.
- **Per-project isolation is live.** A normal lookup in project A reads A plus `shared` and never B; the graph walk, facts, procedures and GraphRAG use the same filter. The reader's project is `MemoryReader(project_id=...)`; serving sets it from `memory_project` and a turn can override it. The real proof used A, B and shared on the migrated live store, answered `ALPHA-731` in A with no beta code, then restored the verified snapshot; proof rows left behind: **0**. See [[S9 Project Memory 2026-12-12]].
- **The turn checks live sources.** `MemoryFabric.search` checks each current hit with a file/code path once per turn, under a 50 ms worker deadline and 512 KB cap. It extracts the fresh value with the record's `source_pattern` (or a stored `live_value`), stamps an unchanged check, or corrects a changed one inside the turn. A fresh source path with no rule, a missing path, a lost pattern or a slow read marks the hit unverified. The real turn proof corrected a file-backed record with no manual call; the check added 33.0 ms median to the warm search. See [[S8 Memory Honesty 2026-12-12]].

## The one rule

The model may propose a fact. It may never write one as true. A fact needs a source, the source needs to be kept, and a correction is visible forever. A record is evidence, not truth: the live file, code or tool result wins, and the prompt says so when the old record disagrees.
