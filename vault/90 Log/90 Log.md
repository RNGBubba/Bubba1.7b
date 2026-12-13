---
title: 90 Log
tags: [index, log]
status: done
updated: 2026-12-13
path: vault/90 Log
---

One dated note per change pass, newest first, so a reader can see what changed, why, and what broke.

- [[2026-12-13 One-Stop Setup]]: `Setup.cmd` / `Setup.sh` share one installer; the Windows checks, model table, missing-model and failed-install stops, re-do and start were exercised; Linux is a labelled simulation and not a Linux run; the setup tests are **11 passed**, the focused group **27 passed**.

- [[2026-12-13 Serve and Dataset Proof]]: Q4_K_M at 8,192 served from the RTX 3060 at **80.147 tokens/s**; the public TinyStories 100-row slice needed **209.96 MB** against **1.54 TB** free and downloaded **31,729 bytes**; a 4-row C: folder imported in place; the dataset path tests are **6 passed**.

- [[S13 Write Path and Search Levers 2026-12-12]]: the private name is gone from the public sets and the frozen hashes are re-pinned; the write baseline is **43.1/49.8 ms** search, **144 ms** add, **126 ms** edit and **12.7 ms** delete; one transaction cuts **50 adds 9.455→3.867 s** and **50 edits 3.324→0.710 s**; every approximate search lever changed the top-20 set and was rejected.

- [[2026-12-12 Reasoning-Loop Memory Harness]]: the loop error path is fixed; the packed grid peaks at **7/20** with 5/3,000 at 512, but no cell is adopted because the refusal count rises; the frozen 100 holds the gain, smaller on fresh questions; the answer budget becomes **16,384** on 2026-12-13 (4,096/16,384 both **12/40**, 17 sourced, 6 refusals; 16,384 peaks **3,801 MiB** and adds nothing on the gate; `real-diff-62` still refuses); **focused 13 tests**; the card is free at **585 MiB**.

- [[2026-12-12 Trainer Long-Run Audit]]: an 8-hour trainer audit found and fixed the resume replay, the stop checkpoint's token ledger, a prefetch deadlock, a one-shard cache stall, broken-checkpoint litter, resumed result double counting, a resume past `max_steps`, and a disk plan that left out the 3.46 GB merged export; the site handoffs are the missing pre-run snapshot, cross-drive merge staging cleanup, and the target-drive check. Disk maths: 146 checkpoints, 5 kept, 6 peak, 1.19 GB, plus 3.46 GB export, 40 MiB logs.

- [[S11 100-Question Paraphrase and Index 2026-12-12]]: the frozen set grows to **100** (50/50, 37 short / 25 medium / 38 long, 21 two-record answers); the exact control is **88/96 same, 52/64 different** at **122.1 / 238.6 ms**; the cached exact stage keeps **100/100** top-20 sets and cuts search to **71.0 / 153.6 ms**; TinyBERT top-10 reaches **94/58** but p95 fails **4/7**, so the stage is adopted and no reranker is.

- [[2026-12-12 Serving Full Pass]]: the serving group is **54 passed, 0 skipped** twice on the quiet card (**93.06 s**, **112.37 s**), the live-store test ran as a real S1 child (**1 passed in 7.07 s**, and again in both groups), the shipped store is the 228-row / 224-active store (the 6,103-record `real-store` is the separate S10 store), and the 115 tok/s LM Studio number is consistent with a short prompt: 137.8 Q4 / 92.4 Q8_0 at a 45-token prompt against **50.7** at a 252,557-token prompt.
- [[2026-12-12 Release Check]]: `scripts/check_release.py` is the publish gate; the clean tree passes, a fake key and a missing README section fail with the right message, and the guard workflow runs it as a second job.
- [[2026-12-12 README Rebuild]]: the root README is the front door again: six sections, about two screens, 30 relative vault links and 0 broken, every command run; the long test, site, serving and memory histories stay in their notes.
- [[2026-12-12 Public Repo]]: the public repo exists; the guard covers weights, runs, the store, the memory mirror and machine files; the scan found a home-folder path in two committed proof files, so the push stopped before anything left the machine.
- [[2026-12-12 Continued Training]]: a merged checkpoint is a base for the next run; the config and result carry `continued_from`, `base_step` and `base_tokens` (the result adds `merged_from`), the lineage carries `run_id` and `merged`, the preflight accepts the merged folder's own manifest when the vendor record is stale, a merge now writes a manifest even for the real LFM3 base (no `bubba_export.json`) and a CLI merge is read from `export.json`, a rollback keeps the merged run id, and `recover.py` writes `interrupted`; the site recovery scan/tests now accept `interrupted` (cross-owner, on the coordinator's instruction), the four states are in [[Recovery States]], and the card proof is open because Chat 3's serving held the card.
- [[2026-12-12 Night Plan Proof]]: the real mix is 795 shards / 1,518,422 rows and 1.098B LFM3 tokens on a 61-shard sample (the documented 1.153B is the old tokenizer's); packed 4,096-token throughput on the GPU is 1,036.5 tokens/s on the fresh 200-step run of 2026-12-12 with the current trainer (the plan rate; the 16-step campaign measured 1,064.3, a short upper bound; grad-accum 2/4/8 and batch 2/4 rejected on loss; workers, pinned memory, TF32 and compile slower; sequence 2,048 fast but 2.4% above the loss gate; the shape stays); 8 h is 7,287 steps / 29.8M tokens / 0.027 of one pass and 1.19 GB of checkpoints; the 200-step loss went 2.62 -> 1.01; the preflight prints the plan line, and the converter fetches from its pin with one command.
- [[2026-12-12 Overnight Safety]]: resume is exact (40 straight vs 20+stop+resume: max loss delta 0.000000, same adapter sha256), checkpoints are written atomically and pruned by count, a killed writer leaves the previous checkpoint, preflight refuses with a number before the base loads, a dead run is marked and offered a resume, and the base hash is re-recorded only on purpose.
- [[2026-12-12 Chat Tools and VRAM]]: Chat runs the serving owner's one tool loop from the page, shows the two file steps and the 31-F answer, saves the switch across a reload; the Serve page adds a sourced VRAM line and a browser-proved failed start; the path guard's one current offender is named.
- [[2026-12-12 Release Chain]]: one short run goes train through the site, save, merge, GGUF with the build's converter, serve through `bubba.serving`, and answer `7391` where the base cannot; 123.4 s end to end, with the expert arm cut and the trust record bound to a weight hash.
- [[2026-12-12 S3 Conditional Fusion and Live 49]]: the conditional rule is adopted for BGE (99.29/100 store, 37.5/70 paraphrase) but not hash (0/2.5); the 222 BGE vectors are written to the live store (141/141 @20, before/after hashes), expansion is rejected, and the reranker is out for good.
- [[2026-12-12 S2 Paraphrase and Reranker]]: the 49 re-embed closes S0-SEM-038 on a snapshot, the no-shared-word set exposes the keyword-first cost (BGE vector 77.5% vs fused 35%), and the 2 s reranker is rejected.
- [[2026-12-12 Trainer Phase 2 Close]]: the trainer starts under the torch interpreter from config, the page warns above 8,192 with the measured cost, and a real 2-step run through the site finished. Its MoE guard was cut the same day; see Release Chain.
- [[2026-12-12 S1 Fusion and Embedder]]: the sum-RRF cause, the safe fusion, the three measured columns and the BGE cost.
- [[2026-12-12 Site Rebuild]]: the eight rebuilt pages, the 72/7 site suite, the 51-row parity audit and the open defects.
- [[2026-12-12 Trainer Phase 2]]: every layer type trains, the geometry comes from the model, the base is hashed, the result file is always written, and the cache defect is measured.
- [[2026-12-12 S0 Memory Baseline]]: 150 labelled questions, the read-only runner and the first measured recall and latency.
- [[2026-12-12 The New Home]]: the move, the vault, the README and the first real test run.
