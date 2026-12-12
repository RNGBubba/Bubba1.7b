---
title: Gates
tags: [testing, gates, phase0]
status: done
updated: 2026-12-12
path: INVENTORY.md
---

The Phase 0 gate has five items, and each one is either proved with a command or named as not proved.

| # | Gate item | State | Proof |
|---|---|---|---|
| 1 | The new folder imports cleanly | Pass | `import bubba`, `bubba.cognition.memory`, `bubba.serving`, `bubba.data_pipeline`, `bubba.evaluation`; and `import app.main`, `trainer.train` with `TrainWebsite/` on the path |
| 2 | The kept test suite runs | Pass | 1002 passed, 12 skipped, 0 failed in 280.07 s; the S0/S1/S2/S3 memory tests are separate: 23 eval/fusion, 4 S1, 8 S2, 5 S3, 71 scoped, 14 graph, 2 path |
| 3 | The vault explains how to run the project | Pass | [[00 Start Here]] to [[How to Run It]], every wikilink checked |
| 4 | A fresh clone of the local repo has what it needs | Pass | A clone at the final commit imported and passed the full suite: 1002 passed, 12 skipped in 257.35 s |
| 5 | Nothing came from the old folder without a reason | Pass | `inventory.json`, 237 entries, plus the new-file list |

## What the gate does not cover

- The trainer has not trained LFM3. That is Phase 1.
- The site has not been rebuilt. That is Phase 3B.
- The new store has no file yet. S1 measured the old store on 2026-12-12: recall@20 **99.29%** on 141 retrieval questions (S0 baseline 31.21%). S2 re-embedded the 49 old records on a snapshot: `S0-SEM-038` closed 1→0, and the 222-record BGE index finds **100% @20** on the store-word set. Its 40 no-shared-word paraphrases show the keyword-first cost: BGE vector 77.5% @20 against 35% fused. S3 built the conditional rule: BGE **99.29/100 store and 37.5/70 paraphrase**, adopted for BGE; hash **0/2.5**, so the live hash default stays safe. S3 wrote all 222 BGE vectors to the live store; the live BGE path verifies **141/141 @20**, `S0-SEM-038` rank 1, before DB `4756dcb5…`/WAL `47e12a5c…`, after DB `304bcb16…`/WAL absent. PRF expansion is rejected (35/77.5 against 42.5/77.5); the reranker is rejected for good. The baseline is [[S0 Baseline 2026-12-12]]; the S1 result is [[S1 Fusion and Embedder 2026-12-12]]; the S2 result is [[S2 Paraphrase and Reranker 2026-12-12]]; the S3 result is [[S3 Conditional Fusion, Live 49 and Expansion 2026-12-12]].
- The repo is local only. A public GitHub repo and a licence need mrbubba's yes.

## The rule for the next gate

A gate opens only when the Auditor and the Verifier both pass, the Breaker reports nothing open, and the Doc Audit says the vault is current. A change with no vault note does not pass.
