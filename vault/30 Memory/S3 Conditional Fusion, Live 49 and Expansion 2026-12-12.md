---
title: S3 Conditional Fusion, Live 49 and Expansion
tags: [memory, evaluation, retrieval, fusion, live-store, s3]
status: done
updated: 2026-12-12
---

# S3 Conditional Fusion, Live 49 and Expansion

> **Current state, 2026-12-12:** S4 moved the working 222-record store from the old tree to `E:/BubbaAIv2/store/`, made BGE the live embedder, and adopted **vector-first**, not conditional. The S3 live write below is historical and names the old tree; the current store, write/forget rules and capacity are in [[S4 Live Writable Store 2026-12-12]]. The S3 conditional table and the expansion/reranker noes still stand.

S2 is accepted. S3 asks four questions: does a conditional merge beat the safe rule, can the 49 old records be persisted into the live store, does query expansion beat the 77.5% BGE vector arm, and is the reranker closed for good. The answers are: **yes for BGE, only with a trade-off**; **yes, as a 222-row BGE namespace**; **no for expansion**; and **yes, the reranker is out**.

The accepted safe rule is still the default. The conditional rule is a flag; it is adopted for the BGE path, not for the live hash path. The reason is measured: the hash conditional lowers paraphrase R@20 from 15% to 2.5%.

## 1. The conditional rule

The rule runs both channels. Confidence is not a BM25 threshold: the store and paraphrase top scores overlap, so a score cut would not separate them. Confidence is the **top keyword hit's coverage of the query's content words**. The threshold is **1/6 (0.166667)**, the lowest coverage on the 141 store-word questions. Every store-word question is confident at that value; 9 of the 40 paraphrases are confident and 31 are weak.

- **Confident:** keep the safe top 20, then append every vector top-20 hit that is not already there.
- **Weak:** put the vector top 20 first, then the keyword and safe hits.
- The returned list is the union, up to 40. No vector top-20 hit is dropped. The first 20 is the ranked top-k.

`Retriever.search(..., fusion="conditional")` is the flag. `safe` remains the default. The confidence helper is `Retriever.conditional_confidence`.

## 2. Both sets, all measured arms

BGE is the 222-record in-memory index on the live store's 222 active records. Hash is the store's active 173 hash rows; the 49 old rows still have no active hash vector. Reranker numbers are the S2 fair batch-1 run; it is not part of the conditional rule.

| Arm | Store R@5 | Store R@20 | Store MRR | Paraphrase R@5 | Paraphrase R@20 | Paraphrase MRR |
|---|---:|---:|---:|---:|---:|---:|
| Keyword only | 97.87% | 99.29% | 0.8571 | 0.00% | 15.00% | 0.0120 |
| Vector only, hash | 12.06% | 12.06% | 0.1170 | 0.00% | 0.00% | 0.0000 |
| Vector only, BGE 222 | 97.16% | 100.00% | 0.8731 | 42.50% | 77.50% | 0.3343 |
| Fused safe, hash | 97.16% | 99.29% | 0.8154 | 0.00% | 15.00% | 0.0104 |
| **Conditional, hash** | **97.16%** | **99.29%** | **0.8154** | **0.00%** | **2.50%** | **0.0023** |
| Fused safe, BGE 222 | 99.29% | 100.00% | 0.8853 | 27.50% | 35.00% | 0.2363 |
| **Conditional, BGE 222** | **99.29%** | **100.00%** | **0.8853** | **37.50%** | **70.00%** | **0.3140** |
| BGE 222 + reranker | 100.00% | 100.00% | 0.9230 | 20.00% | 35.00% | 0.1692 |

Store strict@20: hash safe/conditional 97.16%; BGE safe/conditional 97.87%; reranker 97.87%. Paraphrase strict@20: BGE safe 35%, BGE conditional 70%, reranker 35%.

Latency in the final S3 run (machine under load): BGE conditional 22.78/54.92 ms store and 21.12/51.00 ms paraphrase; BGE safe 20.97/49.05 and 17.48/42.82. Hash conditional 4.83/5.97 store and 4.97/6.49 paraphrase. All are under the 170/250 ms limits without the reranker. The earlier conditional run measured 10.91/13.76 and 11.81/14.38; the load explains the difference, not the rule.

**Adoption:** the BGE conditional meets both gates: store stays at **99.29/100** and paraphrase R@20 goes from 35% to **70%**. It is adopted for the BGE path. The live hash path stays safe because the hash conditional is worse (2.50% against 15.00%). Switching the live embedder to BGE is the remaining decision.

**Trade-off:** the conditional weak branch puts the vector list first, so the top-20 keyword-only rule fails on paraphrases: 71 keyword-only hits are outside the top 20. They are still in the 40-item union (`keyword_union` passes; `vector_union` passes). On the store set the keyword-only rule passes, 0 lost. If the top-20 rule must hold on every paraphrase, this rule does not meet it; that is recorded, not hidden.

## 3. The live 49 write

The live store had **173 active hashing-1024-v3 vectors**, **49 retired hashing-1024 vectors**, and **no BGE vectors**. Writing only the 49 would leave a 49-row BGE index that cannot answer 141/141. I wrote **all 222** BGE vectors so the BGE namespace is coherent; the 49 are included and are the reason for the write. The 49 still have no active
**hash** vector; at S3 close the live app's default embedder was still hash.

Backup first, into the next rotating slot (slot-1; the five slots were full, so the oldest rotated out):

- `E:/BubbaAIv2-backups/slot-1`: **296 files, 0.01 GB**, manifest commit `c9ae943`.
- `bubba-main.bundle`: verified, `refs/heads/main` = `c9ae943`.
- The bundle is the HEAD at backup time. Another owner moved the tree to `b1c073a` by the close; the final S3 commit is later and is not in that bundle. The slot-1 workspace copy carries the uncommitted S3 files. See `verification.json`.
- `release-clean.bundle`: verified, `refs/heads/release-clean` = `49ca8b6` (the backup script's own branch; the main bundle is the current one).
- Store backup: `E:/BubbaAIv2-backups/slot-1/live-store/20261212-041455`; integrity `ok`; 222 `memory_record` and 222 `vector_entry` rows; no WAL left beside it; raw archive 1,105,920 bytes.
- `verification.json` records the commit, both bundles, the store target and the source hashes.

The write:

- Before: DB `4756dcb5f13d38ca717534fcf1d15924aff539fdaba95239bcf30ec271644d1f`; WAL `47e12a5c65c6c32e120e6755c8e654b3cd0b3f84f6abff47f52adfa87a468137`.
- After: DB `304bcb169daa33ab845e29ee2b1edbb57c19f502899d457d6ef9be7ce2c1e4a9`; WAL absent (checkpointed on close).
- BGE shard: `E:/BubbaAI/store/vectors/bge-small-en-v1.5/vectors.f32`, **340,992 bytes**, 222 rows, 384 dimensions. The model cache stayed on E:.
- BGE missing after: **0**; hash missing old: **49**.

Live BGE verification on a fresh snapshot, same 141 questions:

| R@5 | R@20 | strict@20 | MRR | failed@20 |
|---:|---:|---:|---:|---:|
| **99.29%** | **100.00%** | **97.87%** | **0.8853** | **0** |

`S0-SEM-038` is **rank 1** in the fused list and **rank 1** in the vector list. The 49 old records all had text. The live store's hash path still has the one failure; the BGE path closes it. The live default is unchanged; no code path selects BGE yet.

## 4. Query expansion

No larger embedder is on disk: the old cache has only `bge-small-en-v1.5`, and F: has no embedding model. I did not download one. The final S3 run's card reported **187 MB used of 12 GB** (`results_s3.json.gpu`); no serving model was loaded by this run, and I did not load a second model. The expansion arm is **pseudo-relevance feedback (PRF)**, not an LLM rewrite:

- First pass: BGE vector top 20.
- Variant 1 adds the two most frequent content terms from the top 3 vector hits.
- Variant 2 adds three more from the top 5.
- The original and both variants are merged by best rank; no labels are used.

| Paraphrase arm | R@5 | R@20 | MRR | Wall mean | Wall p95 | GPU allocation |
|---|---:|---:|---:|---:|---:|---:|
| Vector only (baseline) | 42.50% | 77.50% | 0.3343 | 10.64 ms | 26.32 ms | 0 MB (CPU) |
| PRF expansion (3 queries) | 35.00% | 77.50% | 0.3174 | 35.20 ms | 70.99 ms | 0 MB (CPU) |

**Expansion does not pay.** It keeps recall@20 but loses 7.5 points at 5, loses MRR, and takes 3.3× the mean time. It is not adopted. Neither arm allocates CUDA memory; BGE runs on CPU ONNX. The card's 187 MB is other use, not either arm.

## 5. Reranker: confirmed out

The S2 reranker is **not shipped**. The fair batch-1 numbers: store R@5 +0.71 points and MRR +0.0377; paraphrase R@5 −7.5 points and MRR −0.0671; mean 1039/1706 ms store and 990/1539 ms paraphrase against 170/250; 5.1 GB peak; 512-token window truncating a 2,675-word record. **Do not rerun this test.** The code and cache stay for a future chunked experiment; the production path does not call it.

## 6. Tests

- `tests/test_memory_eval.py` + `tests/test_memory_fusion.py`: **23 passed** (15 S0/eval, 5 fusion, 2 conditional, 1 MRR) in 1.28 s. The new tests cover the 1/6 confidence boundary, the conditional merge, and MRR@20 not counting rank 21–40.
- `tests/test_memory_s2.py`: **8 passed** in 56.18 s, S1 venv; the conditional test pins 99.29/100 and 37.5/70/0.314 plus 141/0 and 9/31 on the real 222 index.
- `tests/test_memory_s3.py`: **5 passed** in 0.46 s; persistence rows/shard, expansion no-op, expansion lift, adoption thresholds, strict@5 vs strict@20.
- `tests/test_memory_s1.py`: **4 passed** in 43.22 s, S1 venv.
- At S3 close the scoped memory suite without S1/S2/S3/rows was **71 passed** in 38.98 s (6 files); the 23 eval/fusion tests were current then. S4 later made it **80 passed** (7 files, 24 eval/fusion + 7 writable); this S3 line is historical.
- Graph suite **14 passed** in 10.49 s; site path guard **2 passed** in 0.32 s after the live script stopped hard-coding its cache drive.
- The full suite was not rerun.

The full carried suite still has the other owners' changes. The two memory-eval failures in the old full-run line were intermediate; the focused and mixed memory suites pass. No new full-suite count is claimed.

## 7. Decisions for mrbubba

1. **Switch the live embedder to BGE and make conditional the default?** The BGE live store is now 222 rows and scores 141/141 @20; the conditional BGE adds the paraphrase gain. The hash default remains safe and still has one failure. This is the main remaining switch.
2. **Accept the keyword-only top-20 trade-off?** Conditional BGE loses 71 keyword-only top-20 hits on paraphrases (all remain in the union). The store keyword-only rule passes.
3. **Leave expansion and the reranker off.** Both are measured noes.

## 8. Files and commands

- `bubba/cognition/memory/retrieval.py` — conditional flag, confidence coverage, union merge.
- `bubba/evaluation/memory_s3.py` — S3 evaluator, expansion, persistence helper.
- `scripts/eval_memory_s3.py` — S3 command line, caches on E:.
- `scripts/reembed_live_bge.py` — guarded live write and verification.
- `tests/test_memory_s3.py` — 5 tests.
- `data/eval/memory/results_s3.json` — final S3 table and expansion.
- `data/eval/memory/results_s3_live.json` — live before/after hashes and verification.
- Edited: `bubba/evaluation/memory_eval.py` (MRR@20), `bubba/evaluation/memory_s2.py` (shared stopwords), `tests/test_memory_eval.py` (MRR regression), `tests/test_memory_fusion.py` (confidence boundary), `tests/test_memory_s2.py` (141/0 and 9/31), `README.md`, `data/eval/memory/README.md`, [[S1 Fusion and Embedder 2026-12-12]], [[S2 Paraphrase and Reranker 2026-12-12]], [[30 Memory]], [[Retrieval]], [[Gates]], [[60 Testing]], [[90 Log]], and the S1/S2 logs.
- [[S2 Paraphrase and Reranker 2026-12-12]] — the accepted S2 baseline and reranker numbers.
- [[S1 Fusion and Embedder 2026-12-12]] — the safe rule and the three-number decision.
- [[2026-12-12 S3 Conditional Fusion and Live 49]] — the run log.

Commands: `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/eval_memory_s3.py`; `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/reembed_live_bge.py --apply --backup <verified store backup>`.

## 9. Review

The Review agent read the pass before the Doc Audit. These findings are fixed:

- **GPU evidence.** The final `results_s3.json` says 187/187 MB, not 7.4 GB. The note and log now say 187 MB, and the arm VRAM is labelled as CPU allocation (0 MB), not a card-wide measurement.
- **Wrong confidence comment.** `bubba/cognition/memory/retrieval.py` said 33 weak; it is 31. Fixed.
- **Weak live gate.** `scripts/reembed_live_bge.py` now fails on any of: R@5 0.9929, R@20 1.0, strict 0.9787, MRR 0.8853, 0 failures, BGE missing 0, 222 vector rows, 49 hash missing, `S0-SEM-038` rank 1. A commit failure rolls back the DB transaction and removes the just-written shard. The verified backup is the manual DB recovery; automatic DB restore is not built.
- **Tests.** Added the 1/6 `conditional_confidence` boundary, the real 141/0 and 9/31 split, the adoption threshold edges, a real expansion lift (baseline miss, variant finds the gold), and an E:-local test temp. Renamed the MRR test. The S3 suite is 5; eval/fusion is 23.
- **S1 docs and files.** S1 now has a live-BGE follow-up; the S3 file list includes the edited files; the backup bundle's `c9ae943` is explained as the pre-commit HEAD.

Open at S3 close: the live default was still hash (`S0-SEM-038` missed there); DB restore after a failed verification is manual; `_ranked_lists` repeats the `run_questions` aggregation. S4 made BGE live and moved the store to v2; the hash-miss and default are closed there.

## 10. Doc audit

Done after the Review fixes. Every edited file was checked against `results_s3.json`, `results_s3_live.json`, the backup `verification.json` and the test output. The final numbers match: 187 MB card, 141/0 and 9/31 confidence, 23 eval/fusion, 8 S2, 4 S1, 5 S3, 71 scoped, 14 graph, 2 path; live DB `304bcb16…`/WAL absent and 141/141 @20. The live default hash and the manual DB restore are stated as open, not hidden.
