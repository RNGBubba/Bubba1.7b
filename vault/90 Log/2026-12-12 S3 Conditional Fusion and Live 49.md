---
title: 2026-12-12 S3 Conditional Fusion and Live 49
tags: [log, memory, s3, evaluator, live-store]
status: done
updated: 2026-12-12
---

# 2026-12-12 S3 Conditional Fusion and Live 49

S2 was accepted. This pass built the conditional rule behind a flag, persisted the BGE vectors into the live store, ran one expansion comparison, and closed the reranker.

## Commands

- `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/eval_memory_s3.py`
- `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/reembed_live_bge.py --dry-run`
- `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/reembed_live_bge.py --apply --backup E:/BubbaAIv2-backups/slot-1/live-store/20261212-041455`
- `.venv/Scripts/python.exe -m pytest tests/test_memory_eval.py tests/test_memory_fusion.py --basetemp=E:/BubbaAIv2/.cache/pytest-tmp -q` — **23 passed**
- `E:/BubbaAIv2-s1-venv/Scripts/python.exe -m pytest tests/test_memory_s2.py --basetemp=E:/BubbaAIv2/.cache/pytest-s2 -q` — **8 passed**
- `.venv/Scripts/python.exe -m pytest tests/test_memory_s3.py --basetemp=E:/BubbaAIv2/.cache/pytest-s3 -q` — **5 passed**
- `.venv/Scripts/python.exe -m pytest tests/test_memory_durability.py tests/test_memory_eval.py tests/test_memory_fusion.py tests/test_memory_index.py tests/test_memory_integrity.py tests/test_memory_lows.py --basetemp=E:/BubbaAIv2/.cache/pytest-scoped -q` — **71 passed**
- `.venv/Scripts/python.exe -m pytest tests/test_graphrag.py --basetemp=E:/BubbaAIv2/.cache/pytest-graph -q` — **14 passed**
- `E:/BubbaAI/.venv/Scripts/python.exe -m pytest TrainWebsite/tests/test_paths_guard.py -q` — **2 passed** after the live script stopped hard-coding its cache drive

## Conditional result

Confidence is the top keyword hit's coverage of the query's content words; the threshold is 1/6, the lowest store-word coverage. Store: 141 confident, 0 weak. Paraphrase: 9 confident, 31 weak. The confident branch keeps the safe top 20 and appends the vector top-20 hits; the weak branch puts the vector top 20 first; both return the union.

| Arm | Store R@5/R@20/MRR | Paraphrase R@5/R@20/MRR |
|---|---|---|
| Fused safe, BGE 222 | 99.29 / 100.00 / 0.8853 | 27.50 / 35.00 / 0.2363 |
| Conditional, BGE 222 | 99.29 / 100.00 / 0.8853 | 37.50 / 70.00 / 0.3140 |
| Fused safe, hash | 97.16 / 99.29 / 0.8154 | 0.00 / 15.00 / 0.0104 |
| Conditional, hash | 97.16 / 99.29 / 0.8154 | 0.00 / 2.50 / 0.0023 |

The BGE conditional meets both gates; it is adopted for the BGE path. The hash conditional is worse on paraphrases; the live hash default stays safe. Keyword-only top 20: store 0 lost; paraphrase 71 lost, but keyword union and vector union both lose 0; the hit stays in the returned union. Store latency 22.78/54.92 ms; paraphrase 21.12/51.00 ms in this run. All under 170/250.

## Backup and live write

- Workspace slot-1: 296 files, 0.01 GB, manifest `c9ae943`; main bundle `c9ae943`, release-clean bundle `49ca8b6`; both verified. The bundle is the HEAD at backup time; another owner moved HEAD to `b1c073a` by the close, and the final S3 commit is later. The slot copy carries the S3 files.
- Store backup: `E:/BubbaAIv2-backups/slot-1/live-store/20261212-041455`; integrity `ok`; 222 records and 222 vector rows; raw archive 1,105,920 bytes; no WAL.
- Before: DB `4756dcb5f13d38ca717534fcf1d15924aff539fdaba95239bcf30ec271644d1f`; WAL `47e12a5c65c6c32e120e6755c8e654b3cd0b3f84f6abff47f52adfa87a468137`.
- After: DB `304bcb169daa33ab845e29ee2b1edbb57c19f502899d457d6ef9be7ce2c1e4a9`; WAL absent.
- Wrote 222 BGE rows, 340,992 bytes; BGE missing 0; hash missing old 49.
- Live BGE verification: 140/141 @5 (**99.29%**), 141/141 @20 (**100%**), strict 138/141 (**97.87%**), MRR 0.8853, 0 failures; `S0-SEM-038` rank 1 fused and vector.
- The live app's default embedder is still hash; switching it to BGE is a decision.

## Expansion

- Baseline vector: 42.5 / 77.5 / 0.3343; mean 10.64 ms, p95 26.32 ms.
- PRF expansion: 35.0 / 77.5 / 0.3174; mean 35.20 ms, p95 70.99 ms.
- GPU allocation 0 MB by either arm; BGE is CPU ONNX. The card reported **187 MB** used in the final run (not this process), not 7.4 GB. No larger embedder on disk; no model downloaded or loaded.

Expansion does not pay. It is not adopted.

## Reranker

Confirmed out for good; the fair batch-1 numbers are 1039/1706 ms store and 990/1539 ms paraphrase, 5.1 GB peak, store +0.71 R@5/+0.0377 MRR, paraphrase −7.5 R@5/−0.0671 MRR, with a 512-token window. Do not rerun.

## Review and Doc Audit

The Review agent read the pass before the Doc Audit. It found and I fixed: the GPU evidence was 187 MB, not 7.4 GB; `retrieval.py` said 33 weak instead of 31; the live script only gated recall@20 and `S0-SEM-038` (it now gates R@5 0.9929, R@20 1.0, strict 0.9787, MRR 0.8853, 0 failures, BGE missing 0, 222 rows, hash missing 49, semantic rank 1); and the tests did not pin the 1/6 boundary, the 141/0 and 9/31 split, the adoption edges, or an expansion that actually changes the ranking. Those tests now exist (23 eval/fusion, 5 S3). The S1 docs got a follow-up line; the backup and file list are updated. Open: the live app still defaults to hash, DB restore after a failed verification is manual from the verified backup, and `_ranked_lists` still duplicates the `run_questions` aggregation.

The Doc Audit checked the edited files against `results_s3.json`, `results_s3_live.json`, the backup verification and the test output: 187 MB, 141/0 and 9/31, 23 eval/fusion, 8 S2, 4 S1, 5 S3, 71 scoped, 14 graph, 2 path; hashes and the 141/141 live result match. The live hashes and the backup target above are the recorded values.
