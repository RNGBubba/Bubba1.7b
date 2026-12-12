---
title: 2026-12-12 S2 Paraphrase and Reranker
tags: [log, memory, s2, paraphrase, reranker]
status: done
updated: 2026-12-12
path: data/eval/memory
---

> **S3 follow-up:** conditional fusion is built and measured; adopted for BGE (37.5/70), not for hash (0/2.5). The live store has all 222 BGE vectors and verifies 141/141 @20; the hash path still has the 49 old rows. Expansion is rejected; the reranker is confirmed out for good. See [[2026-12-12 S3 Conditional Fusion and Live 49]].

S2 re-embedded the 49 old records on a snapshot and closed `S0-SEM-038` **1→0**. It added 40 no-shared-word paraphrase questions; on those, the BGE vector channel finds **77.5% at 20** and the keyword-first fused path **35%**. The cross-encoder over the fused top 20 is rejected: about 1 s per query at batch 1 (about 2 s at the first batch-20 setting), and it lowers paraphrase recall@5 and MRR. `--validate` now opens one snapshot. The measured note is [[S2 Paraphrase and Reranker 2026-12-12]].

## What changed

- `bubba/evaluation/memory_s2.py`: the 222-record BGE index, the 49 old-only scope, the paraphrase screen, explicit lexical/vector channel metrics, the cross-encoder, top-20 survival, the S1 comparison and the ship/no-ship decision.
- `bubba/evaluation/memory_eval.py`: `load_question_file`, `snapshot_connection`, `evaluate_connection`; `main` validates and runs on one snapshot. Channel MRR and vector strict were added.
- `scripts/eval_memory_s2.py`: the S2 command line. Every cache and temp path is assigned to `E:` before FastEmbed imports.
- `data/eval/memory/questions_paraphrase.jsonl`: 40 questions, 40 distinct old-only targets (38 semantic, 2 episodic), no shared content word or 4-gram with the target, no record identifier.
- `data/eval/memory/results_s2.json`: both sets, the channel split, the survivals, the reranker and the env maps.
- `tests/test_memory_s2.py`: 8 tests after S3 (7 at the S2 close). `tests/test_memory_eval.py` has the one-snapshot regression, the channel metrics and the MRR@20 test; the fusion tests cover the conditional merge.
- Updated [[S1 Fusion and Embedder 2026-12-12]], [[S0 Baseline 2026-12-12]], [[30 Memory]], [[Retrieval]], [[Gates]], [[60 Testing]], [[90 Log]], the root `README.md` and `data/eval/memory/README.md`.

## The 49

All 49 old-only records had text. They were embedded in memory with `bge-small-en-v1.5`; no vector was written to the live store.

- `S0-SEM-038`: rank 1 fused, rank 1 vector; failure closed 1→0.
- 222 records indexed; `old_only_reembedded: 49`; `without_text: 0`.
- Store-word 141: safe BGE 222 **99.29% @5, 100% @20, 97.87% strict, 0.8853 MRR, 0 failed**, against S1's 97.16/99.29/97.16/0.8365/1 with 173 records.
- The 3 strict misses that remain are `S0-MH-001`, `S0-MH-004`, `S0-MH-008` (graph joins, S5).
- S3 wrote all 222 BGE vectors into the live store and verified 141/141 @20 (`S0-SEM-038` rank 1). The 49 still have no active **hash** vector; the live default is still hash.

## The two sets

The store-word set and the paraphrase set are separate; no number is averaged across them.

| Set | Arm | Recall@5 | Recall@20 | MRR@20 | Mean ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| Store-word (141) | Safe hash | 97.16% | 99.29% | 0.8154 | 4.081 | 4.756 |
| Store-word (141) | Safe BGE 173 | 97.16% | 99.29% | 0.8365 | 13.913 | 30.434 |
| Store-word (141) | Safe BGE 222 | 99.29% | 100.00% | 0.8853 | 17.388 | 42.801 |
| Store-word (141) | BGE 222 + reranker | 100.00% | 100.00% | 0.9230 | 1039.128 | 1706.118 |
| Paraphrase (40) | Keyword only | 0.00% | 15.00% | 0.0120 | — | — |
| Paraphrase (40) | Vector only, hash | 0.00% | 0.00% | 0.0000 | — | — |
| Paraphrase (40) | Vector only, BGE 222 | 42.50% | 77.50% | 0.3343 | — | — |
| Paraphrase (40) | Fused safe, hash | 0.00% | 15.00% | 0.0104 | 4.916 | 6.885 |
| Paraphrase (40) | Fused safe, BGE 222 | 27.50% | 35.00% | 0.2363 | 10.004 | 12.737 |
| Paraphrase (40) | BGE 222 + reranker | 20.00% | 35.00% | 0.1692 | 989.704 | 1539.179 |

The paraphrase set is the honest test of meaning search. The BGE vector channel finds 31/40 at 20; the keyword-first fused path finds 14/40. It protects 625 lexical-only slots across the 40 questions and pushes out 17 of the 31 vector hits. The keyword-only rule itself passes (0 lost); the broader lexical-hit survival is 37/40 because 3 dual hits (`P2-023`, `P2-025`, `P2-028`) are not protected. The real embedder earns its time; the fusion rule is the bottleneck on this set.

S1 never measured these 40 questions. The `not_worse_than_s1` gate applies to the store-word set only; the paraphrase comparison is against the S2 fused BGE arm.

## The reranker

`Xenova/ms-marco-MiniLM-L-6-v2` on FastEmbed/ONNX, no torch, Apache-2.0, 91,753,946 bytes, loaded in 0.25 s. It reorders the fused top 20 and drops no id. The longest document in the Review probe was 2,675 words; the 512-token model truncates it. A chunked reranker is a later experiment. The recorded run uses batch 1; batch 20 was the first run and inflated the latency.

- Store-word: recall@5 **+0.71 points** (99.29→100), MRR **+0.0377** (0.8853→0.9230), recall@20 and strict unchanged, 0 failures.
- Paraphrase: recall@5 **−7.5 points** (27.5→20), MRR **−0.0671** (0.2363→0.1692), recall@20 and strict unchanged, 26 failures.
- Latency: 1039.128 ms mean / 1706.118 ms p95 on store-word; 989.704 / 1539.179 on paraphrase. Limits: 170 / 250. It fails by about 6× and 7×. The first batch-20 run measured 2171/3380 ms; batch 1 is the recorded run.
- Peak memory: about 5.1 GB working set in the batch-1 run (Windows `tasklist`); the first batch-20 run peaked at 6.3 GB.
- It cannot recover the 17 vector hits the fusion dropped; they are not in its input.

**Decision: do not ship. Confirmed out for good in S3; do not rerun.** The store gain is real but not portable; the paraphrase rank regression and the latency are disqualifying. The code and cache stay for a later trial; the production path does not call it.

## `--validate`

`main` validates and runs on one `snapshot_connection`; the output carries `question_set`, `source` and `fusion`. `test_validate_and_run_share_one_snapshot` counts one `snapshot_store` call and checks 150 questions, `fusion=safe` and the one hash failure. **19 eval/fusion tests pass.**

## Tests

- **23 eval/fusion** after S3 (15 S0, 5 fusion, 2 conditional, 1 MRR); 19 at the S2 close; 1.28 s.
- **8 S2** after S3 (7 at the close); 56.18 s, S1 venv.
- **5 S3**; 0.46 s, S0 venv.
- 4 S1, 43.22 s, S1 venv.
- The S2-close mixed session was 30 (19 eval/fusion + 4 S1 + 7 S2), 103.71 s. With S3 the pieces are 23 + 4 + 8 = 35; the mixed session was not rerun.
- Current scoped memory suite (6 files, no S1/S2/S3/rows): **71 passed** in 38.98 s. The older 80 count came from a previous pass.
- 14 graph, 10.21 s.
- 2 path guard, 0.32 s, `E:/BubbaAI/.venv`.
- Full suite not rerun; no new full-suite count is claimed. The last carried run was 1,121 passed, 6 failed, 20 skipped, 6 errors in 424 s; every failure/error is outside the memory pass.

## Review fixes

The Review agent read the pass before the Doc Audit. Each finding is fixed or listed open:

- **HIGH, reranker fairness.** The first run used a 20-document batch; the Review probe showed batch 1 is 357.7 ms with the same order, and one record is 2,675 words against a 512-token model. `CrossEncoderReranker` now uses batch 1; the full pass was rerun. The recorded reranker is 1039.128/1706.118 ms on store-word and 989.704/1539.179 on paraphrase, still over the 170/250 limits; the no-ship stands. The first batch-20 numbers (2171/3380 ms, 6.3 GB) are kept only as history. The truncation is stated.
- **HIGH, S1 paraphrase gate.** S1 never measured the 40 paraphrases; `not_worse_than_s1` is a store-word check. The note, this log, the READMEs and the final reply say so.
- **HIGH, headline test gap.** Added `test_paraphrase_split_is_pinned_on_the_real_222_index`. It pins 27.5/35/0.2363, lexical 15%, vector 77.5%/0.3343, the 42.5-point gap and the 3 dual IDs. The S2 suite was 7 at the close; S3 added the conditional split, so it is 8 now.
- **MEDIUM, duplicated aggregation.** `run_reranked` still duplicates the `run_questions` summarizer; listed open, not refactored in this pass.
- **LOW, doc precision.** Removed the false "index is larger" cause for the S2-vs-S1 latency (the 173 arm was slower than the 222 arm in the same run). Temporary scripts and logs were deleted. The `top_20_ids_kept` fields are informational after the set-equality guard; listed open.

## Doc audit

Done after the Review fixes and the batch-1 rerun. Every created or edited file was opened and checked against `data/eval/memory/results_s2.json` and the final test output.

The numbers in the vault and READMEs are the recorded S2 run: 49 old-only, 49 with text, 222 indexed, `S0-SEM-038` rank 1 fused and vector, failure 1→0; store-word 99.29% @5, 100% @20, 97.87% strict, 0.8853 MRR, 17.388/42.801 ms; BGE 173 97.16/99.29/0.8365, 13.913/30.434; hash 97.16/99.29/0.8154, 4.081/4.756; reranker 1039.128/1706.118 ms; paraphrase lexical 0/15/0.012, vector hash 0/0/0, BGE vector 42.5/77.5/0.3343, fused hash 0/15/0.0104, fused BGE 27.5/35/0.2363, reranker 20/35/0.1692, 989.704/1539.179 ms; 19 eval/fusion, 7 S2, 4 S1, 30 mixed memory, 80 scoped memory, 14 graph, 2 path guard. Current S3 counts: 23 eval/fusion, 8 S2, 4 S1, 5 S3, 71 scoped. The result's embedder env is `E:\\bubbaaiv2-cache\\fastembed`; the reranker env is `E:\\bubbaaiv2-cache\\rerank\\...`; `batch_size` is 1. The S2 snapshot source hashes were unchanged; S3 then wrote the live BGE store (new hashes in the S3 log).

Created:

- `bubba/evaluation/memory_s2.py`
- `scripts/eval_memory_s2.py`
- `data/eval/memory/questions_paraphrase.jsonl`
- `data/eval/memory/results_s2.json`
- `tests/test_memory_s2.py`
- [[S2 Paraphrase and Reranker 2026-12-12]]
- this note

Edited:

- `bubba/evaluation/memory_eval.py` (one snapshot, channel MRR/vector strict)
- `tests/test_memory_eval.py` (one-snapshot test, channel assertions)
- `README.md` (memory/test-count hunks only; foreign hunks left unstaged)
- `data/eval/memory/README.md`
- [[S1 Fusion and Embedder 2026-12-12]], [[S0 Baseline 2026-12-12]]
- [[30 Memory]], [[Retrieval]], [[Gates]], [[60 Testing]], [[90 Log]]

Deleted after the run: the temporary scripts and logs under `E:/BubbaAIv2-cache/tmp` (`s2_*.py`, `s2_run*.log`, `s2_targets.json`, `dump_s2.py`, `check_paraphrase.py`), the leftover `E:/BubbaAIv2-tmp/s0-20261212T084530Z-42775b13` snapshot, and `.cache/pytest-tmp`. No store data was in the temp files except the 49 target texts, which were deleted.

Not run: the full project suite in this pass. A concurrent full-suite run recorded **1,108 passed, 4 failed, 21 skipped**; two of the four were `test_run_questions_aggregates_exactly` and `test_validate_and_run_share_one_snapshot` in an intermediate state. Both pass now in the focused **19-test** eval/fusion suite and the **30-test** mixed memory session (103.71 s). The full suite was not rerun after the fix; no new full-suite count is claimed. A broad `pytest -k memory` in the S0 venv collects unrelated torch modules and stops; the scoped 80-test command is the honest one.

No store write, no training run, no push. The old PyTorch BGE cache is untouched. The other owners' files were not edited; the shared `README.md` carries only the memory/test-count hunks.

## What broke or stays limited

- The 49 re-embed was a snapshot measurement in S2; S3 wrote all 222 BGE vectors to the live store and verified 141/141 @20. The hash path still has the 49.
- Keyword-first loses 17/31 BGE vector hits on the paraphrase set. S3 built the conditional rule: BGE 37.5/70 adopted; hash 0/2.5 not adopted.
- 3 dual lexical hits are not protected; the broader lexical survival is 37/40. On 31 weak paraphrases 71 keyword top-20 hits fall below the vector-led top 20; all stay in the union.
- The reranker is rejected on rank and latency, confirmed out for good.
- 26/40 paraphrases still miss with fused BGE; the vector-only arm misses 9. S3 measured expansion: 35/77.5/0.3174, worse than 42.5/77.5/0.3343, at 3.3× the time. A larger embedder is not on disk.
- The BGE 222 fused latency is 17.39/42.80 ms in this run, slower than S1's 11.70/15.84 because the machine was under load. The 173 arm was slower than the 222 arm in the same run, so index size is not the explanation. It is still under 170/250 without the reranker.
- No store write, no training run, no push. The old PyTorch BGE cache is untouched.

## Open

- mrbubba: switch the live embedder to BGE and use conditional there? BGE is 141/141 @20; the hash path still has the 49.
- mrbubba: accept the keyword top-20 union trade-off on weak paraphrases (71 hits fall outside the top 20 but stay in the union)?
- Graph channel (S5) for the 3 multi-hop strict misses.
- Chunked reranker over the vector-only top 20 is a later experiment; not built.
- `run_reranked` duplicates the `run_questions` aggregation; a shared summarizer is open. `top_20_ids_kept`/`dropped` are informational after the set-equality guard.
