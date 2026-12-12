---
title: S2 Paraphrase and Reranker 2026-12-12
tags: [memory, s2, paraphrase, reranker, measured]
status: done
updated: 2026-12-12
path: data/eval/memory
---

> **Current pin (2026-12-12):** the S2 benchmark now pins to `E:/BubbaAIv2/store/memory.sqlite3`, schema **4**, **228 total rows / 224 active** (three superseded, one tombstone), **227 BGE rows** and one procedure. The active records without the current **`hashing-1024-v3`** vector are **51**; this is the old-only benchmark set, not a BGE-coverage claim. The in-memory BGE index covers all **224** active records. The pin snapshot is `d39974472541a703f038b9942fcbc76636d236d5de88a97e3eb06e948a735bdf`. The old-only query now filters `status IN ('active','disputed')`, so it no longer counts three superseded S8 correction rows. The 222/49 figures below are the historical S2/S4 measurements, not the current pin. Repinned and rerun **8 passed in 60.68 s** on 2026-12-12; no retrieval assertion was loosened.

> **S4 current state (2026-12-12):** the working 222-record BGE store moved to `E:/BubbaAIv2/store/`; BGE is the live embedder. The live rule is **vector-first**, not conditional: store R@20 tied at 100%, paraphrase R@20 rose from 70% to 77.5%. The hash path still has the 49 old rows without an active vector. Expansion is rejected; the reranker is out for good. See [[S4 Live Writable Store 2026-12-12]] and [[S3 Conditional Fusion, Live 49 and Expansion 2026-12-12]].

S2 did four jobs on the same store snapshot. It re-embedded all 49 old records with the real BGE model on a copy, and the one S1 failure closed **1→0**. It wrote 40 no-shared-word paraphrase questions and measured the channels separately. It measured a cross-encoder over the fused top 20 and **rejected it**: it is about 1 s per query at batch 1 (about 2 s at the first batch-20 setting) and it lowers paraphrase recall@5 and MRR. It fixed `--validate` to open one snapshot.

The important result is not the reranker. On the 40 paraphrases, the BGE vector channel alone finds **31/40 at 20 (77.5%)**, but the keyword-first fused path finds **14/40 (35%)**. The rule protects 625 lexical-only slots across the 40 questions and pushes out 17 of the 31 vector hits. The store-word set does not show this because its questions use the store's own words: there lexical search is 99.29% at 20 and the fusion is harmless. The two sets are reported separately and are never averaged.

**Current repin, 2026-12-12:** on the 224-record BGE index, the paraphrase fused BGE arm is **R@5 27.5%, R@20 37.5%, MRR 0.2386**, and the vector channel is **77.5% @20 / 0.3326 MRR**. The keyword-only rule still loses 0; the broader lexical-hit rule still loses the same 3 dual hits. The conditional arm is **99.29/100/0.8889 store** and **37.5/70/0.3123 paraphrase**. The earlier 222/49 values are historical.

## The run

- Date: 2026-12-12.
- Command: `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/eval_memory_s2.py`.
- Snapshot SHA-256: `b64c754186ab3484a413f2cd28454fbd76e0e808ac794bfd64d74b7064b5d7e3`. It is the same snapshot as S0 and S1.
- Source database SHA-256: `4756dcb5f13d38ca717534fcf1d15924aff539fdaba95239bcf30ec271644d1f`.
- Source WAL SHA-256: `47e12a5c65c6c32e120e6755c8e654b3cd0b3f84f6abff47f52adfa87a468137`.
- The source hashes were unchanged after the run. The run read a deleted snapshot on `E:/BubbaAIv2-tmp`, never the live store.
- Backup: slot 5 at `E:/BubbaAIv2-backups/slot-5`, 269 files, 0.01 GB, commit `9366b05`, bundle verified.
- All 49 old records had text. None was left behind.
- The 222-record BGE index is in memory. No vector was written to the live store.

## 1. The 49 old records

`S0-SEM-038` is "Which storage engine and search feature hold the memory?" The gold is `rec_f7166163eaecae36`, a semantic record from 2026-12-06 with only the retired `hashing-1024` vector. S1 could not see it with BGE; the lexical channel also missed the paraphrase.

S2 found all 49 old-only records, confirmed that all 49 have text, and embedded them with `BAAI/bge-small-en-v1.5` into the 222-record index. The result:

- `S0-SEM-038`: **rank 1** in the fused list and **rank 1** in the vector list; `hit_at_20` true; vector-only recall 1.0.
- Store-word failures: **1 → 0**.
- The run records `old_only: 49`, `with_text: 49`, `without_text: 0`, `indexed: 222`, `old_only_reembedded: 49`, `closed: true`.

The store-word set has 141 retrieval questions. The same 141 questions, same snapshot:

| Arm | Recall@5 | Recall@20 | Strict@20 | MRR@20 | Mean ms | P95 ms | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Safe hash (S2 run) | 97.16% | 99.29% | 97.16% | 0.8154 | 4.081 | 4.756 | 1 |
| Safe BGE, 173 records (S1 index, S2 run) | 97.16% | 99.29% | 97.16% | 0.8365 | 13.913 | 30.434 | 1 |
| Safe BGE, 222 records (S2) | **99.29%** | **100.00%** | **97.87%** | **0.8853** | 17.388 | 42.801 | **0** |
| BGE 222 + reranker | 100.00% | 100.00% | 97.87% | 0.9230 | 1039.128 | 1706.118 | 0 |
| Hash + reranker | 99.29% | 99.29% | 97.16% | 0.9207 | 774.995 | 1412.767 | 1 |

The channel split on the same arms:

| Channel | Recall@5 | Recall@20 | Strict@20 | MRR@20 |
|---|---:|---:|---:|---:|
| Lexical only | 97.87% | 99.29% | 97.16% | 0.8571 |
| Hash vector only | 12.06% | 12.06% | 12.06% | 0.1170 |
| BGE 222 vector only | 97.16% | 100.00% | 98.58% | 0.8731 |

The 49 add the semantic facts that the 173 index could not see. The BGE vector-only arm goes from 17/141 to 141/141 at 20; the fused arm goes from 140/141 to 141/141. Recall@5 goes from 137/141 to 140/141, strict@20 from 137/141 to 138/141, and MRR from 0.8365 to 0.8853.

The 3 strict misses that remain are `S0-MH-001`, `S0-MH-004` and `S0-MH-008`; they are graph joins for S5. The 49 are closed **on the snapshot**. S3 then wrote all 222 BGE vectors into the working store: the live BGE path verifies 141/141 @20, `S0-SEM-038` rank 1, and the 49 still have no active **hash** vector. At S3 close the app default was still hash; S4 made BGE live and moved the store to v2.

## 2. The 40 paraphrase questions

`questions_paraphrase.jsonl` has 40 questions, 40 distinct targets, all lookup: 38 semantic and 2 episodic records from the 49. Every target is an old-only record. The screen passes:

- no shared content word with the target record (stopwords excluded);
- no shared 4-gram;
- no record identifier;
- one gold record per question, and the answer is in that record.

The set was written because the 150 store questions use the store's own words, so keyword search wins by design. These 40 use none of the target's words. The lexical channel finds **0/40 at 5** and **6/40 at 20**.

| Arm | Recall@5 | Recall@20 | Strict@20 | MRR@20 | Mean ms | P95 ms | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Keyword only (lexical) | 0.00% | 15.00% | 15.00% | 0.0120 | — | — | 34 |
| Vector only, hash | 0.00% | 0.00% | 0.00% | 0.0000 | — | — | 40 |
| Vector only, BGE 222 | **42.50%** | **77.50%** | **77.50%** | **0.3343** | — | — | 9 |
| Fused safe, hash | 0.00% | 15.00% | 15.00% | 0.0104 | 4.970 | 5.844 | 34 |
| Fused safe, BGE 222 | 27.50% | 35.00% | 35.00% | 0.2363 | 10.004 | 12.737 | 26 |
| BGE 222 + reranker | 20.00% | 35.00% | 35.00% | 0.1692 | 989.704 | 1539.179 | 26 |
| Hash + reranker | 10.00% | 15.00% | 15.00% | 0.0567 | 522.391 | 1199.647 | 34 |

The honest reading:

- The real embedder earns its time. The BGE vector channel finds 31/40 at 20 against 0/40 for the hash vector. The hash vector is a lexical hash; it cannot bridge a paraphrase.
- The keyword-first fusion spends that gain badly. It finds 14/40, not 31/40. The vector hits it loses are 17 of the 31. The lexical-only protection fills the 20 slots with records that only the keyword channel found; on this set that is mostly noise.
- The keyword-only rule itself passes: **0 of the 625 protected lexical-only records were lost** across the 40 questions. The broader claim that every lexical hit at 20 survives does not: 3 questions have a lexical hit that the fusion drops. All 3 are dual hits, not keyword-only, so the accepted rule does not protect them. They are `P2-023` (lexical rank 13, vector rank 2), `P2-025` (13 and 7) and `P2-028` (18 and 13). The vector-only arm finds all 3.
- The store-word set and the paraphrase set disagree because they ask different questions. The first says the fusion fix recovered 96 lexical hits; the second says keyword-first is the wrong rule when the question shares no words. Both are measured; neither is averaged away.

S1 never measured these 40 questions. The `not_worse_than_s1` check in the code applies to the store-word set only; the paraphrase comparison is against the S2 fused BGE arm, not against an S1 paraphrase number. There is no S1 paraphrase baseline to be worse than.

The accepted S1 decision was unchanged in S2: keyword-first was the production rule. S3 built and measured the conditional rule: it is adopted for the BGE path, while the live hash path stays safe because the hash conditional lowers paraphrase @20 from 15% to 2.5%. That trade-off and the live BGE write are in [[S3 Conditional Fusion, Live 49 and Expansion 2026-12-12]].

## 3. The reranker

The model is `Xenova/ms-marco-MiniLM-L-6-v2` through FastEmbed `TextCrossEncoder` on ONNX Runtime. It needs no torch. It is Apache-2.0, 91,753,946 bytes (0.085 GB), cached at `E:/BubbaAIv2-cache/rerank`; it loaded in 1.40 s in the recorded run. It reorders the fused top 20 and adds or drops no id. The set equality is checked on every question; the reranker survival check is 0 lost on both sets.

The longest document in the Review probe was **2,675 words**; the cross-encoder sees at most 512 tokens, so long records are truncated. This is a real limitation of this reranker and may explain part of the paraphrase loss. A chunked reranker is a later experiment; it is not built here. The recorded run uses **batch 1**; the first run batched 20 and measured 2171/3380 ms with a 6.3 GB peak. Batch 1 is the fair latency number, and the no-ship stands on it and on the paraphrase rank.

| Set | Arm | Recall@5 | Recall@20 | MRR@20 | Mean ms | P95 ms |
|---|---|---:|---:|---:|---:|---:|
| Store-word | Fused BGE 222 | 99.29% | 100.00% | 0.8853 | 17.388 | 42.801 |
| Store-word | BGE 222 + reranker | **100.00%** | 100.00% | **0.9230** | 1039.128 | 1706.118 |
| Paraphrase | Fused BGE 222 | **27.50%** | 35.00% | **0.2363** | 10.004 | 12.737 |
| Paraphrase | BGE 222 + reranker | 20.00% | 35.00% | 0.1692 | 989.704 | 1539.179 |

- Store-word: recall@5 +0.71 points, MRR +0.0377, recall@20 and strict unchanged, failures still 0.
- Paraphrase: recall@5 **−7.5 points**, MRR **−0.0671**, recall@20 and strict unchanged, failures still 26.
- Latency: mean **1039 ms** on store-word and **990 ms** on paraphrase; p95 **1706 ms** and **1539 ms**. The limits are 170 ms mean and 250 ms p95. It fails by about 6× mean and 7× p95. The first batch-20 run measured 2171/3380 ms; batch 1 is the recorded run and the fair number.
- Memory: the Python process peaked at about **5.1 GB** working set in the batch-1 run (Windows `tasklist`); the first batch-20 run peaked at 6.3 GB. The retrieval path cannot ship a 1 s, 5 GB step.
- The reranker cannot recover the 17 vector hits the fusion dropped: they are not in its input list. Its paraphrase recall@20 stays at the fused 35% by construction.

**Decision: do not ship the reranker. S3 confirmed it is out for good; do not rerun this test.** The store gain is real, but it is not portable: on the set that needs meaning search, it makes the rank worse, and it fails both latency limits by an order of magnitude. If the fusion were vector-only, or if the reranker chunked long records, the result might differ; that is a later experiment, not this pass. The model is downloaded and the code is kept for a later trial, but it is not wired into the production path.

## 4. The `--validate` path

The old path opened the snapshot for validation, closed it, then opened and deleted a second copy for the run. Now `main` uses one `snapshot_connection` for validation and the run; `evaluate()` and the CLI share the same path. The output written by `--validate --run` now carries `question_set`, `source` and `fusion`, the same shape as a normal run.

`tests/test_memory_eval.py::test_validate_and_run_share_one_snapshot` counts one `snapshot_store` call, runs `--validate --run --fusion safe`, and checks:

- the question set count is 150 and `ok` is true;
- `fusion` is `safe`;
- `failed_at_20` is 1 for the hash arm (the S0-SEM-038 failure before the S2 index);
- the output file is written and removed.

The eval/fusion suite is **22 passed** after S3 (19 at the S2 close) in 1.54 s.

## Review fixes

The Review agent read the pass before the Doc Audit:

- **Batch-20 artifact.** The first run batched 20 and measured 2171/3380 ms with a 6.3 GB peak. The Review probe showed batch 1 is 357.7 ms with the same order. `CrossEncoderReranker` now uses batch 1; the full pass was rerun. The recorded reranker is 1039.128/1706.118 ms on store-word and 989.704/1539.179 on paraphrase, still over 170/250; the no-ship stands. The 2,675-word record and the 512-token truncation are disclosed.
- **S1 paraphrase gate.** S1 has no paraphrase baseline; `not_worse_than_s1` is store-word only. The note, log and READMEs say so.
- **Headline test gap.** `test_paraphrase_split_is_pinned_on_the_real_222_index` now pins 27.5/35/0.2363, lexical 15%, vector 77.5%/0.3343, the 42.5-point gap and the 3 dual IDs. The S2 suite was 7 tests at the S2 close; S3 added the conditional split test, so the current S2 suite is **8 tests**.
- **Open.** `run_reranked` duplicates the `run_questions` aggregation; a shared summarizer is listed open. `top_20_ids_kept`/`dropped` are informational after the set-equality guard.
- **Doc precision.** The false "index is larger" cause is removed; the 173 arm was slower than the 222 arm in the same run. Temporary scripts and logs were deleted.

## Tests

- `tests/test_memory_eval.py` + `tests/test_memory_fusion.py`: **23 passed** after S3 (15 S0/eval, 5 fusion, 2 conditional, 1 MRR); 19 at the S2 close; 1.28 s, S0 venv.
- `tests/test_memory_s2.py`: **8 passed in 60.68 s** on 2026-12-12 after the current repin, S1 venv. It builds the real **224-record active** index from the 228-row live store, pins the 40-question split and loads the real reranker. The pin is dated above; the next store change repins it once.
- `tests/test_memory_s1.py`: **4 passed** in 43.22 s, S1 venv.
- The S2-close mixed session was **30 passed** in 103.71 s (19 eval/fusion + 4 S1 + 7 S2). With S3 the pieces are 23 + 4 + 8 = 35; the mixed session was not rerun.
- At S2 close the scoped memory suite (6 files, no S1/S2/S3/rows) was **71 passed** in 38.98 s. S4 later made it **80 passed** (7 files); this S2 line is historical.
- `tests/test_graphrag.py`: **14 passed** in 10.21 s.
- `TrainWebsite/tests/test_paths_guard.py`: **2 passed** in 0.32 s with `E:/BubbaAI/.venv`, which has `psutil`.
- The full project suite was not rerun in this pass. A concurrent full-suite run recorded **1,108 passed, 4 failed, 21 skipped**; two of the four were `test_run_questions_aggregates_exactly` and `test_validate_and_run_share_one_snapshot` in an intermediate state. Both pass now in the focused **22-test** eval/fusion suite; the 30-test mixed session was the S2 close and was not rerun with S3. The full suite was not rerun after the fix, so no new full-suite count is claimed. A broad `pytest -k memory` in the S0 venv collects unrelated torch modules and stops on `ModuleNotFoundError: torch`; that is an environment limit, not a memory test failure. Use the scoped command above.

## What broke or stays limited

- The 49 re-embed was a snapshot measurement in S2. S3 wrote all 222 BGE vectors into the working store and verified 141/141 @20; the 49 still have no active **hash** vector. S4 made BGE live and moved the store to v2.
- The keyword-first rule loses 17 of 31 BGE vector hits on the paraphrase set. S3 built the conditional rule: BGE 37.5/70, adopted; hash 0/2.5, not adopted. The top-20 keyword-only hits lost on paraphrases are 71, all inside the 40-item union.
- The broader lexical-hit survival is 37/40; the 3 losses are dual hits, not keyword-only.
- The reranker is ~1 s per query at batch 1 (about 2 s at batch 20) and ~5.1 GB at peak in the batch-1 run (6.3 GB at batch 20); rejected and confirmed out for good in S3.
- The BGE 222 fused arm is 17.39 ms mean / 42.80 ms p95 on the store-word set in this run, slower than S1's 11.70/15.84 because the machine was under load. The 173 arm was slower than the 222 arm in the same run, so index size is not the explanation. It is still under 170/250 without the reranker.
- 26/40 paraphrases still miss with the fused BGE arm; the vector-only arm misses 9. A larger embedder or query expansion is a later decision.
- The old PyTorch BGE cache at `E:/BubbaAI/.hf-cache` is untouched.

## Files

- `bubba/evaluation/memory_s2.py` — 222 index, paraphrase screen, channel metrics, reranker, survival checks, decision.
- `scripts/eval_memory_s2.py` — S2 command line with every cache and temp path assigned to E:.
- `data/eval/memory/questions_paraphrase.jsonl` — the 40 questions.
- `data/eval/memory/results_s2.json` — the full result, per question, with both sets, channel metrics, survivals and the env maps.
- `tests/test_memory_s2.py` — 8 tests.
- `bubba/evaluation/memory_eval.py` — one-snapshot `--validate`, channel MRR/vector strict.
- `tests/test_memory_eval.py` — 15 tests, including the one-snapshot regression.
- [[S1 Fusion and Embedder 2026-12-12]], [[S0 Baseline 2026-12-12]], [[30 Memory]], [[Retrieval]], [[Gates]]. The root `README.md` and `data/eval/memory/README.md` carry the public summary.

## Decisions for mrbubba

1. **Keyword-first.** S3 answered this: keep safe for the live hash path; adopt conditional for BGE. BGE 99.29/100 store and 37.5/70 paraphrase; hash conditional 0/2.5. Switching the live embedder to BGE is the open decision.
2. **Reranker.** Confirmed out for good in S3; do not rerun. A chunked experiment remains a later option.
3. **The 49 in the live store.** S3 wrote all 222 BGE vectors; live BGE 141/141. The hash path still has the 49. Switching the default embedder is the open decision.
4. **Paraphrase quality.** S3 measured PRF expansion: 35/77.5/0.3174 against 42.5/77.5/0.3343, at 3.3× the time. It did not pay. A larger embedder is not on disk; none was downloaded.

## Open

- The 3 dual lexical hits (`P2-023`, `P2-025`, `P2-028`) are not protected by keyword-first. The conditional rule protects the keyword top 20 only when confident; on 31 weak paraphrases the vector leads and 71 keyword top-20 hits fall outside the returned top 20 (all stay in the union).
- The graph channel (S5) for the 3 multi-hop strict misses.
- The BGE startup cost and the 57 ms p95 under load.
- The reranker is rejected for good; its code and cache stay for a later trial only.
- `run_reranked` duplicates the `run_questions` aggregation (`_group`, MRR, failures); a shared summarizer is open. `top_20_ids_kept`/`dropped` are informational after the set-equality guard; the guard is the real check.

Back to [[30 Memory]]. The baseline is [[S0 Baseline 2026-12-12]]; the fusion fix is [[S1 Fusion and Embedder 2026-12-12]].
