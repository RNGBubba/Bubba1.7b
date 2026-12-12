---
title: S1 Fusion and Embedder 2026-12-12
tags: [memory, s1, fusion, embedder, measured]
status: measured
updated: 2026-12-12
path: data/eval/memory
---

S1 fixed the ranking before it changed the embedder. The S0 baseline was 12.06% recall@5 and 31.21% recall@20. The fusion was throwing away 96 of the 140 questions that keyword search found. S1 now scores **97.16% recall@5** and **99.29% recall@20** with the old hash vector, and the same recall with the real embedder. The embedder adds ranking quality, not recall on this set.

S2 (2026-12-12) re-embedded the 49 old records on the same snapshot and closed the one failure. Its 40 no-shared-word paraphrases also show that keyword-first is not free on questions the store's own words did not write: the BGE vector channel finds 31/40 at 20, the fused safe path 14/40. See [[S2 Paraphrase and Reranker 2026-12-12]].

> **S4 current state:** the working 222-record BGE store was copied to `E:/BubbaAIv2/store/`, BGE is the live embedder, and **vector-first** is the live rule. The 49 still have no active **hash** vector; the old hash arm is not the live path. See [[S4 Live Writable Store 2026-12-12]]. The S3 live-write path below is historical.

## The run

- Date: 2026-12-12.
- Command: `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/eval_memory_s1.py`.
- S0 reproduction: `.\\.venv\\Scripts\\python.exe scripts\\eval_memory.py --run --fusion legacy`.
- Snapshot SHA-256: `b64c754186ab3484a413f2cd28454fbd76e0e808ac794bfd64d74b7064b5d7e3`. It is the same snapshot as S0.
- Source database SHA-256: `4756dcb5f13d38ca717534fcf1d15924aff539fdaba95239bcf30ec271644d1f`.
- Source WAL SHA-256: `47e12a5c65c6c32e120e6755c8e654b3cd0b3f84f6abff47f52adfa87a468137`.
- The S1 legacy arm reproduces S0 exactly: all five metric differences are zero, all **150** question ids match, and the snapshot matches. That is the proof that the three columns use the same questions and the same data.

## What was throwing the keyword hits away

The cause is the **sum of two reciprocal-rank votes**, not the rank cut and not score normalization.

- The old fusion gave each channel a full vote and **added** the two terms. A record at rank 60 in both lists scored `2/(60+60) = 0.016667`. A record at rank 1 in the keyword list scored `1/(60+1) = 0.016393`. The weak dual record therefore beat the best keyword record.
- The rank cut was 60 per channel. That is not the cause: even a dual record at rank 20 in both lists scores `2/(60+20) = 0.025`, which also beats the keyword rank 1.
- There was no score normalization. Raw reciprocal ranks were summed, so a hash-vector match had the same authority as a BM25 keyword match.
- The vector list was merged as a full peer.

The measured evidence from S0:

- 96 questions lost a keyword hit at 20.
- **All 96 of those gold records were outside the vector top 20.** They were keyword-only in the top 20, so the sum was the only way they could lose.
- 73 of the 96 were the **keyword rank-1** record; 16 were rank 2; 4 were rank 3; the other 3 were rank 4, 10 and 16.
- Over the 141 questions, the fused top-20 slots were 1,012 dual, 1,239 vector-only, 264 lexical-only and 305 from the 60-candidate tail. **79.8% of the slots carried a vector vote; 44% were vector-only.**
- The old fused path kept 44 of 141 at 20. The keyword path kept 140.

This is a fusion-weight and merge defect, not an embedder defect.

## The fix

`Retriever.search` now defaults to `fusion="safe"`:

1. **Best rank, not the sum.** A record's RRF term is the better of its two channel ranks.
2. **Keyword-only protection.** Every record in the lexical top `limit` that is **not** in the vector top `limit` is kept in the final top `limit`, even if its fused score is lower.
3. **Vector-only entry by score.** A vector-only record can still enter the fused list; it is not protected.

The measured rule the user asked for is the keyword-only survival rule, and it has a test. **Accepted decision (2026-12-12): keyword-first.** The absolute two-channel rule — any top-20 hit from either channel survives — is not enforced. A symmetric trial on this set protected the vector-only top 20 as well and scored **94.33% at 20** with the hash vector and **90.78%** with BGE, against **99.29%** for both keyword-only arms. The vector top 20 is mostly noise, so the symmetric rule costs 5.0 recall points and adds 7 to 12 failures. A rule that costs 5 points to look fair is worse, not fair. The symmetric rule is not built. The trial result was not saved in `results_s1.json`; the final keyword-only run is the recorded one. The 20/20 case also cannot hold both disjoint sets in 20 slots.

`fusion="legacy"` is kept only to reproduce the accepted S0 table. The production default is safe.

## Three columns

Same 141 retrieval questions and same snapshot. The legacy check above reproduces it.

| Arm | Recall@5 | Recall@20 | Strict all@20 | MRR@20 | Mean ms | P95 ms | Max ms | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 (legacy, hash) | 12.06% | 31.21% | 30.50% | 0.1254 | 4.23 | 5.39 | 16.45 | 97 |
| S1 safe, hash | **97.16%** | **99.29%** | **97.16%** | 0.8154 | 4.09 | 5.15 | 12.22 | **1** |
| S1 safe, BGE | **97.16%** | **99.29%** | **97.16%** | **0.8365** | 11.70 | 15.84 | 76.90 | **1** |

The fusion fix adds **85.10 points at 5**, **68.08 points at 20**, **66.66 points of strict recall**, and **0.6900 MRR**. It cuts failures from 97 to 1 at no measured latency cost; the safe hash arm is slightly faster than S0 in this run.

The real embedder adds **0.0211 MRR** and no recall or strict recall on this set. It costs **7.61 ms mean**, **10.70 ms p95** and a 76.90 ms outlier, plus the one-time document embedding. That is the honest split: the fusion fix recovered the ranking; the embedder improves the order of the records already found.

The max is one outlier on the BGE arm; the p95 is 15.84 ms. The safe hash max is 12.22 ms. All three arms run on the same CPU, after one warm-up query.

## The one failure, and the strict misses

The only recall failure is `S0-SEM-038`: “Which storage engine and search feature hold the memory?” The gold is `rec_f7166163eaecae36`, a **semantic record created 2026-12-06**. It has only the retired `hashing-1024` vector; it has **no active vector**. It is one of the 49 old records that the accepted S1 decision keeps keyword-only.

So the real embedder cannot see it. The keyword channel also misses the paraphrase “storage engine and search feature” against “SQLite with WAL and FTS5”. S2 re-embedded the 49 records on the same snapshot on 2026-12-12: all 49 had text, all 49 entered a 222-record in-memory BGE index, and the failure closed **1→0**. `S0-SEM-038` is rank 1 in both the fused and the vector list. The live store was not written; the 49 still have no active vector there.

The 3 multi-hop strict misses are `S0-MH-001`, `S0-MH-004` and `S0-MH-008`. Their first relevant record is found, but the second required record is not. `S0-MH-004` also uses `rec_f7166163eaecae36`. These are graph joins; the graph channel is S5. The safe fusion returns 140 of 141 at 20; the strict count is 137 of 141.

Recall@5 is also 137 of 141. The 3 found at 20 but not at 5 are `S0-SEM-014` (rank 14), `S0-MH-004` (rank 19) and `S0-TMP-009` (rank 8).

| Type | Questions | Safe @5 | Safe @20 |
|---|---:|---:|---:|
| Lookup | 115 | 98.26% | 99.13% |
| Multi-hop | 14 | 92.86% | 100% |
| Temporal | 9 | 88.89% | 100% |
| Update | 3 | 100% | 100% |

## The embedder: choice and cost

- Model: `BAAI/bge-small-en-v1.5`, 384 dimensions. FastEmbed 0.9.1 serves the `Qdrant/bge-small-en-v1.5-onnx-Q` checkpoint on ONNX Runtime 1.32.0. The result records both the model name and the checkpoint.
- Runtime: Python 3.12 in `E:/BubbaAIv2-s1-venv`, on E:. The S0 venv is Python 3.15; ONNX Runtime has no 3.15 wheel.
- Why ONNX: no torch is installed. The cached PyTorch BGE under `E:/BubbaAI/.hf-cache` is 129 MB and would need a torch install. The ONNX-Q model is 64.07 MB and runs on CPU with a 16.7 MB runtime.
- Download and model cache: **64.07 MB**, `E:/BubbaAIv2-cache/fastembed`. The pip cache is `E:/BubbaAIv2-cache/pip`; the HF home is `E:/BubbaAIv2-cache/hf`; temp is `E:/BubbaAIv2-cache/tmp`.
- Load: 0.71 s cached.
- Document embedding: 173 records in 29.72 s, **5.82 records a second**, on 4 threads. This is a one-time startup cost.
- Query embedding: **7.23 ms mean**, 10.20 ms p95, 17.30 ms max over the 141 retrieval questions.
- Retrieval with BGE: 11.70 ms mean, 15.84 ms p95, 76.90 ms max.
- Index: 173 × 384 float32 = 265,728 bytes in memory. No shard is written.

The 173 are exactly the records that already have an active vector. The 49 stay out of the S1 index by decision. S2 later embedded all 222 on the same snapshot; on the store-word set that lifts the BGE vector-only arm from 17/141 to 141/141 at 20. The live store is unchanged.

### The C: correction

The first S1 run inherited `TMP` and `TEMP` on C: and `HF_HOME` on the old `E:/BubbaAI/.hf-cache`. The Review agent caught this. The code now **assigns** every cache, HF home and temp variable to E: before FastEmbed imports, refuses a non-E:/F: path, and the recorded run was rerun. The result's `embedder.env` map is all `E:\\bubbaaiv2-cache\\...`. The C: files were transient temp files, not model caches. This is disclosed rather than hidden.

## Accepted decisions

- The snapshot read is accepted. The runner copies DB and WAL to `E:/BubbaAIv2-tmp`, reads the copy, and deletes it. The source hashes match.
- The 49 old records stay keyword-only for S1. The one failure is in that set; re-embed later.
- The six generic chat-turn questions stay. They have no personal identifier and they test a real path.
- The current production fusion default is safe. The S0 table is reproducible with `--fusion legacy`.

## Review fixes

The Review agent found one design conflict and several real defects. The fixed ones:

- The inherited C: temp and old HF home: assignment, a path guard and a test; the recorded result was rerun with the env map above.
- The evidence plan said `weighted_rrf`: it now says `safe_rrf`, `max_rank` and `keyword_only_top_limit`; the graph plan test was updated and 14 graph tests pass.
- The runner test only counted arms: it now pins the 4-question recall, strict, MRR and failures, and a new test pins the legacy check against metric, question and snapshot drift.
- The BGE test could download when the cache was absent: it uses the config fixture that skips, and it asserts every cache path is on E:/F:.
- The 79-test claim was overstated: it is the memory tests that do not need pyarrow or the S1 venv; the 4 S1 tests are separate.
- The first-run latency and first-load figures had no saved source: they are removed; the note uses the recorded result only.
- `resolved_model` was ambiguous: the result now records the Qdrant ONNX-Q checkpoint beside it.
- `matches_s0` could pass with missing keys: missing metrics now produce `None` and a false match; the question check covers all 150.
- The S0 log is marked closed by S1; `.pytest-tmp` is noted as deleted there.

The vector-only protection is decided: keyword-first; the symmetric rule is not built. The measured cost is above.

## Tests

- S0 evaluation + fusion: **18 passed** (14 S0, 4 fusion) in 0.82 s. The fusion tests include the keyword-only survival test and the legacy drop.
- S1 embedder/index/evaluator/legacy check: **4 passed** in 39.13 s; the 173-record index test dominates.
- Memory suite without `test_memory_s1.py` and `test_memory_rows.py`: **79 passed** in 41.13 s; the 79 include the 18 S0 and fusion tests.
- Graph suite after the plan change: **14 passed** in 10.06 s.
- Site path guard after the S1 script removed the fixed drive literal: **2 passed** in 0.35 s, run with the site's existing E: Python.
- `test_memory_rows.py` was not run: the S0 venv has no `pyarrow`; it is not on the fusion or embedder path.
- The full project suite was not rerun. The two known failures after the trainer pass (the graph test and the site path guard) now pass; the full count is not measured. The S0 and fusion tests use `E:/BubbaAIv2/.cache/pytest-tmp`; the S1 tests use `E:/BubbaAIv2/.cache/pytest-s1`.
- S2: **8 passed** after S3 (7 at the S2 close) in the S1 venv; the S2 note has the 49, paraphrase and reranker checks. The eval/fusion pair is **23 passed** after S3 (19 at the S2 close).

## What is still open

- **Accepted (2026-12-12): keyword-first.** 99.29% against 94.33% (hash) and 90.78% (BGE); the symmetric rule is not built. The 20/20 priority is not needed under this rule.
- S2 re-embedded the 49 on the snapshot: `S0-SEM-038` closed 1→0 and is rank 1. S3 wrote all 222 BGE vectors to the live store; the live BGE path is 141/141 @20. The 49 still have no active **hash** vector.
- S2 measured a reranker over the fused top 20 and rejected it: about 1 s mean at batch 1 (about 2 s at the first batch-20 setting) against a 170 ms budget, and the paraphrase recall@5 and MRR fell. It is not shipped; the S2 note has the numbers.
- The graph channel (S5) for the 3 multi-hop strict misses.
- The BGE startup cost (29.72 s for 173 records) and the 76.90 ms max outlier.
- S2 fixed the `--validate` path to one snapshot helper; 19 eval/fusion tests pass, including the one-copy regression test.
- The old PyTorch BGE cache at `E:/BubbaAI/.hf-cache` is unused. Do not delete it without asking.

## Files

- `bubba/cognition/memory/retrieval.py` — safe fusion and the keyword-only rule.
- `bubba/evaluation/memory_s1.py` — BGE embedder, in-memory index, three-arm evaluator, legacy check.
- `scripts/eval_memory_s1.py` — S1 command line with the forced E: env.
- `tests/test_memory_fusion.py` — 4 fusion tests.
- `tests/test_memory_s1.py` — 4 S1 tests.
- `tests/test_graphrag.py` — the plan assertion updated.
- `data/eval/memory/results_s1.json` — the three arms, per question, with the env map.
- `vault/90 Log/2026-12-12 S1 Fusion and Embedder.md` — the dated log and doc audit.

The S0 note is [[S0 Baseline 2026-12-12]]. The retrieval design is [[Retrieval]]. The store rule is [[Store Layout and Honesty]].
