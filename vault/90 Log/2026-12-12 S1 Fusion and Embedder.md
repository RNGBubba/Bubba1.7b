---
title: 2026-12-12 S1 Fusion and Embedder
tags: [log, memory, s1, fusion, embedder]
status: measured
updated: 2026-12-12
path: data/eval/memory
---

S1 fixed the ranking before it changed the embedder. The S0 baseline lost 96 keyword hits in fusion; the cause was the **sum** of two reciprocal-rank votes. S1 now scores **97.16% recall@5** and **99.29% recall@20** with the old hash vector. The real `bge-small-en-v1.5` adds **0.0211 MRR** and no recall on this set.

S2 is measured on 2026-12-12 in [[S2 Paraphrase and Reranker 2026-12-12]]. It re-embedded the 49 old records on a snapshot and closed the one failure; its no-shared-word paraphrase set shows the keyword-first cost; the reranker was rejected.

> **S3 follow-up:** S3 wrote all 222 BGE vectors into the live store; the live BGE path verifies 141/141 @20. The hash path still has the 49, and the live default is still hash.

## What changed

- `bubba/cognition/memory/retrieval.py`: `Retriever.search` takes `fusion="safe"` by default. It uses the **best rank** from either channel, not the sum, and keeps every **keyword-only** record from the lexical top `limit` in the final top `limit`. `fusion="legacy"` keeps the S0 sum for exact reproduction. The evidence plan now says `safe_rrf`, `max_rank` and `keyword_only_top_limit`.
- `bubba/evaluation/memory_eval.py`: `build_retriever` accepts a custom embedder and vector index; `run_questions` and `evaluate` take a fusion argument; the CLI has `--fusion {legacy,safe}`, default legacy so the S0 command still works.
- `bubba/evaluation/memory_s1.py`: `BgeEmbedder`, `NumpyVectorIndex`, `active_record_ids`, `build_bge_index`, `check_legacy` and the three-arm `evaluate_s1`. It forces every cache and temp path to E: by assignment, records the env map and the Qdrant checkpoint, and refuses a non-E:/F: path.
- `scripts/eval_memory_s1.py`: the S1 command line, with the same E: pinning before FastEmbed imports.
- `tests/test_memory_fusion.py`: 4 tests, including the keyword-only survival and the legacy drop.
- `tests/test_memory_s1.py`: 4 tests for the embedder, the 173-record index, the three arms and the legacy check.
- `tests/test_graphrag.py`: the plan assertion is `safe_rrf`.
- `data/eval/memory/results_s1.json`: the three arms and the legacy check, per question, with the env map.
- [[S1 Fusion and Embedder 2026-12-12]]: the measured note.
- Updated [[S0 Baseline 2026-12-12]], [[30 Memory]], [[Retrieval]], [README](../../README.md), `data/eval/memory/README.md` and this index. [[2026-12-12 S0 Memory Baseline]] is marked closed by S1.

## The cause

The old fusion **added** the two reciprocal-rank terms. A record at rank 60 in both lists scored `2/(60+60) = 0.016667`; a record at rank 1 in the keyword list scored `1/(60+1) = 0.016393`. The weak dual record won. The rank cut was 60, so a 20/20 dual record scored `0.025` and won by more. There was no normalization. The vector list was a full peer.

The measured evidence: all 96 gold records lost by fusion were outside the vector top 20; they were keyword-only. 73 were the keyword rank-1 record, 16 rank 2, 4 rank 3, and 3 were rank 4, 10 and 16. Over the 141 questions the fused top-20 slots were 1,012 dual, 1,239 vector-only, 264 lexical-only and 305 from the 60-candidate tail; 79.8% carried a vector vote and 44% were vector-only.

## The three columns

Same 141 retrieval questions and the same snapshot. The legacy check matches S0 on all five metrics, all 150 question ids and the snapshot.

| Arm | Recall@5 | Recall@20 | Strict@20 | MRR@20 | Mean ms | P95 ms | Max ms | Failed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 legacy, hash vector | 12.06% | 31.21% | 30.50% | 0.1254 | 4.23 | 5.39 | 16.45 | 97 |
| S1 safe, hash vector | 97.16% | 99.29% | 97.16% | 0.8154 | 4.09 | 5.15 | 12.22 | 1 |
| S1 safe, BGE small | 97.16% | 99.29% | 97.16% | 0.8365 | 11.70 | 15.84 | 76.90 | 1 |

The fusion fix adds 85.10 points at 5, 68.08 at 20, 66.66 strict and 0.6900 MRR, with failures down from 97 to 1. It has no measured latency cost. The BGE adds 0.0211 MRR and no recall, for 7.61 ms mean and 10.70 ms p95, plus a 76.90 ms outlier. The one failure is `S0-SEM-038`; its gold `rec_f7166163eaecae36` is a semantic record from 2026-12-06 with only the retired `hashing-1024` vector. It is one of the 49 records that stay keyword-only by decision, so the BGE index cannot see it; the lexical channel also misses the paraphrase. Re-embedding the 49 is the later stage. The 3 multi-hop strict misses are `S0-MH-001`, `S0-MH-004` and `S0-MH-008`; they need the graph channel (S5).

## The embedder

- `BAAI/bge-small-en-v1.5`, 384 dimensions; FastEmbed 0.9.1 serves the `Qdrant/bge-small-en-v1.5-onnx-Q` checkpoint on ONNX Runtime 1.32.0.
- Python 3.12 in `E:/BubbaAIv2-s1-venv`, on E:. The S0 venv is Python 3.15 and ONNX Runtime has no 3.15 wheel.
- No torch is installed. The cached PyTorch BGE under `E:/BubbaAI/.hf-cache` is 129 MB and would need a torch install; the ONNX-Q model is 64.07 MB and the runtime is 16.7 MB.
- Download/model cache **64.07 MB** at `E:/BubbaAIv2-cache/fastembed`; pip cache `E:/BubbaAIv2-cache/pip`; HF home `E:/BubbaAIv2-cache/hf`; temp `E:/BubbaAIv2-cache/tmp`.
- Load 0.71 s cached. Document embedding 173 records in 29.72 s (5.82 a second) on 4 threads. Query embedding 7.23 ms mean, 10.20 ms p95, 17.30 ms max. Retrieval 11.70/15.84/76.90 ms.
- Index 265,728 bytes in memory; no shard is written. The 173 are the records with an active vector; the 49 stay out by decision.

## The review

The Review agent read the first S1 result and found one design conflict and several real defects. The fixed ones:

- **The C: breach.** The first run inherited `TMP`/`TEMP` on C: and `HF_HOME` on the old `E:/BubbaAI/.hf-cache` because the code used `setdefault`. The code now **assigns** every path, refuses a non-E:/F: path, records the env map, and the recorded run was rerun. The C: files were transient temp files, not model caches. The result env is all `E:\\bubbaaiv2-cache\\...`.
- **The evidence plan** said `weighted_rrf`; it now says `safe_rrf`, `max_rank`, `keyword_only_top_limit`. The graph test was updated; 14 graph tests pass.
- **The runner test** only counted arms; it now pins the 4-question recall, strict, MRR and failures, and a new test pins the legacy check against metric, question and snapshot drift.
- **The BGE test** could download when the cache was absent; it uses the config fixture that skips and asserts every cache path on E:/F:.
- **The 79-test claim** was overstated; it is the memory tests that do not need pyarrow or the S1 venv. The 4 S1 tests are separate.
- **The first-run latency and first-load figures** had no saved source; they are removed. The note uses the recorded result only.
- **`resolved_model`** was ambiguous; the result now records the Qdrant ONNX-Q checkpoint beside it.
- **`matches_s0`** could pass with missing keys; missing metrics now produce `None` and a false match; the question check covers all 150.
- **The S0 log** is marked closed by S1; `.pytest-tmp` is noted as deleted there.

**Accepted decision (2026-12-12): keyword-first.** A symmetric protection of the vector-only top 20 was trialled. It scored 94.33% at 20 with the hash vector and 90.78% with BGE, against 99.29% for both keyword-only arms. The vector top 20 is mostly noise, and the 20/20 case cannot hold 40 records in 20 slots. The trial was a temporary code path; its exact result is recorded here, not in `results_s1.json`. The final code keeps the measured keyword-only rule; the symmetric rule is not built.

## Tests

- `18 passed` for `tests/test_memory_eval.py` + `tests/test_memory_fusion.py` (14 S0, 4 fusion) in 0.82 s.
- `4 passed` for `tests/test_memory_s1.py` in the S1 venv in 39.13 s; the 173-record index test dominates.
- `79 passed` for the memory suite without `test_memory_s1.py` and `test_memory_rows.py` (41.13 s); the 79 include the 18 above.
- `14 passed` for the graph suite after the plan change (10.06 s).
- `2 passed` for the site path guard after the S1 script removed the fixed drive literal (0.35 s, site's existing E: Python).
- `test_memory_rows.py` was not run: the S0 venv has no `pyarrow`. The full project suite was not rerun; the two known failures after the trainer pass (graph, path guard) now pass.

## What broke or stays limited

- The one recall failure is the 49-record semantic fact; S2 closed it on the snapshot (1→0, rank 1). S3 wrote the 222 BGE vectors to the live store; the live BGE path is 141/141 @20. The 49 still have no active **hash** vector.
- The 3 strict multi-hop misses are graph joins; the graph is S5.
- The BGE document embedding is a 30 s startup cost for 173 records; the query cost is about 7 ms.
- The BGE max is 76.90 ms, one outlier; the p95 is 15.84 ms.
- The old PyTorch BGE cache is unused; do not delete it without asking.
- The `.pytest-tmp` folder (567 MB) was deleted as approved. The `.cache/analyze_fusion.py` temp was deleted. The `.cache/pytest-*` test bases are temporary.

## Backup

`slot-4` was written before the edits: 262 files, 0.03 GB, bundle verified. The main backup and slots 1 to 4 exist. All slots are under the 400 GB cap. The S1 venv and model cache are outside the source tree and are not in the backup.

## Doc audit

This audit was done after the Review fixes. Every created or edited file was opened and checked against `results_s1.json` and the final test output. The numbers in the vault and README are 12.06/31.21/30.50/0.1254/4.23/5.39/16.45/97; 97.16/99.29/97.16/0.8154/4.09/5.15/12.22/1; 97.16/99.29/97.16/0.8365/11.70/15.84/76.90/1; 18 + 4 + 79 + 14 tests. They match the result file and the test runs. The site path guard (2) and the graph suite (14) were added after the Review.

Created:

- `bubba/evaluation/memory_s1.py`
- `scripts/eval_memory_s1.py`
- `tests/test_memory_fusion.py`
- `tests/test_memory_s1.py`
- `data/eval/memory/results_s1.json`
- [[S1 Fusion and Embedder 2026-12-12]]
- this note

Edited:

- `bubba/cognition/memory/retrieval.py`
- `bubba/evaluation/memory_eval.py`
- `tests/test_memory_eval.py` (the fake retriever accepts the new keyword arguments)
- `tests/test_graphrag.py` (the plan assertion is `safe_rrf`)
- `data/eval/memory/README.md`
- `README.md` (S1 numbers, test commands and the S1 link)
- [[S0 Baseline 2026-12-12]] (accepted decisions and the S1 result)
- [[30 Memory]] (S1 state and link)
- [[Retrieval]] (the cause, the fix, the trial and the measured target)
- [[Gates]] (the S1 recall and the S2-S6 rebuild)
- [[2026-12-12 S0 Memory Baseline]] (closed by S1)
- [[90 Log]] (this entry)

Deleted (temporary and never tracked):

- `.pytest-tmp/` (567 MB, approved)
- `.cache/analyze_fusion.py`
- `.cache/pytest-tmp`, `.cache/pytest-s1`, `.cache/pytest-graph`, `.cache/pytest-path` after the final runs

Outside the repo, created on E: only:

- `E:/BubbaAIv2-s1-venv` (Python 3.12, FastEmbed, ONNX Runtime)
- `E:/BubbaAIv2-cache/fastembed` (64.07 MB model)
- `E:/BubbaAIv2-cache/pip`, `E:/BubbaAIv2-cache/hf`, `E:/BubbaAIv2-cache/tmp`
- `E:/BubbaAIv2-tmp` (the snapshot parent; my snapshot and check output are deleted after each run; other workstream temp files remain there)

Links: the README S1 link, the memory index, the log index and the S0 note's S1 link all resolve. This pass did not touch the site pages, the trainer core, `data/eval/` outside the memory folder, or the old `E:/BubbaAI` tree. The 8 README links to site pages belong to the website pass; they are not an S1 defect.

Files I cannot explain from this pass:

- The `TrainWebsite` and `vault/20 Trainer` changes and the `vault/50 Website` notes are another workstream's. They are not S1.
- The old `E:/BubbaAI/.hf-cache` PyTorch files were read for size only; they were not changed.
- The `E:/BubbaAIv2-tmp` folder is the snapshot parent. My snapshot and check output are deleted; it also holds other workstream temp files (`make_readme_patch.py`, `measure_server.py`, `probe_cache.py`, `probe_serve.py`, `pt`, `readme.patch`, `readme_head.md`). No store data is in them.
- The two-line `vault/30 Memory/The Graph.md` change is from the S0 pass, which lists it; S1 did not touch it.

## S2 follow-up (2026-12-12)

S2 re-embedded all 49 old records on the same snapshot; all had text; the one failure closed **1→0**, and `S0-SEM-038` is rank 1 in the fused and vector lists. The live store is unchanged.

The 40-question paraphrase set (38 semantic and 2 episodic old-only targets, zero shared content words) shows the lexical channel at 6/40 at 20, the 222-record BGE vector at 31/40, and the fused safe path at **14/40**. Keyword-first protects 625 lexical-only slots across the 40 questions and pushes out **17 of the 31 vector hits**. The rule is unchanged; a conditional rule is a decision for mrbubba.

The reranker over the fused top 20 was rejected: about 1 s mean at batch 1 (about 2 s at the first batch-20 setting) against the 170 ms budget, and it lowered paraphrase recall@5 and MRR. `--validate --run` now opens one snapshot; 19 eval/fusion and 7 S2 tests pass. The S2 note has both tables.

## Open

- **Accepted: keyword-first** (2026-12-12). 99.29% against 94.33% (hash) and 90.78% (BGE); the symmetric rule is not built and the 20/20 priority is not needed. The paraphrase set shows the cost; a conditional rule is not built.
- S2 re-embedded the 49 on the snapshot: 1→0, rank 1. S3 persisted all 222 BGE vectors to the live store (141/141 @20); the hash path still has the 49.
- S2 measured and rejected the reranker: about 2 s mean, and paraphrase recall@5/MRR fell. Not shipped.
- The graph channel (S5) for the 3 multi-hop strict misses.
- The BGE startup cost (30 s for 173 records) and the 76.90 ms max outlier.
- S2 fixed the `--validate` path to one snapshot helper; 19 eval/fusion tests pass, including the one-copy regression test.
- The old PyTorch BGE cache at `E:/BubbaAI/.hf-cache` is unused.

No store data is in the repo. No training run. No push. No S2 or rebuild.

Back to [[90 Log]]. The measured note is [[S1 Fusion and Embedder 2026-12-12]]. The baseline is [[S0 Baseline 2026-12-12]].
