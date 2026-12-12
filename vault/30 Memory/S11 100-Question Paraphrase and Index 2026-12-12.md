---
title: S11 100-Question Paraphrase and Index
tags: [memory, s11, paraphrase, index, vector, reranker, latency]
status: done
updated: 2026-12-12
---

# S11 100-Question Paraphrase and Index

S11 answers the S10 limit: 20 different-word questions made one hit worth five points. It grows the frozen set to **100**, measures the untouched control, makes the candidate stage cheap without losing a neighbour, and re-tests the one arm that nearly won, **int8 TinyBERT top-10**.

**Result:** the exact cached candidate stage is adopted. **No reranker is adopted.** TinyBERT has a stable quality gain but fails the fixed p95 gate on repeats. `vector_first` stays the live ranking.

## 1. The 100-question set

Frozen before any S11 arm:

| Fact | Value |
|---|---:|
| Questions | **100** |
| Same words | **50** |
| Different words | **50** |
| Short (<= 8 words) | **37** |
| Medium | **25** |
| Long (>= 18 words) | **38** |
| Questions with a two-record answer (exactly 2 gold) | **21** |
| Questions with more than one gold record | **88** |
| Store records | **6,103** |
| Store / BGE rows | **6,103 / 6,103** |
| Store hash | `b887be6dfea09631ba3cb7b6efc2a17e312bc09068f619198502a22fe5387157` |
| Frozen-file hash | `4b964fd5e15d4a66e943a7f621c14a2efbce60869ebfd2d66bc0ef0d6aa3476d` |
| Privacy re-pin | **2026-12-12**: public headings use `mrbubba`; question text and gold ids unchanged |
| Frozen source | `real_questions_100.json`, hash `2c617dab…` |

Gold is every active record for the named path and full heading. The source keeps S10's first 40 rows; the 60 new rows cover S5, S7, the memory index, architecture, trainer, data, Chat, Train and Testing. The two-record count is real: a heading with two chunks has two gold ids. The long and short buckets are computed from the question text, not chosen after a result.

Backup before any S11 work: `real-store/backup-before-s11.sqlite3`, hash `b887be6d…`, identical to the live database before the pass. No S11 command wrote the store.

## 2. Control, before the arm

The fixed gate was set before any S11 arm: **150 ms median / 250 ms p95** for a search on the 6,103-record CPU path. The quality rule was unchanged from S10: different-word R@5 must rise, same-word R@5 must not fall, and both R@20 must not fall. The pre-registration is `data/eval/memory/s11_gate.json`.

The old per-query shard path was measured first. The cached matrix was measured separately, with the same queries and rankings.

| Control | Same R@5 | Same R@20 | Different R@5 | Different R@20 | Median / p95 ms |
|---|---:|---:|---:|---:|---:|
| Exact shard path | **88%** | **96%** | **52%** | **64%** | **122.137 / 238.619** |
| Cached exact stage | **88%** | **96%** | **52%** | **64%** | **70.951 / 153.611** |

The quality is identical because the cached stage returns the same exact top-20 list. On 100 questions, one question is one point. The 40-question S10 result was **95/95 same, 55/60 different**; the larger set is harder, not better. The control's different-word R@5 is **52/100**, not a hidden gain.

The old path is already inside the gate at p95 238.6 ms, but its median is 122.1 ms and its candidate stage is the largest block. The cached stage saves **51.2 ms** median and **85.0 ms** p95 on the full search.

## 3. The candidate stage

The first measurement split the cost: vector search was **56–96 ms**, query embedding **5–46 ms**, lexical search **7–21 ms**. The vector shard path was slow because every query ran a SQL join over 6,103 rows and a fresh memory-map read, not because the 6,103 × 384 dot product is large. A contiguous 9.4 MB matrix takes **0.26 ms** to scan and rank.

Two candidates were proved against the exact top-20 list:

| Stage | Top-20 recall vs exact | Questions with all 20 | Median / p95 ms |
|---|---:|---:|---:|
| Exact shard (before) | 1.000 | 100/100 | **70.689 / 157.868** |
| Cached exact matrix (adopted) | **1.000** | **100/100** | **3.508 / 12.947** |
| IVF, 16 probes | 0.918 | 38/100 | 0.938 / 1.789 |
| IVF, 32 probes | 0.9825 | 74/100 | 1.880 / 4.196 |

The IVF is faster in its own timer but **loses relevant records**. At 16 probes it loses **8.2%** of exact top-20 neighbours and finds all 20 for only 38 of 100 questions. At 32 probes it still loses 1.75%. It was rejected on **recall**, not speed. The cached matrix is exact, so its index recall is 100% by construction; the proof is 100/100 questions with the whole top-20 set. The cached stage is not an approximate candidate cut: it scans all 6,103 vectors exactly and removes the SQL and per-query memmap overhead. That is the proved choice.

`VectorIndex` now builds the matrix and row metadata once, checks the shard size, mtime and SQLite data version on each search, and invalidates the cache on every local write. A cross-process write changes the data version. The 9.4 MB matrix is one resident copy, not one copy per query. The cache is capped at **64 MB**; a larger shard falls back to the old bounded-block reader, so a 262k-row store does not take about 402 MB.

The stage is used by the live `vector_first` path. It is not an extra index file to rebuild; it is a read view of the same append-only shard.

## 4. TinyBERT top-10 after the stage

The arm is the S10 near-winner: take the top 10 of the `vector_first` result, score them with `ms-marco-TinyBERT-L-2-v2` int8 on CPU, keep the new order for those 10, and leave positions 11–20 unchanged. No model ran on the card. The candidate stage was the cached exact matrix.

Quality is stable in every run:

| Set | R@5 | R@20 |
|---|---:|---:|
| Same words | **94%** (47/50) | **96%** (48/50) |
| Different words | **58%** (29/50) | **64%** (32/50) |

Against the control, same R@5 rises **88 → 94**, different R@5 rises **52 → 58**, same R@20 stays **96**, different R@20 stays **64**. The quality gate passes. The gains are three questions in each half, not one.

Latency does not hold:

| Run | ONNX threads | Median ms | p95 ms | Gate |
|---|---:|---:|---:|---|
| 1 | default (8) | 139.458 | **203.266** | pass |
| 2 | default (8) | 149.626 | **249.953** | pass at the edge |
| 3 | default (8) | 152.690 | **281.115** | fail |
| 4 | 2 | 147.839 | **286.332** | fail |
| 5 | 2 | 141.154 | **232.374** | pass |
| 6 | 1 | 173.362 | **308.139** | fail |
| 7 | 1 | 154.447 | **286.415** | fail |

**3 of 7 runs pass; 4 fail.** The best run is **139.5 / 203.3 ms**; the worst is **173.4 / 308.1 ms**. The best 2-thread run is **141.2 / 232.4 ms**; the other 2-thread run fails p95 by **36.3 ms**. The median passes in 4 of 7, and p95 is the gate.

The cause was ONNX thread contention. TinyBERT inference alone measured **207.9 ms p95 with 8 threads**, **25.2 ms p95 with 2 threads**, and **39.9 ms p95 with 1 thread**. The 2-thread setting is the best implementation, but the whole search still has p95 outliers from query embedding, lexical search and the machine load. The candidate stage removed the vector scan cost; it did not make the reranker stable.

**Decision: no reranker is adopted.** The arm is rejected for p95, not quality. The fixed gate was not moved after the result. The rejection is recorded in `paraphrase_arms_100.json`.

## 5. What changed

- `bubba/cognition/memory/embeddings.py`: `VectorIndex` has a cached exact matrix and metadata; local writes invalidate it; `matrix_cache_enabled` keeps the old path for a controlled comparison. The resident cache is capped at **64 MB**; larger shards fall back to the bounded-block reader.
- `scripts/freeze_real_questions.py`: can freeze a named source to a named output and records its length bucket and multi-gold flag.
- `scripts/measure_vector_stage.py`: exact shard, cached matrix and IVF evidence.
- `scripts/measure_paraphrase_arms.py`: named frozen/output files, exact-path switch and ONNX thread control.
- `scripts/finalize_paraphrase_100.py`: validates 100 rows per arm and writes the decision.
- `tests/test_memory_paraphrase_100.py`: set shape, gold ids, and result schema.
- `tests/test_memory_index.py`: cache equals the shard and sees new writes and deletes.

No serving or site file was changed. No production reranker was enabled. `configs/memory-real.json` still selects `vector_first`.

## 6. Tests

| Check | Result |
|---|---:|
| `tests/test_memory_index.py` | **15 passed** |
| `tests/test_memory_paraphrase_100.py` | **3 passed** |
| `test_memory_real_store.py` + `test_memory_fusion.py` + `test_memory_s3.py` | **18 passed** |

The full suite was not rerun. The focused tests cover the changed cache, the 100-row set, the gold ids and the result schema. The index test proves the cached result equals the old shard path, respects project scope, sees a write from another connection, and makes an upsert and a delete visible.

## 7. Limits and next work

- **The paraphrase gap is smaller but still open.** On 100 questions the control finds 52/100 different-word answers at 5 and 64/100 at 20. The reranker would move that to 58/100 and 64/100, but its p95 is not stable.
- **Do not adopt the reranker without a stable p95.** The 2-thread version is the best candidate; it needs a quieter CPU or a cheaper inference path before it can pass every repeat.
- **IVF is not the answer at this size.** It is faster in its own timer but loses exact neighbours. A graph index may become useful at a much larger record count; it is not proved here.
- **The small model rewrite is still not measured.** There is no generator in the CPU path and no model was loaded on the card.
- **The 100-question set is one set.** It has 37 short, 38 long and 21 two-record questions; it is stronger than 40, but it is not a random sample of all possible questions.

Linked: [[S10 Paraphrase Retrieval 2026-12-12]], [[S7 Chunk Rule 2026-12-12]], [[Retrieval]], [[30 Memory]], [[60 Testing]].
