---
title: S13 Write Path and Search Levers 2026-12-12
tags: [memory, crud, latency, search, batch, s12, open]
status: open
updated: 2026-12-12
---

# S13 Write Path and Search Levers

S13 asks whether add, edit and delete can be faster without changing an answer. The first measured result is that the search stage is already cheap; the writes were the slow path. One batch write path is adopted. Every approximate search lever is rejected because it changed the exact top-20 set.

## 1. Backup and privacy re-pin

The store was backed up before the measurements to `real-store/backup-before-s12.sqlite3`, SHA-256 `b887be6d…`, identical to the store. The public test files now use `mrbubba` instead of the private first name. The S10 and S11 frozen files were re-pinned on **2026-12-12**; question text and gold ids are unchanged. History was not rewritten.

## 2. Baseline

The real store has **6,103** records. Search was read-only. Writes ran on a copy of the real store, so the evidence store was not changed.

| Path | Count | Median | p95 |
|---|---:|---:|---:|
| Search, total | 30 | **43.1 ms** | **49.8 ms** |
| - query embedding | 30 | 7.2 ms | 11.3 ms |
| - exact vector compare | 30 | 3.7 ms | 5.4 ms |
| - SQLite read (FTS + records) | 30 | 12.2 ms | 25.1 ms |
| - rerank | 30 | **0.0 ms** | **0.0 ms** |
| One add, end to end | 5 | **144.1 ms** | 256.3 ms |
| One edit through supersede | 1 | **126.3 ms** | 126.3 ms |
| One delete | 1 | **10.4 ms** | 10.4 ms |
| 50 adds, one by one | 50 | 163.4 ms each | **9.455 s total** |
| 50 edits, one by one | 50 | 54.6 ms each | **3.324 s total** |

No reranker is installed on the production path, so the rerank share is zero. The SQLite read share covers FTS search and the bulk record fetch. The total is larger than the three shares because it also includes fusion and procedure checks.

## 3. After the one adopted change

`MemoryFabric.add_many` and `edit_many` use one transaction, one document-encoder batch and one `VectorIndex.upsert_many` append. WAL was already on for the store.

| Path | Before | After | Result |
|---|---:|---:|---:|
| Search total | 43.1 / 49.8 ms quiet; 67.9 / 157.7 ms saved re-run | 41.6 / 56.9 ms | no search code changed; CPU noise |
| One add | 144–198 ms | 155 ms | no gain; single-add path unchanged |
| One edit through supersede | 126–223 ms | 101 ms | noise; no code adopted |
| One delete | 12.7 ms | 12.8 ms | no code adopted; unchanged |
| **50 adds** | **9.455 s** | **3.867 s** | **59.1% lower** |
| **50 edits** | **3.324 s** | **0.710 s** | **78.6% lower** |

Earlier runs gave 6.631 → 4.402 s for 50 adds and 2.424 → 0.318 s for 50 edits. The direction held; the CPU load moved the absolute numbers. The write batch is the only adopted speed change. The batch add still writes one raw file and one fsync per record. Removing that barrier is not adopted because it weakens crash durability.

**Quality.** Search quality was measured on the 100-question frozen set before and after the write work: same words **88% / 96%**, different words **52% / 64%** at R@5 / R@20. The batch write path does not touch the search code, and the same exact top-20 sets remain.

## 4. Search levers, one at a time

The exact vector stage is **0.213 ms median / 0.378 ms p95** for the raw matrix product. A lever is rejected if any of the 100 top-20 answer sets changes.

| Lever | Top-20 sets changed | Exact recall | Vector time | Decision |
|---|---:|---:|---:|---|
| Contiguous matrix | 0 | 100% | 0.213 / 0.378 ms | Already in place |
| int8, shortlist 100, exact rescore | **100/100** | 0% | 3.817 / 5.839 ms | Rejected: loses answers and is slower |
| int8, shortlist 200, exact rescore | **100/100** | 0% | 3.683 / 5.658 ms | Rejected: same |
| 256 dims | **99/100** | 1% | 0.338 / 1.129 ms | Rejected |
| 192 dims | **100/100** | 0% | 0.256 / 0.632 ms | Rejected |
| 128 dims | **100/100** | 0% | 0.138 / 0.331 ms | Rejected |
| Keyword prefilter 100 | **95/100** | 5% | 20.1 / 26.8 ms | Rejected: loses answers and is slower |
| Keyword prefilter 200 | **93/100** | 7% | 21.0 / 26.3 ms | Rejected: same |
| Embed off the add path | — | — | — | Rejected: an add could be invisible or lost; no answer-preserving proof |

The int8 scan was timed with an int32 accumulator; the first draft used int8 multiplication and overflowed, so that draft was discarded. Even with the correct scan it was slower than the exact matrix and changed every top-20 set. Fewer dimensions save 0.04–0.08 ms and lose almost every exact answer. The keyword prefilter adds a SQLite round trip and loses most vector-only answers.

## 5. Decision

**Adopted:** one-transaction `add_many` / `edit_many` with one vector append. **Rejected:** int8 candidates, fewer dimensions, keyword prefilter, off-request embedding, and the unproven delete query narrowing. Single add, single edit and delete have no adopted speed change.

## 6. Evidence and tests

| File | Contents |
|---|---|
| `data/eval/memory/crud_baseline.json` | Baseline search split and write timings |
| `data/eval/memory/crud_after.json` | Batch API write timings |
| `data/eval/memory/crud_search_before.json` | Read-only baseline run; its 67.9/157.7 ms is the under-load re-run |
| `data/eval/memory/crud_search_after.json` | Read-only search after the code change |
| `data/eval/memory/search_levers.json` | Exact recall and timing for every search lever |
| `scripts/measure_memory_crud.py` | Baseline and batch comparison |
| `scripts/measure_search_levers.py` | Exact-top-20 lever comparison |

Tests cover batch add/edit and both arms. The full focused group is recorded in [[60 Testing]]. The public-tree guard passes the current private-name test but still fails on the old commit history that contains the private name, and on one unrelated performance paragraph in the serving section of `README.md`. The history rewrite belongs to Chat 1.

Linked: [[30 Memory]], [[Retrieval]], [[S11 100-Question Paraphrase and Index 2026-12-12]], [[60 Testing]].
