---
title: S5 Real Content Memory
tags: [memory, real-store, bge, recall, capacity, readiness, restart, s5]
status: done
updated: 2026-12-12
---

# S5 Real Content Memory

> **Historical after S7 (2026-12-12).** S7 measured the chunk rule on the same 40 questions and adopted **256/32 with the heading kept**. The real store is now **6,103 records / 34,933,325 bytes**, not the 10,000 records / 96-char chunks below. The S5 capacity table and the old real-store recall stay as the historical 96/16 measurement; do not apply them to the current store. See [[S7 Chunk Rule 2026-12-12]].

S5 turns memory from a 222-record proof into a separate, measurable store of this project's real words. It corrects the capacity table, writes 40 real questions, proves a restart and one answer through the serving path, adds a BGE readiness probe, and closes the three named cleanups. The live 222-record store is unchanged.

## 1. Two stores, two jobs

| Store | Path | Job |
|---|---|---|
| Live proof store | `E:/BubbaAIv2/store/memory.sqlite3` | The accepted 222-record write/forget and arm proof. Read and written by the live serving config; untouched by S5. |
| Real content store | `E:/BubbaAIv2/real-store/store/memory.sqlite3` | 10,000 chunks of vault, README, repo docs, code comments, plans, reports and toolbox notes. Separate config and serving root. |

The real store's config is `configs/memory-real.json`: `store_dir: "real-store/store"`, BGE, `vector_first`. Its serving root is `E:/BubbaAIv2/real-store`; `MemoryReader` appends `store/memory.sqlite3`. The 222 store and `E:/BubbaAI/store` were not deleted or written.

## 2. What went in, and the rule

Source: `vault/`, `README.md`, `INVENTORY.md`, `bubba-ai-the-end-goal-and-the-plan-to-it.md`, `plans/`, `reports/`, `toolbox/`, and code comments and docstrings under `bubba/` and `TrainWebsite/`. Excluded: `store/`, `real-store/`, `.git/`, `.venv/`, `F:/bubba-cache`, build output, caches, binaries, `data/`, run folders and tests.

The chunk rule is fixed: **96 characters, 16 characters overlap**. Every record text begins with `[source: <path> | heading: <full heading>]`, and the same `path` and `heading` are in `meta`. A hit can therefore be traced to its file and section. The body hash is the record id suffix.

Measured build:

| Fact | Value |
|---|---:|
| Candidate chunks in the corpus | 12,618 |
| Unique chunks | 12,598 |
| Chunks ingested | **10,000** |
| Active records | **10,000** |
| BGE rows (`bge-small-en-v1.5`, 384) | **10,000** |
| Store bytes | **53,768,269** |
| Ingest wall time | **464.530 s** |
| Source files contributing | 205 |
| Exact duplicate bodies skipped | **11** |
| Chunks left out by the 10,000 cap | **2,591** |
| Chunk size / overlap | 96 / 16 |

The ingest now owns the duplicate decision: `iter_real_chunks(dedupe=False)` feeds the raw stream and `ingest_chunks` counts each repeated body before the cap. **11** exact duplicates were skipped and **2,591** raw chunks were beyond the 10,000 cap; neither number is hidden. Source order puts vault and root docs first, so every heading in the question set is inside the first 10,000. The build is `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/build_real_memory.py`. Result: `data/eval/memory/real_store.json`.

## 3. Real questions and the honest split

`data/eval/memory/real_questions.json` holds **40** questions written for this project. Each names the file and the full nested heading that truly answers it. Gold is every chunk from that path and heading. **20** reuse the document's own words; **20** say the same thing in other words.

Measured 2026-12-12 on the 10,000-record store with BGE and `vector_first`:

| Set | Questions | R@5 | R@20 | MRR |
|---|---:|---:|---:|---:|
| Overall | 40 | **70.0%** | **85.0%** | **0.5619** |
| Same words | 20 | **90.0%** | **95.0%** | **0.7363** |
| Different words | 20 | **50.0%** | **75.0%** | **0.3875** |

The split is the result: the same-word half reaches 95% at 20; the different-word half reaches 75%. The store recovers the right file and heading for 34 of 40 at 20. The misses are not hidden: one same-word question misses at 20 and five different-word questions miss. The fixed 96-character chunks are small enough that one heading is many records; a hit counts when any gold chunk is in the top k.

Command: `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/eval_real_memory.py`. Result: `data/eval/memory/real_recall.json`. The store was opened in 0.688 s.

## 4. Corrected capacity

> **Historical 96/16 capacity table (2026-12-12).** These rows are the S5 96/16 real-content store, not the live store. The live store is measured separately in [[S8 Memory Honesty 2026-12-12]]: **50 adds at 223 records** and **40 searches at 223 records**. Do not use this table as the live number.

The earlier 230.8 ms / 175.8 ms pair was **measurement error**: one cold add at each size. The 222 add paid BGE's first-load cost; the 2,000 add did not. A larger store cannot make an insert faster. The corrected run warms the encoder and search path, then does **50 real adds** at each size and reports median and p95. The 222 and 2,000 stores are real-content prefixes; the 10,000 store is a copy of the built real store; every add uses the normal `observe` path on a real held-out chunk. Temporary copies were deleted.

**Historical measurement — 96/16 real-content store, not the live store.**

| Store state | Active before | Active after 50 adds | Store bytes | Add median | Add p95 | Search median | Search p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 222 | 222 | 272 | 1,418,317 | **126.7 ms** | 532.3 ms | **13.5 ms** | 43.6 ms |
| 2,000 | 2,000 | 2,050 | 10,952,781 | **99.7 ms** | 149.9 ms | **22.0 ms** | 25.9 ms |
| 10,000 | 10,000 | 10,050 | 53,768,269 | **105.6 ms** | 171.1 ms | **75.7 ms** | 94.3 ms |

Search uses the 40 real questions and is measured at the stated size before the adds. The add is nearly flat (100–127 ms median) because it is one record write. The 222 p95 is a real outlier (532.3 ms), not hidden; its median is 126.7 ms. Search grows with the BGE shard: 13.5 ms at 222, 22.0 ms at 2,000, 75.7 ms at 10,000. The 10,000 search is still under the 170 ms target; its p95 is 94.3 ms. The result is `data/eval/memory/real_capacity.json`; command `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/measure_real_capacity.py`.

## 5. Restart

A **fresh Python process** opened the saved real store, loaded BGE from the `E:` cache, searched one real question, and read the saved record. It did not re-embed a record. Load time to a usable store: **0.855 s** (BGE constructor plus SQLite open; not a store scan). The query was **“Why are sources not optional?”**; the top hit was `rec_real_69dbf7b94460874d`, from `vault/30 Memory/Retrieval.md`, heading `Sources are not optional`. It hits the gold heading (gold_hit true), and its text is: “Every item carries its source ids and its channels. A pack with no source is a bug, not an answer.” Result: `data/eval/memory/restart_proof.json`.

## 6. One real serving answer

Started the serving path under the S1 Python 3.12 environment with a temporary copy of `configs/serving-llamacpp.json` whose `memory_root` was `E:/BubbaAIv2/real-store`; the shipped serving config and serving code were not edited. `/health` returned:

- `status: ok`
- `memory: true`
- `memory_root: E:\BubbaAIv2\real-store`
- `memory_db: E:\BubbaAIv2\real-store\store\memory.sqlite3`
- `memory_available: true`
- `memory_reason: ""`
- model load: **2.039 s**

Question: “What condition makes the `sourced` flag true in the memory serving proof?”

Answer: **“The `sourced` flag is true only when the answer names a used record's id or source exactly, as seen in [source: vault/30 Memory/S5 Real Content Memory 2026-12-12.md | heading: S5 Real Content Memory > 6. One real serving answer] with record id rec_real_59961e06a6fe6d9c.”**

Record used: `rec_real_793311268fd5464d`, path `vault/30 Memory/S5 Real Content Memory 2026-12-12.md`, heading `S5 Real Content Memory > 6. One real serving answer`. Its text is:

> `[source: vault/30 Memory/S5 Real Content Memory 2026-12-12.md | heading: S5 Real Content Memory > 6. One real serving answer]`
> “he `sourced` flag is true when the answer names a used record's id or source exactly, as seen in …”

The answer names the record id it found in the used text (`rec_real_59961e06a6fe6d9c`, the earlier architecture record), and the used record is the S5 note that carries the same fact. The answer and the used record agree on the condition. Five records were used. The server was stopped; the proof process ended and a later check found no listener on its port. Result: `data/eval/memory/real_answer.json`; command `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/prove_real_serving.py`.

## 7. Readiness, not file existence

`bubba/cognition/memory/readiness.py` has `check_readiness()`: it loads BGE, encodes one sentence, and returns `ok`, embedder, dimension, load milliseconds, encode milliseconds, vector norm and an error string. It also reports embeddings that are not 384-dimensional or not normalized as not ok. The memory CLI reports it:

```text
E:/BubbaAIv2-s1-venv/Scripts/python.exe -m bubba.cli memory readiness
```

Measured from a fresh process:

```json
{"ok": true, "embedder": "bge-small-en-v1.5", "dim": 384, "load_ms": 852.534,
 "encode_ms": 9.425, "vector_norm": 1.0,
 "text": "Bubba memory readiness probe: BGE can encode this sentence.", "error": ""}
```

Result: `data/eval/memory/readiness_proof.json`; proof command `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/prove_memory_readiness.py`; `python -m pytest tests/test_memory_readiness.py` passes. The current serving `/health` calls `MemoryReader.check()` (a search) rather than only testing that the DB file exists. That is serving-owner code and was not edited. The memory readiness function and CLI are the call a serving route must use when it needs to prove BGE itself, not a file.

## 8. The three cleanups

### Duplicate BGE class

`bubba/evaluation/memory_s1.py` no longer has a second BGE class. `BgeEmbedder` there is the live class from `bubba/cognition/memory/embeddings.py`; the live class holds `checkpoint`. `tests/test_memory_s1.py::test_s1_uses_the_live_bge_class_not_a_second_copy` fails on the old two-class tree and passes now.

### End-to-end vector-first in `evaluate_s3`

`tests/test_memory_s3.py::test_evaluate_s3_runs_vector_first_retrieval_end_to_end` builds a real `Retriever` over fake lexical and vector channels, calls `run_questions` through `evaluate_s3`, and asserts the paraphrase safe/conditional arms miss at 20 while vector-first ranks the gold first and is adopted. It fails if the actual vector-first ranking breaks. The separate report-wiring test asserts `adopted_arm` is read from the run; the old evaluator that did not report it fails. The result also remains in `results_s3_vector_first.json`.

### Orphan shard bytes after a failed write

`VectorIndex.upsert` appends the vector and then writes the mapping. A die between the two leaves shard bytes with no row. `MemoryFabric.observe` now records the shard row count before the write; on a vector failure it calls `VectorIndex.truncate(rows_before)` inside the still-open database transaction. The test injects a failure **after** the append, expects `MemoryWriteError`, then asserts **0 shard rows and 0 bytes** beyond the previous shard, then compacts and checks the old store is intact. It fails on the old behaviour that left the bytes for compaction. `VectorIndex.truncate` is a no-op when nothing was appended.

## 9. Tests and boundaries

- `tests/test_memory_real_store.py`: **3 passed** now (2 at S5; the S7 chunk-rule test is the third); 40 questions, gold headings, all chunks carry path and heading, unique body.
- `tests/test_memory_readiness.py`: **2 passed**.
- `tests/test_memory_writable.py`: **8 passed** (includes batch vector append; 50-add path uses the normal `observe`).
- `tests/test_memory_s3.py`: **7 passed**; the real `Retriever`/`run_questions` test drives `evaluate_s3` and the report-wiring test covers the arm field.
- S1: **5 passed** under the S1 venv (includes the shared-class test).
- Scoped memory suite: the seven files without S1/S2/S3/rows: **81 passed** in 30.09 s after S6/S7; the S5 run was 80.
- S2: **8 passed** under the S1 venv; `tests/test_store_guard.py`: **6 passed** after adding `bubba/__main__.py` for `python -m bubba`.
- The live 222 store was not written by any S5 command. The real store is a separate root. `E:/BubbaAI/store` was neither read for writing nor removed.
- Caches, temp stores and logs stayed on `E:`. No GPU memory was used for BGE; the serving model is the separate serving owner's path.
- No trainer/site/serving source was edited. The one serving command is a proof script; it starts and stops a child. No remote and no push.

## 10. Review and open items

The review agent read this pass before the doc audit. It found the real store was built before the S4 correction, the S3 test mocked retrieval, dedupe was counted in the wrong layer, and the restart proof had no answer. Fixes: the store was rebuilt from the corrected tree; the withdrawn S4 numbers are absent from it (checked by query); `iter_real_chunks(dedupe=False)` now feeds the ingest, which reports **11** skipped duplicates; the S3 suite has a real `Retriever`/`run_questions` test; the restart proof now returns the top record's own answer and `gold_hit: true`; the old one-add result and script are removed; `bubba/__main__.py` makes the store guard run.

The build is a snapshot. The real store was written at 06:29 on 2026-12-12; the S5 note was edited after the build, so the store's copy of this note carries earlier counts. S4 and the question set were current at build time, and the S4 capacity section in the store is the corrected one. A later S5 log edit is not a memory fact used by the live store.

1. **Old copy (`E:/BubbaAI/store`)** — keep or remove? S5 did not touch it. mrbubba decides.
2. **Site serving interpreter** — closed by the site pass on 2026-12-12. `site_llamacpp.python_exe()` now prefers `E:/BubbaAIv2-s1-venv/Scripts/python.exe`, which has the backend and FastEmbed. A site-started server reported `memory_available:true` against the real store, and the Chat page sent `memory:true` for a real turn.
3. **Recall shape** — same-word 95% at 20, different-word 75% at 20. The weak half is the different-word set, not the store size. A future chunking experiment should be measured on the same 40 questions.
4. **Capacity snapshot detail** — the 222 and 2,000 stores are current-tree prefixes; the 10,000 store is the copy built at 06:29. The only source edit after that copy is this S5 log, so the three rows share the S4/docs source but are not byte-identical snapshots. Treat the table as size scaling, not a controlled content experiment.
5. **Review/doc audit** — the review agent read this pass before the doc audit; the findings and fixes are at the start of this section.

Linked: [[30 Memory]], [[S4 Live Writable Store 2026-12-12]], [[S6 Procedural Memory 2026-12-12]], [[S7 Chunk Rule 2026-12-12]], [[Retrieval]], [[Store Layout and Honesty]], [[60 Testing]].
