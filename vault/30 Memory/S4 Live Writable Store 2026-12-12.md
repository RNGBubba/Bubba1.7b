---
title: S4 Live Writable Store
tags: [memory, live-store, bge, vector-first, write, forget, capacity, s4]
status: in progress
updated: 2026-12-12
---

# S4 Live Writable Store

> **S5 update (2026-12-12):** the capacity table in section 6 is corrected and the withdrawn one-add numbers are removed. The duplicate BGE class, the end-to-end `evaluate_s3` adoption test and the orphan shard bytes are closed with tests. S5 adds the separate real content store, the 40 real questions, the restart and serving proofs and the BGE readiness probe. See [[S5 Real Content Memory 2026-12-12]].

S4 fixes the wrong-home failure from S3, makes BGE the live embedder, adopts the fusion rule that wins on the R@20 gate, and proves that the live store can take a record and lose one. It also measures capacity at 222 and 2,000 records. Expansion and the reranker stay off.

## 1. The store is in v2

The live store is:

- `E:/BubbaAIv2/store/memory.sqlite3`
- `E:/BubbaAIv2/store/vectors/bge-small-en-v1.5/vectors.f32`

The one config value that names it is **`memory_root`** in `configs/serving-llamacpp.json`, set to `E:/BubbaAIv2`. `MemoryReader` appends `store/memory.sqlite3`; no second live path exists in memory code. `configs/memory.json` chooses the embedder and fusion; it does not choose another store. `configs/memory-eval.json` is evaluation-only and derives its read-only source from the same `memory_root`; it no longer names a second live path.

Before the move, a verified backup was written to `E:/BubbaAIv2-backups/slot-2/live-store/20261212-044641`. It is `ok`: 222 `memory_record`, 222 BGE rows, 444 total vector rows, no WAL left beside it, raw archive 1,105,920 bytes.

The old store was **copied**, not deleted. The old tree still holds `E:/BubbaAI/store/memory.sqlite3` and its BGE shard. It is mrbubba's fallback decision; this pass did not write or remove it.

| Check before the move | Old tree | v2 copy |
|---|---:|---:|
| `memory.sqlite3` sha256 | `304bcb169daa33ab845e29ee2b1edbb57c19f502899d457d6ef9be7ce2c1e4a9` | `304bcb169daa33ab845e29ee2b1edbb57c19f502899d457d6ef9be7ce2c1e4a9` |
| BGE shard sha256 | `a85bb49fe29654edbf24aaee2a584ad7a387ba05af406c223e3183a1c50ab194` | `a85bb49fe29654edbf24aaee2a584ad7a387ba05af406c223e3183a1c50ab194` |
| Active records | 222 | 222 |
| BGE rows | 222 | 222 |
| BGE shard bytes | 340,992 | 340,992 |

The v2 BGE evaluation ran on a snapshot of the v2 store: **222-record index, 141/141 store-word questions @20, 0 failures, `S0-SEM-038` rank 1**. The snapshot source hash is `304bcb…`.

After the live write/forget proof, the v2 DB sha256 is `4adf555562e1065213b997c772cd8d0f08245fd2fbbb64a33c9d4d4a6289ee5a`, with WAL 0. The active count is still 222; the one extra row is the proof tombstone. The BGE shard is still 340,992 bytes and sha256 `a85bb…` after compaction. The old DB remains `304bcb…`; the old store has WAL 0 and shm 32,768 bytes.

## 2. BGE and vector-first

BGE is the live embedder: `bge-small-en-v1.5`, 384 dimensions, through FastEmbed/ONNX on CPU. `MemoryConfig.from_paths` reads `configs/memory.json`; `get_embedder` loads BGE lazily. The hash embedder remains registered for isolated tests and for a root with no memory config.

The same 222-record BGE index was run on `questions.jsonl` (141 retrieval questions) and `questions_paraphrase.jsonl` (40 questions):

| Arm | Store R@5 | Store R@20 | Store MRR | Para R@5 | Para R@20 | Para MRR |
|---|---:|---:|---:|---:|---:|---:|
| Safe, BGE 222 | 99.29% | 100.00% | 0.8853 | 27.50% | 35.00% | 0.2363 |
| Conditional, BGE 222 | 99.29% | 100.00% | 0.8853 | 37.50% | 70.00% | 0.3140 |
| **Vector first, BGE 222** | **97.16%** | **100.00%** | **0.8731** | **42.50%** | **77.50%** | **0.3343** |

**Vector-first is adopted.** Store R@20 ties at 100%; paraphrase R@20 rises from 70% to 77.5%. The accepted gate was R@20 on both sets. The cost is 2.13 store R@5 points and 0.0122 store MRR; that is the trade-off, not a hidden win. If store R@5 becomes the gate, conditional is the arm to restore.

`Retriever.search(..., fusion="vector_first")` puts the vector top 20 first, then appends the keyword top 20 and the safe list that are not already present. Nothing from the top-20 lists is dropped; the first `limit` is the ranked top-k.

Expansion and the reranker are still off. S3 measured PRF expansion at 35/77.5 against 42.5/77.5, 3.3× slower; the reranker loses paraphrase R@5 and MRR and exceeds the latency budget.

## 3. The store is writable

`MemoryFabric.observe` now accepts a caller `record_id` and a `source` label. It writes the raw text, the record row, the keyword `doc` row and the BGE `vector_entry` in one transaction. It returns `created: true` only after both `doc` and `vector_entry` are present. A vector exception raises `MemoryWriteError` naming the stage, and the transaction rolls back the keyword and record rows. The raw pending file is removed by the transaction's rollback path.

**Live proof** (`scripts/verify_memory_write.py`, S1 venv, v2 store):

- id `rec_runtime_proof_20261212T105321Z`, kind `semantic`, source `live-runtime-proof`.
- The unique phrase was the **top hit** for `ORION-9274 glass ferry pier nine`.
- The top hit had **both** `lexical` and `vector` channels.
- The `doc` row and `vector.entry` row both existed before success.
- Unconfirmed `forget` raised `PermissionError`; the vector row stayed.
- Confirmed `forget` removed the vector entry; a search did not return the id.
- `vector.compact()` changed the BGE shard from **223 to 222** rows.
- Active records after cleanup: **222**; all records: **223** (the cleared tombstone).

The result file is `data/eval/memory/write_proof.json`.

**Half-write test:** `tests/test_memory_writable.py` injects a `vector.upsert` failure. The call raises `MemoryWriteError`; the record, `doc` row, vector entry and lexical hit are all absent. The test is one of the 7 writable/confirmation tests.

## 4. Duplicate rule from the data

The 222 active records contain **0 exact duplicate content-hash groups**. At the 0.9 near threshold the detector finds **4 near-copy pairs** (three at 0.909, one at 1.0). Auto-merging near copies would silently collapse distinct facts, so the write rule is **exact-text reuse**:

- Same normalized text twice: returns the existing id with `created:false, duplicate:true`; no second record.
- Two records that differ by one word: both created; the new one is not merged. The test uses `06:15` against `06:20` and confirms 2 records, different ids and the changed record as the top hit.

The near detector can still record a relationship when it sees one; it is not the write gate.

## 5. Forget requires confirmation

`MemoryFabric.forget(..., confirm=True)` refuses any missing or false confirmation with `PermissionError` and deletes nothing. The live proof exercised the refusal and then the confirmed delete.

The surfaces:

- CLI: `bubba memory forget <id> --yes`; without `--yes` it exits 2 without opening the store.
- MCP: `memory_forget` requires `confirm`; a missing or false value returns an error.
- Site: the Memory page has no delete control today. The memory side refuses unconfirmed deletes, but a site button that asks before calling the tool is a site-owner item; this pass did not touch the site.

Confirmed forget removes the record from keyword, vector, graph and evidence packs, and purges unreferenced raw bytes. The vector shard's dead row remains until compaction; the proof compacted it.

## 6. Capacity, corrected 2026-12-12

**The first table was measurement error and is withdrawn.** It timed one add at each size after no warm-up. The 222 add paid the first BGE load; the 2,000 add did not. That is why the 2,001st add looked faster than the 223rd. An insert cannot get faster because more records exist. The corrected run warms the encoder and the search path, does **50 real adds** at each size, and reports the median and p95. Search is measured at the stated size before the adds. The 222 and 2,000 stores are real-content prefixes; the 10,000 store is a copy of the built real store. Temporary copies were deleted.

| Store state | Active records | BGE rows | Store bytes | Add median | Add p95 | Search median | Search p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 222 | 222 | 222 | 1,418,317 | **126.7 ms** | 532.3 ms | **13.5 ms** | 43.6 ms |
| 2,000 | 2,000 | 2,000 | 10,952,781 | **99.7 ms** | 149.9 ms | **22.0 ms** | 25.9 ms |
| 10,000 | 10,000 | 10,000 | 53,768,269 | **105.6 ms** | 171.1 ms | **75.7 ms** | 94.3 ms |

All 50 adds at each size created a record: after the adds the counts were **272**, **2,050** and **10,050**. Search uses the 40 real questions. The add path is the normal `observe` path and includes the BGE encode, raw write, keyword row and vector row. The 222 p95 is a real 532.3 ms outlier, not hidden; its median is 126.7 ms. The 10,000 search is the cost of scoring the 15.36 MB BGE shard; it is the number that grows with the index. The 10,000 ingest took **464.5 s**; the 2,000 prefix took 75.2 s and the 222 prefix 13.8 s. Result file: `data/eval/memory/real_capacity.json`; command `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/measure_real_capacity.py`.

The shape is now honest: at 10,000 records a search is about 5.6× the 222-record search, while an add is nearly flat. The earlier 230.8/175.8 ms pair is not used in any plan.

## 7. Serving proof

Started with the S1 venv (it has FastEmbed/ONNX):

```text
<S1 venv>/Scripts/python.exe -m bubba.serving --engine llamacpp \
  --config configs/serving-llamacpp.json --port 8090
```

`/health` returned:

- `status: ok`
- `memory: true`
- `memory_root: E:\BubbaAIv2`
- `memory_db: E:\BubbaAIv2\store\memory.sqlite3`
- `memory_available: true`
- `memory_reason: ""`
- model load: 4.052 s

**Lighthouse question:** “What is the lighthouse access code? Name the record id you used.”

Answer: **“I do not know. The provided records only mention project code name ‘Blue Heron 42’ … but none contain a lighthouse access code.”** The v2 store has no lighthouse record; the model did not invent one. The five records used were the Blue Heron records.

**Store question:** “What is my project code name? Name the record id you used.”

Answer: **“The project code name is ‘Blue Heron 42’ from record rec_5094f082b7d52a80 …”** `bubba_memory.sourced` was `true`; six records were used, one was left out for the 3,000-character budget.

The proof files are `data/eval/memory/health_v2.json` and `data/eval/memory/serving_proof_final.json`.

**Open serving dependency:** the site's current launcher uses `trainer_python` (`E:/BubbaAI/.venv`, Python 3.15), which has **no FastEmbed**, and `onnxruntime` has no wheel for Python 3.15. The S1 proof is real, but a site-started server with that interpreter will fail memory search when it asks BGE. The serving/site owner must launch this path with the S1 venv (or a Python 3.12 environment with FastEmbed), or the site must add a dedicated serving interpreter. The current `/health` calls `MemoryReader.check()`, a search, so it is stronger than the old file check; the first chat search is still where a missing FastEmbed environment fails. The memory-side readiness probe is the explicit call a route should use.

The server was stopped after the proof: port 8090 no longer listens, no `llama-server` remains, and the card returned to 187 MiB.

## 8. Tests

- Scoped memory suite (7 files, no S1/S2/S3/rows): **80 passed** in 28.86 s; it includes the 8 writable/confirmation tests and the vector-first fusion test.
- `tests/test_memory_s3.py`: **7 passed**; the real `Retriever`/`run_questions` test drives `evaluate_s3` and the report-wiring test covers the arm field.
- S1: **5 passed** in 41.26 s; S2: **8 passed**; real-store: **2 passed**; readiness: **2 passed**.
- `tests/test_store_guard.py`: **6 passed** after `python -m bubba` was made to work; site path guard: **2 passed**.
- The full project suite was not rerun.

## 9. Review and S5 closure

Fixed after the original review:

- The 2,000 add was labelled as the 2,001st record while 2,000 existed. S5 removed that table for the corrected 50-add table in section 6.
- `configs/memory-eval.json` no longer names a second live path; the evaluator derives the read-only source from `memory_root`.
- Writes use `embed_documents`; search uses `embed_query`; a fallback keeps hash-only embedders working.
- The half-write suite now fails after the shard append as well as before it.
- MCP and CLI confirmation refusals are tested, not only coded.
- The stale `write_proof.json` store-size field and the obsolete truncated serving proof are removed; the S2/S3 live-default lines point at S4.

Closed in S5 (each with a test):

- **Duplicate BGE class:** `memory_s1.BgeEmbedder` is the live class; `test_s1_uses_the_live_bge_class_not_a_second_copy` passes.
- **End-to-end S3 adoption:** `evaluate_s3` reports `adopted_arm`; the end-to-end test passes.
- **Orphan shard bytes:** `observe` truncates the shard on a vector failure; the post-append test expects 0 rows and 0 bytes. `python -m bubba` now works for the store-guard tests.

Still open, outside the memory-only boundary:

- **Site serving environment (blocking integration).** The site launcher may pick Python 3.15 without FastEmbed. The S1 serving proof is real, but a site-started server needs Python 3.12/FastEmbed or a route that calls the memory readiness probe.
- **Site delete confirmation (blocking spec item).** The site has no memory-delete route or button, so it cannot ask. The memory side refuses unconfirmed deletes; the site control is owned by the site.
- The full project suite was not rerun; the S5 scoped 80, S1 5, S2 8, S3 7, real-store 2, readiness 2 and store guard 6 are the test evidence.

## 10. Decisions for mrbubba

1. **Old copy:** keep or remove `E:/BubbaAI/store`? The v2 copy is verified; this pass did not delete the old tree.
2. **Vector-first trade-off:** adopted on the R@20 gate. It loses 2.13 store R@5 points and 0.0122 store MRR; if R@5 matters more, restore conditional.
3. **Site serving engine:** the site launcher must use a Python 3.12/FastEmbed environment for BGE, or live memory search fails. This is an integration choice, not a memory-code change.
4. **Site delete:** the Memory page has no delete button, so the “site asks before it deletes” half is still open for the site owner; the memory side already refuses unconfirmed deletes.

## 11. Files

- `bubba/cognition/memory/embeddings.py` — live BGE embedder, lazy load, E: cache.
- `bubba/cognition/memory/config.py` — live `embedder`/`fusion` from `configs/memory.json`.
- `bubba/cognition/memory/records.py` — caller record id.
- `bubba/cognition/memory/api.py` — source/id write, both-arm verification, `MemoryWriteError`, confirmed forget.
- `bubba/cognition/memory/retrieval.py` — `vector_first`, live config fusion.
- `bubba/cli.py`, `bubba/cognition/memory/mcp_server.py` — confirmed forget and write id/source.
- `configs/memory.json`, `configs/memory-eval.json`, `configs/memory-real.json`.
- `scripts/verify_memory_write.py`, `scripts/measure_real_capacity.py`, `scripts/build_real_memory.py`, `scripts/eval_real_memory.py`, `scripts/prove_memory_restart.py`, `scripts/prove_memory_readiness.py`, `scripts/prove_real_serving.py`.
- `tests/test_memory_writable.py`, `tests/test_memory_fusion.py`, `tests/test_memory_real_store.py`, `tests/test_memory_readiness.py`.
- `data/eval/memory/results_s3_vector_first.json`, `write_proof.json`, `real_store.json`, `real_capacity.json`, `real_questions.json`, `real_recall.json`, `restart_proof.json`, `real_answer.json`, `readiness_proof.json`, `health_v2.json`, `serving_proof_final.json`.
- `real-store/store/memory.sqlite3` (separate real content store).

Linked: [[30 Memory]], [[S3 Conditional Fusion, Live 49 and Expansion 2026-12-12]], [[Retrieval]], [[Store Layout and Honesty]].
