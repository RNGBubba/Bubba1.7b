---
title: S4 Live Writable Store
tags: [memory, live-store, bge, vector-first, write, forget, capacity, s4]
status: in progress
updated: 2026-12-12
---

# S4 Live Writable Store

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

## 6. Capacity

Measured on a copy of the v2 store with the live BGE embedder, then deleted. Store bytes include database, raw files and vectors but exclude `backup-*`. The add-one path is the normal `observe` path; the middle fill to 2,000 used batched BGE encoding, not 1,778 timed writes.

| Store state | Active records | BGE rows | All vector rows | Store bytes | Add one while that state existed |
|---|---:|---:|---:|---:|---:|
| 222 | 222 | 222 | 444 | 4,460,954 | **230.8 ms** |
| 2,000 | 2,000 | 2,000 | 2,222 | 18,130,111 | **175.8 ms*** |

`*` The 2,000 add is the **2,001st** record, made while 2,000 records existed; the 2,000 row is the state before that add. The temporary copy was removed after the run. The one-time batch fill took 330.0 s. Result file: `data/eval/memory/capacity.json`.

The shape is linear enough for a year of small records: 2,000 records cost about 18 MB, and the add time did not grow from 222 to 2,000 in this run.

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

**Open serving dependency:** the site's current launcher uses `trainer_python` (`E:/BubbaAI/.venv`, Python 3.15), which has **no FastEmbed**, and `onnxruntime` has no wheel for Python 3.15. The S1 proof is real, but a site-started server with that interpreter will fail memory search when it asks BGE. The serving/site owner must launch this path with the S1 venv (or a Python 3.12 environment with FastEmbed), or the site must add a dedicated serving interpreter. `/health`'s file check would still say `memory_available:true`; the first chat search is where the failure appears.

The server was stopped after the proof: port 8090 no longer listens, no `llama-server` remains, and the card returned to 187 MiB.

## 8. Tests

- Scoped memory suite (7 files, no S1/S2/S3/rows): **80 passed** in 33.02 s; it includes the 7 writable/confirmation tests and the vector-first fusion test.
- `tests/test_memory_s3.py`: **5 passed** in 1.95 s with the S3/eval command; the S3/eval pair was **21 passed** overall.
- S1: **4 passed** in 40.60 s; S2: **8 passed** in 60.65 s; both on the current v2 config under the S1 venv.
- Site path guard: **2 passed** after the two memory scripts stopped hard-coding a drive.
- The focused 4-file run was 42 passed; the full project suite was not rerun.

## 9. Review

Fixed after the review:

- The 2,000 add is labelled as the 2,001st record while 2,000 existed; the capacity table says so.
- `configs/memory-eval.json` no longer names a second live path; the evaluator derives the read-only source from `memory_root`.
- Writes use `embed_documents`; search uses `embed_query`; a fallback keeps hash-only embedders working.
- The half-write suite now fails after the shard append as well as before it, and proves the mapping is gone and compaction removes the orphan.
- MCP and CLI confirmation refusals are tested, not only coded.
- The stale `write_proof.json` store-size field and the obsolete truncated serving proof are removed; the S2/S3 live-default lines point at S4.

Open after the review:

- **Site serving environment (blocking integration).** The site launcher picks Python 3.15 without FastEmbed; `/health` checks only that the DB file exists. A site-started server can say `memory_available:true` and then fail the first BGE search. This is outside the no-serving/no-site boundary. The fix is a Python 3.12 serving environment or an explicit BGE readiness probe owned by serving.
- **Site delete confirmation (blocking spec item).** The site has no memory-delete route or button, so it cannot ask. The memory side refuses unconfirmed deletes; the site control is owned by the site.
- **Duplicate BGE class.** The S1 evaluation class and the live `BgeEmbedder` are two copies. The live copy has the query/document split; the evaluation copy is unchanged. A shared implementation is a cleanup item.
- **S3 evaluator arm test.** `vector_first` is covered at the retriever level and by the recorded S3 file, but `tests/test_memory_s3.py` does not run `evaluate_s3` end to end. The measured JSON is the artifact.
- **Orphan shard bytes.** A failure after the vector append leaves unmapped shard bytes until compaction; the post-append test proves the record is not findable and the bytes compact away. Automatic cleanup on every failure is not built.
- The full project suite was not rerun; the scoped 80, S1 4, S2 8, S3 5 and path guard 2 are the test evidence.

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
- `configs/memory.json`, `configs/memory-eval.json`.
- `scripts/verify_memory_write.py`, `scripts/measure_memory_capacity.py`.
- `tests/test_memory_writable.py`, `tests/test_memory_fusion.py`.
- `data/eval/memory/results_s3_vector_first.json`, `write_proof.json`, `capacity.json`, `health_v2.json`, `serving_proof_final.json`.

Linked: [[30 Memory]], [[S3 Conditional Fusion, Live 49 and Expansion 2026-12-12]], [[Retrieval]], [[Store Layout and Honesty]].
