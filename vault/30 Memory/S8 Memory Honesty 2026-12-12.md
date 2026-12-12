---
title: S8 Memory Honesty
tags: [memory, honesty, verification, correction, capacity, s8]
status: done
updated: 2026-12-12
---

# S8 Memory Honesty

> **Current live state (2026-12-12).** The live store is **224 active records**, **227 BGE rows**, **228 `memory_record` rows** (224 active, three superseded, one tombstone), and **one current procedure**. The old S4 222 claim record, the 223 correction and the long 224 correction are kept and dated; the current concise 224 record is `rec_351a96cd3f36a5f9`. The site Memory page is the site owner's; this pass did not edit it. The S5 96/16 capacity table is **historical**, not the live number.

A memory record is evidence, not the truth. The live file, code or tool result wins. When the current source and the record disagree, the answer uses the live value, the record is corrected, and the old version is kept with its date. No record is deleted.

## 1. What a record carries

A checked record has `source_kind` (`file`, `code` or `tool`), `source_ref`, `checked_at`, its existing `confidence`, `check_status` and `changed_since`. A new observation starts `unverified`. `mark_record_unverified(record_id, reason)` keeps it current but adds the plain reason and the unchecked mark. `search` puts this prefix in the text the reader already serves:

```text
UNVERIFIED MEMORY (record ..., checked never): no live check is recorded. Treat it as evidence, not as current truth.
```

The live store's 222 active ordinary records that had no check metadata were backfilled to `unverified` on 2026-12-12; the one procedure was marked `verified` from its writer source. The backfill changed metadata only: 224 active / 228 rows / 227 BGE rows stayed the same. Result: `data/eval/memory/legacy_check_marks.json`.

## 2. The correction path

`MemoryFabric.verify_record(record_id, live_value, source=..., source_kind=...)`:

- Accepts only **file**, **code** or **tool**. A model source raises `ValueError`.
- For `file` and `code`, the named path must exist under the project root; a string label is not enough.
- Rejects a record that is not active, so one old record cannot start a second active correction. Correct the current record instead.
- If the value is unchanged, it writes a new `checked_at` and `check_status="verified"` with `changed_since=false`; no new record.
- If the value differs, it writes the new record and supersedes the old one inside one database transaction. The old keeps its exact text, gets `superseded_at`, `superseded_by`, `changed_since=true` and `check_status="superseded"`. The new record carries `LIVE VALUE` and `MEMORY CHECK`, names the old record id and says in plain words that the current file, code or tool disagrees. Its content is what the existing reader sends to the prompt; serving code was not edited.
- A failure rolls the record transaction back; a test injects a failure in `supersede` and asserts the old record is still active and the count did not change.

## 3. Fail-first tests

`tests/test_memory_honesty.py` was written before the methods existed. The first run was **5 failed** with `AttributeError` on `verify_record`, `mark_record_unverified` and the reader proof. After the implementation and hardening it is **11 passed**: changed correction, unchanged check, unverified mark, trusted file/code/tool, missing source refusal, no second correction from a superseded record, rollback on failure, legacy mark, procedure without source, model rejection, and the reader prompt saying the old record disagrees.

The focused group of honesty + procedures + real store + eval is **37 passed in 38.78 s** after the hardening (31 before the extra cases). No full suite was run.

## 4. The real proof

The old value was the S4 note's 222 active-record claim, written as a real record from that file (`rec_4e311a196777c945`, 0.90 confidence, 2026-12-12). The fresh value was the current README (224 active records; the first correction at 223 was kept and then corrected again when the proof's own write changed the count). The live store was backed up with the SQLite backup API and verified before each write.

The final proof:

- Old record `rec_4e311a196777c945`: **superseded**, exact text kept, `superseded_at` present.
- Intermediate records `rec_f68ad25bb2c918d5` (223) and `rec_466b43e2c0fea544` (long 224): **superseded and kept**, both dated.
- Current record `rec_351a96cd3f36a5f9`: **active**, confidence 1.0, `source_kind="file"`, `source_ref="README.md"`, `check_status="verified"`, content has `LIVE VALUE`, `MEMORY CHECK` and the old id.
- Search returned the current record and not the old one as current; the prompt contained `LIVE VALUE`, `MEMORY CHECK` and `rec_4e311a196777c945`.
- The CPU answer (**LFM3 1.7B Q4_K_M, `-ngl 0`**, no llama process on the card) said: **224 active records**, current record `rec_351a96cd3f36a5f9`, source **README.md**, older disagreeing record `rec_4e311a196777c945`. The server was stopped. Result: `data/eval/memory/honesty_proof.json`.

The first answer in the pass named the value correctly but invented an S5 source. That answer was rejected; the stricter prompt made the model copy the source from the LIVE VALUE line. The bad answer is not presented as the proof.

## 5. Live capacity

Measured 2026-12-12 on a **verified copy of the live store at 223 active records**; the live database was opened read-only. BGE ran on the CPU (`CUDA_VISIBLE_DEVICES` empty), three document encodes and three searches were warm-up, then:

| Measurement | Record count used | Samples | Median | p95 |
|---|---:|---:|---:|---:|
| Add, normal `observe` on held-out real chunks | 223 active before the sample | 50 | **23.877 ms** | **43.643 ms** |
| Search, 40 real questions | 223 active | 40 | **9.900 ms** | **11.816 ms** |

The copy had **273 active records** after the 50 adds. The result is `data/eval/memory/live_capacity.json`; command `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/measure_live_capacity.py --adds 50 --searches 40`. The S5 96/16 table (222/2,000/10,000 rows, 126.7/99.7/105.6 ms add medians) is **historical** and is not the live number.

## 6. Review and open items

The Review agent ran before this note was written. It found the missing turn-level check, the caller-declared source bypass, the non-atomic correction, the two-active-record retry, legacy unmarked records, the stale capacity count, and the missing S8 link. This pass fixed the transaction, source existence, superseded-record refusal, legacy mark, procedure source handling, capacity active count and the S8 note. It did not add an automatic file watcher to the serving turn loop: the correction is still called by the memory path or a proof script when a trusted source is read. That is the main open design item.

The site Memory page is the site owner's; its count and attribution must be corrected by that owner. The old `E:/BubbaAI/store` fallback was not read, written or deleted. No model was put on the card; the answer model ran with `-ngl 0` and the BGE embedder ran on the CPU. No push.

Linked: [[30 Memory]], [[S4 Live Writable Store 2026-12-12]], [[S5 Real Content Memory 2026-12-12]], [[S6 Procedural Memory 2026-12-12]], [[S7 Chunk Rule 2026-12-12]], [[Retrieval]], [[Store Layout and Honesty]], [[60 Testing]].
