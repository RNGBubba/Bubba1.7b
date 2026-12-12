---
title: S8 Memory Honesty
tags: [memory, honesty, verification, correction, capacity, s8]
status: done
updated: 2026-12-12
---

# S8 Memory Honesty

> **Current live state (2026-12-12).** The live store is **224 active records**, **227 BGE rows**, **228 `memory_record` rows** (224 active, three superseded, one tombstone), and **one current procedure**. The old S4 222 claim record, the 223 correction and the long 224 correction are kept and dated; the current concise 224 record is `rec_351a96cd3f36a5f9`. It carries `source_pattern` and `live_template`, so a normal turn can check it. The site Memory page is the site owner's; this pass did not edit it. The S5 96/16 capacity table is **historical**, not the live number.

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
- For `file` and `code`, the named path must exist; a relative path is resolved under the project root, an absolute path is used as given, and a string label is not enough.
- Rejects a record that is not active, so one old record cannot start a second active correction. Correct the current record instead.
- If the value is unchanged, it writes a new `checked_at` and `check_status="verified"` with `changed_since=false`; no new record.
- If the value differs, it writes the new record and supersedes the old one inside one database transaction. The old keeps its exact text, gets `superseded_at`, `superseded_by`, `changed_since=true` and `check_status="superseded"`. The new record carries `LIVE VALUE` and `MEMORY CHECK`, names the old record id and says in plain words that the current file, code or tool disagrees. Its content is what the existing reader sends to the prompt unchanged; the serving module was edited only to pass the `live_check` switch, not to rewrite a record.
- A failure rolls the record transaction back; a test injects a failure in `supersede` and asserts the old record is still active and the count did not change.

## 2a. The turn check

`MemoryFabric.search` now checks live sources before the reader packs the hits. A hit with `source_ref` and `source_kind="file"` or `"code"` is checked, and a normal `meta.source` that resolves to a real file is also checked. A `source_pattern` (optionally with `live_template` and `source_value_group`) or a stored `live_value` is needed to extract a value. A path without either is never shown as verified: a fresh normal `meta.source` path is attempted and then marked unverified with the reason, while an already marked or legacy record keeps its existing unverified mark. Each unique record is checked at most once per turn. The file or code file read runs in a daemon worker that the turn waits for at most **50 ms**; the byte cap is **512 KB**.

- The fresh value is extracted by the record's own `source_pattern`. There is no guessed value.
- If it matches `live_value`, `verify_record` writes a new `checked_at`; no new version.
- If it differs, `verify_record` creates the dated correction in one transaction. The new hit replaces the old hit before packing, so the answer carries the live value and the old record id.
- A missing path, an invalid/lost pattern, a path with no extraction rule, a slow read or a read over the cap marks the record `unverified` with the reason. The reader prefixes it `UNVERIFIED MEMORY`.
- `MemoryReader.search(..., live_check=False)` exists only for measurement; the turn default is on. `MemoryReader` is the same reader the serving path calls.

The live current 224 record now carries `source_pattern` `The live store has \*\*(\d+) active records` and `live_template` `The live store has {0} active records and one current procedure.` A live search on 2026-12-12 left the active count at **224** and stamped `checked_at`; it did not create a second correction.

## 3. Fail-first tests

`tests/test_memory_honesty.py` was written before the methods existed. The first run was **5 failed** with `AttributeError` on `verify_record`, `mark_record_unverified` and the reader proof. After the implementation and hardening it is **20 passed** (one recorded run 10.75 s; a later docs-audit run 9.96 s): the original 11, plus six fail-first turn-check tests that first ran **6 failed**, plus three audit cases (a second file change, a normal `source=` path, and a slow file read that must not hold the turn). The turn cases cover an unchanged file stamp, a changed file corrected with no manual call, a missing file marked unverified, one check for duplicate hits, a slow check marked unverified, a record with no file/code path left alone, a second change keeping the rule, a normal source path marked when no rule exists, and a hard read deadline.

The focused group of honesty + procedures + real store + eval is **46 passed**; one recorded run took 49.12 s and a later docs-audit run took 52.46 s. The counts are stable; the times are samples. No full suite was run.

## 4. The real proof

The old value was the S4 note's 222 active-record claim, written as a real record from that file (`rec_4e311a196777c945`, 0.90 confidence, 2026-12-12). The fresh value was the current README (224 active records; the first correction at 223 was kept and then corrected again when the proof's own write changed the count). The live store was backed up with the SQLite backup API and verified before each write.

The final proof:

- Old record `rec_4e311a196777c945`: **superseded**, exact text kept, `superseded_at` present.
- Intermediate records `rec_f68ad25bb2c918d5` (223) and `rec_466b43e2c0fea544` (long 224): **superseded and kept**, both dated.
- Current record `rec_351a96cd3f36a5f9`: **active**, confidence 1.0, `source_kind="file"`, `source_ref="README.md"`, `check_status="verified"`, content has `LIVE VALUE`, `MEMORY CHECK` and the old id.
- Search returned the current record and not the old one as current; the prompt contained `LIVE VALUE`, `MEMORY CHECK` and `rec_4e311a196777c945`.
- The CPU answer (**LFM3 1.7B Q4_K_M, `-ngl 0`**, no llama process on the card) said: **224 active records**, current record `rec_351a96cd3f36a5f9`, source **README.md**, older disagreeing record `rec_4e311a196777c945`. The server was stopped. Result: `data/eval/memory/honesty_proof.json`.

The first answer in the pass named the value correctly but invented an S5 source. That answer was rejected; the stricter prompt made the model copy the source from the LIVE VALUE line. The bad answer is not presented as the proof.

## 5. The real turn proof

`scripts/prove_live_turn.py` copies the live store, writes one ordinary record that points at a real file, changes that file, and then calls the reader. It never calls `verify_record` itself.

- Old record `rec_bfce59ff9f6cff72`: text `The live turn check value is 1.`, **kept and superseded** with a date.
- Current record `rec_7abcddf71b786448`: text carries `The live turn check value is 2.`, `LIVE VALUE`, `MEMORY CHECK` and the old id.
- The turn prompt contained `LIVE VALUE` and `rec_7abcddf71b786448`; the CPU answer said **2**, named `rec_7abcddf71b786448`, named the source file `live_turn_fact.txt`, and said an older record disagrees.
- The server was a direct CPU `llama-server` with `-ngl 0`; it was stopped. No llama process was on the card.

Cost on that warm store: **no-check search median 9.003 ms**, **with-check search median 42.003 ms**, so the added warm-search cost was **33.0 ms median**. The check alone, measured directly on a hit, was **0.903 ms median** (20 samples; max 27.592 ms). The CPU answer took **11.045 s**, 3.045 s over the 8 s line; the check added 0.033 s of that. **The 11.045 s is the CPU answer model, not the turn check.** The model on the CPU is the slow part, not the check. No slower rule was shipped. If the 8 s line is applied to a CPU answer, the cheaper rule is to cap its answer tokens or use a faster CPU answer path; no model may go on the card in this pass. The check is already 0.903 ms and one-per-record-per-turn.

## 6. Live capacity

Measured 2026-12-12 on a **verified copy of the live store at 223 active records**; the live database was opened read-only. BGE ran on the CPU (`CUDA_VISIBLE_DEVICES` empty), three document encodes and three searches were warm-up, then:

| Measurement | Record count used | Samples | Median | p95 |
|---|---:|---:|---:|---:|
| Add, normal `observe` on held-out real chunks | 223 active before the sample | 50 | **23.877 ms** | **43.643 ms** |
| Search, 40 real questions | 223 active | 40 | **9.900 ms** | **11.816 ms** |

The copy had **273 active records** after the 50 adds. The result is `data/eval/memory/live_capacity.json`; command `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/measure_live_capacity.py --adds 50 --searches 40`. The S5 96/16 table (222/2,000/10,000 rows, 126.7/99.7/105.6 ms add medians) is **historical** and is not the live number.

## 7. Review and open items

The Review agent ran before the first S8 note. It found the missing turn-level check, the caller-declared source bypass, the non-atomic correction, the two-active-record retry, legacy unmarked records, the stale capacity count, and the missing S8 link. This pass fixed the transaction, source existence, superseded-record refusal, legacy mark, procedure source handling, capacity active count, the S8 note, and the turn-level check itself. It now runs on the normal `MemoryFabric.search` path that `MemoryReader` calls.

A second audit found that the rule stopped after the first correction because `verify_record` did not copy `source_pattern`; that a normal `meta.source` path was never tried; that the 50 ms line was only checked after a blocking read; that health probes could write; and that the serving module described itself as read-only. This pass copies the rule into every correction, tries a real normal `source=` path (and marks it unverified when it has no rule), runs the read in a daemon worker with a hard 50 ms wait, sends the health probe with `live_check=False`, and corrects the serving docstrings. The audit also flagged that the direct-check timing had run on a record with no rule; after the copy fix it is a real unchanged check (0.903 ms). It flagged weak proof success conditions; `ok` now requires the current id in the answer and a standalone `2`.

The site Memory page is the site owner's; its count and attribution must be corrected by that owner. The old `E:/BubbaAI/store` fallback was not read, written or deleted. No model was put on the card; the answer model ran with `-ngl 0` and the BGE embedder ran on the CPU. No push.

Linked: [[30 Memory]], [[S4 Live Writable Store 2026-12-12]], [[S5 Real Content Memory 2026-12-12]], [[S6 Procedural Memory 2026-12-12]], [[S7 Chunk Rule 2026-12-12]], [[Retrieval]], [[Store Layout and Honesty]], [[60 Testing]].
