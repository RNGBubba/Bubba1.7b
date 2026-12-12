---
title: S6 Procedural Memory
tags: [memory, procedural, procedures, supersession, stale, erase, s6]
status: done
updated: 2026-12-12
---

# S6 Procedural Memory

S6 makes procedural memory real for the live turn path. It adds the stored-procedure fields, a writer that saves a finished task, a reader that puts the matching procedure into the prompt, the duplicate and supersession rules, staleness, and the same confirmation rule for erase. The evidence below is from the live 222-active-record store and the real serving path, not fixtures.

## 1. The stored row

The existing `procedure` table was extended, not duplicated. Schema version is **2**. A current row has:

| Field | What it holds |
|---|---|
| `id` | `prc_...` |
| `name` | The normalised name used for the one-current-row rule |
| `task` | The real task the procedure came from |
| `steps` | Ordered JSON list; the reader renders `1.`, `2.`, ... |
| `outcome` | `success` or the recorded outcome |
| `confidence` | 0.0 to 1.0 |
| `trigger` | The question that should find it |
| `source` | The finished task's file |
| `version` | Starts at 1; a changed body gets the next number |
| `record_id` | The searchable `procedural` memory record |
| `last_used_at` | Set by the reader, not by the writer |
| `use_count` | Incremented by the reader |
| `stale` / `stale_reason` | Never shown as current when set |
| `superseded_by` / `superseded_at` | The old version stays with its date |
| `created_at` / `updated_at` | UTC timestamps |

`MemoryFabric.save_procedure` writes the procedure row and a `procedural` memory record in one transaction. The record text is:

```text
PROCEDURE: <name>
TASK: <task>
OUTCOME: <outcome>
CONFIDENCE: <confidence>
TRIGGER: <trigger>
SOURCE: <source>
STEPS:
1. ...
2. ...
```

That record is what the existing serving reader already knows how to put into the prompt; no serving code was edited.

## 2. The rules, each with a fail-first test

`tests/test_memory_procedures.py` was written before the implementation. It failed **6 tests** for the missing `save_procedure`, then passed after the writer and reader were built. A seventh test, for erasing two versions, failed **1 test** against the first erase implementation because an id erased only its own row; the fix makes an id resolve to its name and erase every version, and the file now passes **7 tests**. The rules are:

1. **A finished task saves ordered steps and all fields.** Name, five ordered steps, task, outcome, confidence, source, version and `created_at` are read back.
2. **The reader prompt carries the name and ordered steps.** `MemoryReader` gets the procedure record first, the prompt block names the procedure, and the ordered steps appear.
3. **One normalised name, and a change supersedes.** `Correct the capacity measurement` and `correct   the capacity measurement` are the same current row. A changed body creates version 2; version 1 keeps `superseded_by` and `superseded_at` and its record becomes `superseded`; an outcome change marks the old row stale.
4. **A stale procedure is not current or retrieved.** With `stale=1`, `current_procedures` omits it and `search` does not return the procedure record.
5. **Expiry uses the configured age.** An unused procedure older than `procedure_stale_days` (90) is marked stale by `expire_stale_procedures`; a used one is not.
6. **Erase needs confirmation and removes every arm.** A false or missing `confirm` refuses and leaves the record. `confirm=True` removes every version, its procedure rows, `doc`, FTS rows, BGE vector and `memory_record`, and leaves a tombstone.
7. **Erase removes every superseded version.** It creates version 2, erases by the version-2 id, and checks both procedure rows, both records, both vectors and the lexical index are gone. This is the regression test that caught the first id-only erase.

Run:

```text
E:/BubbaAIv2-s1-venv/Scripts/python.exe -m pytest tests/test_memory_procedures.py -q
```

Result: **7 passed** on 2026-12-12. The migration test is in `tests/test_memory_durability.py` and checks that a v1 row gets the new fields in place.

## 3. Real writer proof on the live store

Command: `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/prove_procedure.py`.

The task is a real finished task from this pass:

> Correct the 222/2,000/10,000 capacity table after the one-add pair was withdrawn, then rebuild the real store and re-run recall, restart and serving.

The five steps are the ones actually run: warm the encoder and discard three encodes and three searches; measure 50 adds and 40 searches at 222/2,000/10,000; report median and p95 and withdraw the single-add number; rebuild and re-run the 40-question recall split; re-run restart and one served answer.

Before the write, `scripts/backup_memory.py` copied the live database with the SQLite backup API and verified it against the source. The verified backup is:

```text
E:/BubbaAIv2/.cache/procedure-backup/procedure-before-20261212-074215/
```

`verify` returned `ok: true`, `problems: []`; the backup's `procedure` table was empty, as the source was. The vector shard and raw archive were copied too; the vector copy matched the source on **8 files / 1,250,529 bytes**.

Live counts from the writer result (`data/eval/memory/procedure_writer.json`):

| Count | Before | After |
|---|---:|---:|
| Active `memory_record` rows | **222** | **223** |
| `memory_record` rows including tombstone | **223** | **224** |
| `doc` / FTS rows | **222** | **223** |
| BGE `vector_entry` rows | **222** | **223** |
| All `vector_entry` rows (BGE + old hash) | **444** | **445** |
| Procedures | **0** | **1** |
| `by_kind.procedural` | 0 | **1** |
| `by_kind.episodic` / `semantic` | 184 / 38 | 184 / 38 |

The writer returned:

```json
{"created": true, "duplicate": false, "procedure_id": "prc_dc0d3956caa8931c",
 "record_id": "rec_367e229dab420b31", "version": 1, "superseded": null}
```

The live row after both served proofs: `name = Correct the memory capacity measurement`, `outcome = success`, `confidence = 0.9`, `stale = 0`, `version = 1`, `last_used_at = 2026-12-12T13:42:45Z`, `use_count = 2`, `created_at = 2026-12-12T13:42:18Z`. The live store's `schema_version` is `2`.

## 4. The reader in the turn path, and one served answer

`MemoryFabric.search` asks `current_procedures` for a normalized name or trigger match, prepends the procedure's `procedural` record, and updates its last-used time and count. The serving path then uses the existing memory prompt builder; no serving source file was edited.

Command: `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/prove_procedure_serving.py`. It starts the real serving path under a temporary config with `memory_root = E:/BubbaAIv2`, asks the trigger, and stops the child server before it returns.

The served answer (verbatim):

> **Record ID:** rec_367e229dab420b31
> **Source:** vault/30 Memory/S5 Real Content Memory 2026-12-12.md
> **Procedure:** Correct the memory capacity measurement
>
> **Steps:**
> 1. Warm the encoder and discard three document encodes and three searches.
> 2. Measure 50 real adds and 40 searches at 222, 2,000 and 10,000 records.
> 3. Report median and p95 for add and search, and withdraw any single-add number.
> 4. Rebuild the real-content store and re-run the 40-question recall split.
> 5. Re-run the restart proof and one served answer, then record the results.

The used record is `rec_367e229dab420b31`, kind `procedural`, score **1.0**, 748 characters. The proof asserts all five step fragments are in the used record's prompt text and all five are named in the answer. `answer_names_procedure: true`; all five fragments are listed in `steps_in_prompt` and `steps_named`; `server_stopped: true`. Result: `data/eval/memory/procedure_serving.json`.

## 5. Tests, boundaries and counts

- `tests/test_memory_procedures.py`: **7 passed**.
- Migration and durability: the procedure migration test passes in `tests/test_memory_durability.py`.
- The live writer used only `MemoryFabric.save_procedure`; no row was written by hand.
- The live store was backed up and verified first. The backup stayed in `.cache/`; the old `E:/BubbaAI/store` was not read for writing and was not removed.
- Caches and temp files stayed on `E:`. No trainer, site or serving source was edited.
- The full suite was not rerun in this pass. The final focused counts are reported in [[60 Testing]].

## 6. Open items

1. **The reader is exact.** A trigger or name match finds a procedure; a paraphrase that names neither does not. A semantic matcher is not built.
2. **Staleness runs on the read path.** `expire_stale_procedures` marks old rows when the reader or a caller asks; there is no background scheduler. The threshold is 90 days in `configs/memory.json` and `configs/memory-real.json`.
3. **At this S6 pass the live store had 223 active records.** The old S5 note and some site text still say 222 because they describe the store before this write. S8 later added the honesty correction pair and the live count is **224 active**; see [[S8 Memory Honesty 2026-12-12]].
4. **No site delete control.** The memory side accepts `confirm=True`; the site confirm dialog remains the site owner's item.
5. **The old `E:/BubbaAI/store` copy** still waits for mrbubba.

Linked: [[30 Memory]], [[Memory Tiers]], [[Retrieval]], [[S5 Real Content Memory 2026-12-12]], [[S7 Chunk Rule 2026-12-12]], [[60 Testing]].
