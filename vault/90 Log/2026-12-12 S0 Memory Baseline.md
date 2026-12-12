---
title: 2026-12-12 S0 Memory Baseline
tags: [log, memory, s0, evaluation]
status: measured
updated: 2026-12-12
path: data/eval/memory
---

This pass built and ran the S0 measuring stick for the memory rebuild. It did not start the rebuild.

## What changed

- Added 150 labelled questions drawn from the real store: `data/eval/memory/questions.jsonl`.
- Added a read-only runner that reports recall@5, recall@20, strict all-required recall, MRR and latency: `bubba/evaluation/memory_eval.py` and `scripts/eval_memory.py`.
- Added the store path config with the private-data warning: `configs/memory-eval.json`.
- Added 14 tests: `tests/test_memory_eval.py`.
- Wrote [[S0 Baseline 2026-12-12]] with the measured numbers and the limits.
- Corrected [[Retrieval]]: the old text said the vector channel returned no rows and fusion was lexical only. That was false. The active shard has 173 rows; the channel returns rows, and those rows are the reason the fused result is worse than lexical alone.
- Updated [[30 Memory]] and the README.

## The measured numbers

- Recall@5: **12.06%**.
- Recall@20: **31.21%**.
- Strict all-required@20: 30.50%.
- MRR@20: 0.1254, with a miss counted as zero.
- Latency: mean 4.23 ms, p95 5.39 ms.
- 97 of 141 retrieval questions fail at 20.
- Lexical alone: 99.29% at 20. Vector alone: 12.06%. The fusion loses 96 lexical hits.
- 9 of 9 state checks pass.

The store has 222 records. 173 have a vector under the active `hashing-1024-v3` name. The 49 records from 2026-12-06, including all 38 semantic records, have only the retired `hashing-1024` vector.

## The review

The Review agent read the pass and found six label defects, two false document claims, a missing snapshot cleanup and a weak aggregation test. All are fixed and the run was repeated:

- `S0-TMP-012` now requires both records in a two-record comparison.
- `S0-TMP-001` is a content question, not a record-id check.
- `S0-EPI-036` no longer calls a three-word greeting "five-word".
- `S0-SEM-032` asks for one artifact, not two.
- `S0-EPI-038` answer is a full clause.
- `S0-SEM-034` listed two other long-context mechanisms as aliases; the aliases are gone.
- The README no longer claims "as-of dates" that the store does not have, and no longer claims there is no chat text.
- `snapshot_store` deletes its copy when a copy fails; a test forces the failure.
- A fake retriever pins exact recall, strict recall, MRR, failures and the by-type split.
- MRR was dividing by found questions only. It now divides by all retrieval questions.

## What broke

A direct read-only SQLite open of a WAL database touches its `-shm` file. The first exploratory read did that once. The database and WAL were not changed. The runner now reads a byte-identical snapshot on `E:`, outside both project folders, and deletes it. The source hashes are in the result. This is a deviation from "read it in place"; it was made to keep the rule that nothing is written to `E:\BubbaAI`.

The max latency was 16.45 ms on one question. The p95 was 5.39 ms, so it was a single outlier.

## Tests

`14 passed` in `tests/test_memory_eval.py`, run on `E:` with `--basetemp=E:\BubbaAIv2\.cache\pytest-tmp`. The full project suite was not rerun in this pass: the new venv holds only numpy and pytest. The earlier full-suite result in [[2026-12-12 The New Home]] still stands for the code it covered.

## Backup

`slot-3` was written before the label edits: 262 files, 0.01 GB, bundle verified. The main backup `main-2026-12-10` and slots 1 and 2 already existed. All slots are under the 400 GB cap.

## Doc audit

Every file created or edited was opened and checked against the result file. The measured numbers in the vault and README are 12.06%, 31.21%, 30.50%, 0.1254, 4.23 ms, 5.39 ms, 97 failures and 14 tests; they match `results_s0.json` and the test run.

Created:

- `bubba/evaluation/memory_eval.py`
- `scripts/eval_memory.py`
- `configs/memory-eval.json`
- `data/eval/memory/questions.jsonl`
- `data/eval/memory/README.md`
- `data/eval/memory/results_s0.json`
- `tests/test_memory_eval.py`
- [[S0 Baseline 2026-12-12]]
- this note

Edited:

- `.gitignore` (the S0 data folder is re-included under the ignored `data/`)
- `README.md` (numbers, test command and the S0 link)
- [[30 Memory]] (measured baseline in the state)
- [[Retrieval]] (corrected the false no-rows claim and the target denominator)
- [[The Graph]] (old store counts)
- [[Gates]] (the false no-recall claim)
- [[60 Testing]] (the 14 S0 tests; the full suite was not rerun)
- [[90 Log]] (this entry)

Deleted (temporary and never tracked):

- `data/eval/memory/_dump.py`, `_dump.txt`, `_records.py`, `_records.txt`, `_build_questions.py`, `_diag.py`
- `.cache/fix_s0_labels.py`

Links: the README S0 link, the memory index, the log index and this note all resolve. Eight README links point to `vault/50 Website/Pages/*.md`; the site rebuild created those page notes after this S0 pass. I did not create stub notes for them.

Files I cannot explain from this pass:

- The `TrainWebsite` site and trainer changes, and the `vault/20 Trainer` notes they touch, are another pass's work. They are not S0 and were not touched. The same goes for the `vault/50 Website` notes if that pass changes them.
- `.pytest-tmp/` is a 567 MB temp folder from an earlier full-suite run. It is not S0 data and I did not delete it.
- `data/` is the S0 question and result asset; it is explained above.

## Open

- S1: a real embedder and fused-versus-lexical measurement before and after.
- Re-embed the 49 old records. Until then the semantic tier is lexical-only.
- The fusion weight. The measured loss says unweighted RRF with a hash vector channel is worse than lexical alone.
- The graph channel is not in the S0 arm. S5 measures it.
- The `--validate` path repeats the snapshot open and delete. A small design cleanup, not a measurement risk.
- Six of the 14 multi-hop questions use a connected graph path; two share a node; six are two-record joins. The note says so.

## Closed by S1 (2026-12-12)

- S1 is done: [[2026-12-12 S1 Fusion and Embedder]]. Safe fusion (max rank plus keyword-only protection) reaches 99.29% at 20 with the old hash vector; the BGE adds 0.0211 MRR and no recall.
- The fusion weight open item is fixed for the keyword channel. The symmetric vector-only protection is an open product decision.
- `.pytest-tmp` was deleted in S1 as approved.
- The 49 re-embed and the graph channel remain open; see the S1 log.

Back to [[90 Log]].
