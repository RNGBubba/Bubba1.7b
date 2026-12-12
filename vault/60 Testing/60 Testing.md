---
title: 60 Testing
tags: [index, testing]
status: done
updated: 2026-12-12
path: tests
---

Testing is how a claim becomes a fact: the kept suite runs, the gate is checked end to end, and every number in the vault says how it was measured.

- [[Test Suite]]: what runs, where it lives and what the markers mean.
- [[Gates]]: the five gate items and their real state.
- [[Test Run 2026-12-12]]: the first run, the 37 failures, the fixes and the final counts.

## The rule

If a document and a test disagree, the document is wrong and is fixed the same day. This pass applied that rule: the README and this vault state the counts from the final run, and the old claims about the site's model names were removed rather than kept alive.

## The state

Measured 2026-12-12, Python 3.15.2: **1002 passed, 12 skipped, 0 failed** in 280.07 s, with the test temp folder on `E:`. See [[Test Run 2026-12-12]] for the details and the skips.

The S0 memory evaluation has 16 tests in `tests/test_memory_eval.py`; all 16 pass on 2026-12-12. With the 8 fusion tests (including vector-first) the eval/fusion pair is **24**; all 24 pass. The S2 suite is **8** tests in `tests/test_memory_s2.py`; it is repinned to the current schema-4 store (228 total / 224 active, 51 active old-only, 224-record index) and **8 passed in 60.68 s** on 2026-12-12. The dated pin is in the S2 note. S10 froze 40 real questions and measured **13 candidate arms plus the control** on the 6,103-record real store. No arm was adopted: the control stayed **95/95 same, 55/60 different** at **92.0 / 106.9 ms** on the latest run, and the closest quality arm (tiny int8 top-10 reranker) reached **95/95 / 60/60** at **247.0 / 337.4 ms** (earlier 191.3 / 248.9), outside the fixed gate. The S10 tests are **3 passed** in `tests/test_memory_paraphrase.py` (store hash, 20/20 split and source/store heading, every gold id active and BGE-backed, and the full 14-arm result schema). The data is `real_questions_frozen_2026-12-12.json` and `paraphrase_arms.json`; the note is [[S10 Paraphrase Retrieval 2026-12-12]].

The S3 suite is **7** tests in `tests/test_memory_s3.py`; all 7 pass, including the real `Retriever`/`run_questions` vector-first test and the report-wiring test. The procedure file is **7 passed**, the rebuilt-store file is **3 passed**, and the readiness file is **2 passed**; those three files are **12 passed in 30.91 s** on 2026-12-12. The S8 honesty file is **20 passed** (10.75 s on the recorded run; 9.96 s on the docs-audit rerun). Its first fail-first run was **5 failed** with `AttributeError` on the missing methods; the turn-check pass added **6 failed** turn cases, then the audit added a second-change case, a normal-source-path case and a hard read-deadline case. The cases include unchanged stamp, changed correction with no manual call, missing file, one check per record, slow check, no-path record, second change, normal source path, hard deadline, missing source, retry, rollback, legacy, procedure-source and model rejection. The focused S8 group of honesty + procedures + real-store + eval is **46 passed** (49.12 s recorded; 52.46 s on the docs-audit rerun). Counts are stable; times are samples. The seventh procedure test caught an id-only erase that left the superseded row behind; it failed 1/7 before the fix and passes 7/7 now. The scoped memory suite (7 files, no S1/S2/S3/rows) is **81 passed in 30.09 s** and includes the procedure migration test. S1 is **5 passed** under the S1 venv, including the shared BGE class test. The graph suite was **14**, the site path guard **2**, and `tests/test_store_guard.py` is **6 passed** after `python -m bubba` was made to work. The full suite above was not rerun in these passes, so 1002 is the last full-suite count. The S9 project file is **16 passed in 11.10 s**; its first run failed at import with the missing `DEFAULT_PROJECT` name, and the audit added correction, dedupe, consolidation and shared-alias cases. The S9 wider scoped group without the stale S2 pins is **168 passed in 149.31 s**. The live proof on the migrated store answered `ALPHA-731` in A with no beta code and restored the store with **0** proof rows; the CPU answer was **16.022 s**. See [[S9 Project Memory 2026-12-12]]. The S5 evidence is in [[S5 Real Content Memory 2026-12-12]]; procedural memory is in [[S6 Procedural Memory 2026-12-12]]; the chunk arms and rebuilt store are in [[S7 Chunk Rule 2026-12-12]]; the live-value rule, automatic turn check and honesty proof are in [[S8 Memory Honesty 2026-12-12]].
