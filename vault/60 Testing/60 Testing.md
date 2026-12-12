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

The S0 memory evaluation has 16 tests in `tests/test_memory_eval.py`; all 16 pass on 2026-12-12. With the 8 fusion tests (including vector-first) the eval/fusion pair is **24**; all 24 pass. The S2 suite is **8** tests in `tests/test_memory_s2.py`; all 8 pass in the S1 environment. The S3 suite is **7** tests in `tests/test_memory_s3.py`; all 7 pass, including the real `Retriever`/`run_questions` vector-first test and the report-wiring test. The procedure file is **7 passed**, the rebuilt-store file is **3 passed**, and the readiness file is **2 passed**; those three files are **12 passed in 30.91 s** on 2026-12-12. The S8 honesty file is **11 passed** in 5.59 s after its first fail-first run was **5 failed** with `AttributeError` on the missing methods; the hardening added missing-source, retry, rollback, legacy and procedure-source cases. The focused S8 group of honesty + procedures + real-store + eval is **37 passed in 38.78 s**. The seventh procedure test caught an id-only erase that left the superseded row behind; it failed 1/7 before the fix and passes 7/7 now. The scoped memory suite (7 files, no S1/S2/S3/rows) is **81 passed in 30.09 s** and includes the procedure migration test. S1 is **5 passed** under the S1 venv, including the shared BGE class test. The graph suite was **14**, the site path guard **2**, and `tests/test_store_guard.py` is **6 passed** after `python -m bubba` was made to work. The full suite above was not rerun in these passes, so 1002 is the last full-suite count. The S5 evidence is in [[S5 Real Content Memory 2026-12-12]]; procedural memory is in [[S6 Procedural Memory 2026-12-12]]; the chunk arms and rebuilt store are in [[S7 Chunk Rule 2026-12-12]]; the live-value rule and honesty proof are in [[S8 Memory Honesty 2026-12-12]].
