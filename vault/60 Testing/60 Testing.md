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

The S0 memory evaluation adds 15 tests in `tests/test_memory_eval.py`; all 15 pass on 2026-12-12. The S3 pass adds 2 conditional tests, 1 confidence-boundary test and 1 MRR test, so the eval/fusion pair is **23** (15 S0/eval, 5 fusion, 2 conditional, 1 MRR); all 23 pass. The S2 suite is **8** tests in `tests/test_memory_s2.py`; all 8 pass in the S1 environment. The S3 suite is **5** tests in `tests/test_memory_s3.py`; all 5 pass. The scoped memory suite is **71** (6 files, no S1/S2/S3/rows), the graph suite is **14**, and the site path guard is **2**. The full suite above was not rerun in these passes, so 1002 is the last full-suite count.
