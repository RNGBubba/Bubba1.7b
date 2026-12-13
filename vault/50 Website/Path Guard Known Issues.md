---
title: Path Guard Known Issues
tags: [website, tests, path-guard, known-issue]
status: open
updated: 2026-12-13
path: TrainWebsite/tests/test_paths_guard.py
---

# Path guard known issues

`TrainWebsite/tests/test_paths_guard.py` refuses a fixed drive letter in the site's Python, `TrainWebsite/web/*.js` and `scripts/*.py`. The rule is that every path reads `configs/paths.json`, so the site can run on a machine with no `E:` or `F:`.

## Current state

The final site run on 2026-12-12 was **733 passed, 11 skipped, 1 failed**. The one failure is the path guard on four scripts from another owner's measurement work: `scripts/adopt_check.py:17`, `scripts/measure_refusal_arms.py:49`, `scripts/rate_arms.py:12` and `scripts/measure_memory_arms.py:48,54-57`. `measure_memory_arms.py` and `measure_refusal_arms.py` are tracked; `adopt_check.py` and `rate_arms.py` are untracked. They name fixed `E:/` and `F:/` paths. `adopt_check.py` is not site-owned; this pass did not edit or delete another owner's scripts. The site's own files are clean.

## Fixed by their owners

| File | Why it failed then | Current |
| --- | --- | --- |
| `scripts/measure_live_capacity.py` | The interpreter, `ROOT`, `TMP` and the guard string were fixed `E:/BubbaAIv2...` paths. | Fixed by the memory owner before the final run |
| `scripts/verify_memory_write.py` | The interpreter, `ROOT` and the guard string were fixed `E:/BubbaAIv2...` paths. | Fixed by the memory owner before the final run |
| `scripts/reembed_live_bge.py` line 95 | The `--cache-dir` default was the fixed path `E:/BubbaAIv2-cache/fastembed`. | Fixed by the memory owner |
| `TrainWebsite/trainer/recordbase.py` line 9 | A fixed `F:/bubba-models/lfm3` in a usage docstring. | Fixed by the trainer owner |
| `scripts/overnight_proof.py` | A fixed `F:/` in a disk-usage fallback. | Fixed by its owner |
| `scripts/chain_release.py` | Two fixed drive literals; the chain now reads every path from `configs/paths.json`. | Fixed by its owner |
| `TrainWebsite/trainer/export.py` | A fixed drive path in a docstring. | Fixed by the trainer owner |
| The LFM3 mix measurement (`measure_mix_lfm3.py`) line 15 | A fixed `E:/BubbaAI/...` interpreter path. | Fixed by its owner before the final run |
| `scripts/measure_serving_speed.py` line 48 | A fixed `E:/BubbaAIv2-tmp/...` default output. | Fixed by its owner before the final run |
| `scripts/measure_memory_arms.py` lines 48, 54-57 | Fixed `E:/BubbaAIv2-tmp` and four `F:/bubba-cache/...` GGUF paths. | **Open**; tracked, owned by the arm measurement |
| `scripts/rate_arms.py` line 12 | A fixed `F:/bubba-cache/scratch/rate-arms` example in the docstring. | **Open**; untracked |
| `scripts/adopt_check.py` line 17 | A fixed `F:/bubba-cache/scratch/rate-arms-20261212` example. | **Open**; untracked |
| `scripts/measure_refusal_arms.py` line 49 | A fixed `E:/BubbaAIv2-tmp` temp root. | **Open**; tracked |

## What this pass did

Nothing to any of these files. The failures were named, owned and linked while they were red; the site pass did not hide them by changing the test or another owner's code. The older rows are fixed. The four current rows are another workstream's scripts; this pass does not edit them.

Back to [[50 Website]].
