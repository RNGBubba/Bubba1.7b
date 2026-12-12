---
title: Path Guard Known Issues
tags: [website, tests, path-guard, known-issue]
status: open
updated: 2026-12-12
path: TrainWebsite/tests/test_paths_guard.py
---

# Path guard known issues

`TrainWebsite/tests/test_paths_guard.py` refuses a fixed drive letter in the site's Python, `TrainWebsite/web/*.js` and `scripts/*.py`. The rule is that every path reads `configs/paths.json`, so the site can run on a machine with no `E:` or `F:`.

## Current state

The full site run on 2026-12-12 was **718 passed, 14 skipped, 1 failed** in 203.73 s. The one failure is this guard: two fixed drive paths in untracked scripts from another workstream:

| File | Line | Current |
| --- | ---: | --- |
| `scripts/measure_mix_lfm3.py` | 15 | Open; the interpreter and the command use a fixed `E:/BubbaAI/...` path |
| `scripts/measure_serving_speed.py` | 48 | Open; `DEFAULT_OUT` is a fixed `E:/BubbaAIv2-tmp/...` path |

No file edited in the site pass is an offender. The earlier guard failures below are fixed.

## Fixed by their owners

| File | Why it failed then | Current |
| --- | --- | --- |
| `scripts/measure_memory_capacity.py` | The interpreter, `ROOT`, `TMP` and the guard string were fixed `E:/BubbaAIv2...` paths. | Fixed by the memory owner before the final run |
| `scripts/verify_memory_write.py` | The interpreter, `ROOT` and the guard string were fixed `E:/BubbaAIv2...` paths. | Fixed by the memory owner before the final run |
| `scripts/reembed_live_bge.py` line 95 | The `--cache-dir` default was the fixed path `E:/BubbaAIv2-cache/fastembed`. | Fixed by the memory owner |
| `TrainWebsite/trainer/recordbase.py` line 9 | A fixed `F:/bubba-models/lfm3` in a usage docstring. | Fixed by the trainer owner |
| `scripts/overnight_proof.py` | A fixed `F:/` in a disk-usage fallback. | Fixed by its owner |
| `scripts/chain_release.py` | Two fixed drive literals; the chain now reads every path from `configs/paths.json`. | Fixed by its owner |
| `TrainWebsite/trainer/export.py` | A fixed drive path in a docstring. | Fixed by the trainer owner |

## What this pass did

Nothing to any of these files. The failures were named, owned and linked while they were red; the site pass did not hide them by changing the test or another owner's code. The older rows are fixed. The two current rows are new, untracked scripts from another workstream; this pass does not edit them.

Back to [[50 Website]].
