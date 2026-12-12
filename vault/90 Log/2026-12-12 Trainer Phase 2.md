---
title: 2026-12-12 Trainer Phase 2
tags: [log, trainer, lora, cache]
status: done
updated: 2026-12-12
path: TrainWebsite/trainer
---

The trainer now trains LFM3-1.7B on every layer type, reads the model's own geometry, hashes the base before and after a run, takes three learning rates, always leaves a `result.json`, and continues from an adapter made by another run. The one thing it does not do is use the base's own cache, because that cache is broken.

## What changed

New modules in `TrainWebsite/trainer/`:

- `model_profile.py`: reads the geometry from `config.json`, refuses an old base or an unknown layer type, counts the adapter coverage per layer type and refuses an uncovered type, and builds the three learning-rate groups.
- `baseguard.py`: hashes the base weights before and after the run and stops the run when one changed.
- `runresult.py`: writes `result.json` once at the end of every run, including a run that fails before the loop.
- `kvgen.py`: the only generation helper, cache off by default, with a guard that fails an answer that collapses to one token.
- `rollback.py`: restores a previous adapter and proves the base did not move.

`train.py` now calls all five. The run command and the run folder layout are unchanged, so the site needs no new argument.

A config can also set `answer_check: true`. The trainer then generates two short answers after the final checkpoint through `kvgen` (cache off) and records the text and the loop verdict in `result.json`. This is the one generation path in the trainer, and it cannot use the broken cache.

Edited: `train.py` (the wrapper that writes the result file, the profile and hash preflight, the coverage check, the rate groups, the cross-run resume message), `README.md`, `bubba-ai-the-end-goal-and-the-plan-to-it.md` (section 5), and the vault notes `20 Trainer`, `Trainer Overview`, `Config Keys`, `Run Lifecycle`, `Hardware Budget`. New note: [[The Adapter Path]].

## Why

The gate run on 2026-12-12 proved the base trains: 400 steps, 3.854 GiB, 939 tokens/s, loss 3.97 to 0.76, no NaN, two real answers. It also proved that all 153 adapter modules sit on conv, full-attention and sliding-attention layers, so the plan's line that "two thirds of the model would stay frozen" was wrong and is corrected.

The same run found a defect: with the base's cache on, the first answer token is right and every token after it is the same token. Two causes, both in the base's own code. transformers 5.26 sends the cache as `cache` and the base reads `past_key_values`; and when the cache is handed over under the old name, the cached answer still differs from the plain one at the fourth token. A one-name shim was written and tested: it fixed the name and left the second fault, so it was deleted. The cache stays off, and a test measures that it still loops.

## Evidence

- `F:/bubba-cache/reports/lfm3_gate_2026-12-12.md`: the 400-step gate, all numbers and both answers.
- `F:/bubba-cache/reports/lfm3_phase2_evidence.json`: the site launch, the continued run, the rollback and the first 8192/32768 attempt.
- `F:/bubba-cache/reports/lfm3_phase2_long_evidence.json` and `phase2-long/`: the long-document runs at 2,048 and 8,192; 32,768 measured one step in its `train.log`.
- `F:/bubba-cache/scratch/lfm3-gate/`: the copy the runs used.

## Tests

`tests/test_trainer_build.py`: 31 tests, 31 passed on 2026-12-12 in the torch environment. One test launches the trainer as the site does with a missing dataset and reads `result.json` from the failure; another does the same for a clean 1-step run and checks the 65/48/40 counts from the run itself. The real-model tests skip without the model folder or CUDA.

The whole suite, same interpreter, temp on E: (`TEMP=E:/BubbaAIv2-test-tmp/temp`), re-run after the last edit: **1,089 passed, 2 failed, 20 skipped in 344 s**. Neither failure is in a trainer path:

- `TrainWebsite/tests/test_paths_guard.py::test_no_fixed_drive_path_in_the_site` names `scripts/eval_memory_s1.py` (the memory evaluation pass, owned by another chat) for six fixed `E:` paths.
- `tests/test_graphrag.py::test_gr02_vector_only_score_is_one_rrf_term` is a hybrid-retrieval score test in the memory area, also owned by another chat.

Both are listed as open, not fixed: this pass does not edit those files.

## Still open

- The site's own `.venv` has no torch, and `jobs.py` starts the trainer with `sys.executable`. A run started from the page today fails at `import torch`. The seam is proven with a torch interpreter; the venv needs torch installed, or the site must point at one.
- The site's schema caps `seq_len` at 8,192. The measured 32,768 result is in [[Hardware Budget]] and needs a schema change to reach a page.
- The serving path was fixed later on 2026-12-12: the Hugging Face cache branch is deleted, every serving forward passes `use_cache=False`, and an answer that collapses is refused. The finding, the measurement and the rule: [[The Base Cache Defect]].
- The MoE code in `train.py` (expert adapters, int8 expert storage, the expert kernel) is dead on LFM3 and still present. Removing it is a separate, larger edit.
- A first draft of this pass said 32,768 "fits, at the edge". The stored metrics say the step reserved 19.0 GB on a 12.0 GiB card: it spilled to host memory. [[The Adapter Path]] and [[Hardware Budget]] now say it does not fit, and the numbers behind that sentence are in `phase2-long/long-32768/metrics.jsonl`.
