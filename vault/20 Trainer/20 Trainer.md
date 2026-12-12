---
title: 20 Trainer
tags: [index, trainer]
status: in progress
updated: 2026-12-12
path: TrainWebsite/trainer
---

The trainer takes a model folder and a dataset of parquet shards, trains a small adapter beside a frozen base, and writes a run folder with metrics, checkpoints and a log.

Read in this order:

- [[Trainer Overview]]: the files and what each one owns.
- [[The Training Loop]]: one step, from batch to loss to adapter update.
- [[Run Lifecycle]]: queued, starting, running, stopped, and what happens after.
- [[Recovery States]]: the four states a dead or stopped run can have, who writes each one, and what the page does.
- [[Config Keys]]: every key in `RunConfig`, with its effect.
- [[The Adapter Path]]: the three layer types, per-type rates, the base hash, the result file and the cache defect.
- [[Hardware Budget]]: the numbers a 12 GB card allows.

## The state today

- The trainer core is here and imports cleanly: `train.py`, `lora.py`, `data.py`, `export.py`, `doctor.py`, `internals.py`, `rag_trace.py`, `memory_limit.py`, `compat.py`, `checkbase.py`, `merge_stream.py`, `pretokenize.py`.
- It was written for the old export layout. It checks an export hash, reads a sidecar bus when one exists, and has expert kernels for a stock MoE.
- It has trained LFM3. The gate run of 2026-12-12 finished 400 steps at 3.854 GiB and 939 tokens a second on the copy at `F:/bubba-cache/scratch/lfm3-gate`.
- The convolution adapters, the frozen-base hash check and per-type learning rates are built. [[The Adapter Path]] gives the counts and the tests.
- A run now always leaves `result.json`, and refuses an old-base config before it loads anything.

## The one rule

The base never changes. A run that edits base weights is a failed run, and `baseguard.py` checks it on every run: the weight files are hashed before the load and after the last checkpoint, and a difference stops the run with the file names.
