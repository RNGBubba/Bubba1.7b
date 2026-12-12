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
- [[Config Keys]]: every key in `RunConfig`, with its effect.
- [[Hardware Budget]]: the numbers a 12 GB card allows.

## The state today

- The trainer core is here and imports cleanly: `train.py`, `lora.py`, `data.py`, `export.py`, `doctor.py`, `internals.py`, `rag_trace.py`, `memory_limit.py`, `compat.py`, `checkbase.py`, `expert_kernel.py`, `merge_stream.py`, `pretokenize.py`.
- It was written for the old export layout. It checks an export hash, reads a sidecar bus when one exists, and has expert kernels for a stock MoE.
- It has not trained LFM3. No LFM3 folder is on this machine. That is Phase 1, and [[Hardware Budget]] gives its gate.
- Convolution-layer adapters, the frozen-base hash check and per-type learning rates are not built. [[The Adapter and Sidecars]] lists them.

## The one rule

The base never changes. A run that edits base weights is a failed run, and the check that proves it comes in Phase 2.
