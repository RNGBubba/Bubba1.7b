---
title: Training Detail 2026-12-12
tags: [trainer, training, detail, 2026-12-12]
status: active
updated: 2026-12-13
summary: The training measurements, run plan, checkpoint policy and recovery.
path: TrainWebsite/trainer/train.py
---

# Training Detail 2026-12-12

This note holds the training detail moved out of `README.md` on 2026-12-13. The measurements are from 2026-12-12.

The trainer reads a model folder and parquet shards with `text` or `messages` columns, and trains a LoRA adapter on the frozen 4-bit base. The supported path is the site's Train page: choose the model and dataset, set sequence length, batch, accumulation, steps, learning rate and adapter rank, then Start. The page writes `TrainWebsite/runs/<run_id>/config.json` and runs the trainer.

Measured 2026-12-12 on the RTX 3060: a 400-step gate run peaked at 3.854 GiB and ran at 939.0 training tokens/s; the 200-step packed run measured 1,036.5 tokens/s. From that rate, the 8-hour plan is 7,287 steps and 29.8M tokens, 0.027 of one pass over the 1.098B-token mix (2026-12-12, [[2026-12-12 Night Plan Proof|Night Plan Proof]] (the measured plan)). 8,192 tokens fits. 32,768 spills into system memory and runs about 11 times slower, so use 8,192 or less; measured 2026-12-12, table in [[Hardware Budget]] (the measured table).

A run whose process is gone is marked **`interrupted`** by `TrainWebsite/trainer/recover.py`, with its step, last complete checkpoint and resume command; `--write` puts that checkpoint in the config. A **merged checkpoint is a base for the next run**: the trainer loads the full merged folder, adds a fresh LoRA, and carries `continued_from`, `base_step` and `base_tokens` into the config, the result and the lineage. A merge now writes a `manifest.json` even for the real LFM3 base (which has no `bubba_export.json`), so the preflight's base hash check passes after a merge and after a rollback to a merged snapshot. **Proven on the card 2026-12-12:** four 2-step runs and three merges loaded a merged 4-bit folder, kept `continued_from` through a second merge, and resumed from a rolled-back snapshot; every run finished and each base hash stayed unchanged. The report is `E:/BubbaAIv2-proof/continued-card-20261212/report.json`; the details are in [[2026-12-12 Continued Training|Continued Training]]. The site's merge policy is `finished_only`. A stopped or failed checkpoint is never merged automatically; an `interrupted` run is not merged either. Export is also for a finished run only; the run page names the blocking state and step, shows an existing export's path, and offers a retry after a failed export. The four recovery states and the page's action are in [[Recovery States]].

**Long-run audit (2026-12-12, CPU only):** a resumed packed cache now skips inside the reader, a stop checkpoint records its own token count, a data-worker failure stops the run instead of hanging it, a one-shard cache trains, and the preflight reserves the merged export as well as the checkpoints. An 8-hour night at **1,036.5 tok/s** is **7,287 steps / 29.85M tokens**; it makes **146 checkpoints**, keeps **5** and peaks at **6**, for **1.19 GB** of checkpoints, plus a **3.46 GB** merged export and a **40 MiB** log cap. The site handoffs are the missing pre-run snapshot, cross-drive merge staging cleanup, and the target-drive free check. Details, test counts and the checkpoint and log file counts: [[2026-12-12 Trainer Long-Run Audit|Trainer Long-Run Audit]].

The adapter reaches 153 linear modules in all 24 layers, including the convolution projections; the depthwise `conv.conv` kernel has no adapter (0.011% of the model). The limits and the gate run: [[The Adapter Path]] (what trains). The base cache defect: [[The Base Cache Defect]] (why it repeats). The loop and every config key: [[Trainer Overview]] (the run lifecycle).

The full test counts and all run evidence are in [[60 Testing]] and [[2026-12-12 Trainer Long-Run Audit|Trainer Long-Run Audit]].

Back to [[20 Trainer]].
