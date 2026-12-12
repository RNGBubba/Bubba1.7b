---
title: Config Keys
tags: [trainer, config, reference]
status: in progress
updated: 2026-12-12
path: TrainWebsite/app/schemas.py
---

Every key in a run config, with its default and its effect; the schema is `RunConfig` in `TrainWebsite/app/schemas.py`.

## Identity and data

| Key | Default | Effect |
|---|---|---|
| `name` | `""` | A label for the run. The folder uses the run id, not this. |
| `model` | required | A folder name or short id, resolved against `model_roots`. |
| `dataset_id` | required | The dataset record the site built. |
| `seq_len` | 4096 | Tokens per packed sequence. Range 128 to 8192. |
| `packing` | true | Pack short rows into full sequences. |
| `token_cache` | true | Read pre-tokenised shards when they exist. |
| `data_workers` | 2 | Loader workers. Range 0 to 8. |
| `pin_memory` | true | Page-lock batches so the copy to the card overlaps. |

## Optimisation

| Key | Default | Effect |
|---|---|---|
| `batch_size` | 1 | Sequences per micro-batch. Range 1 to 8. |
| `grad_accum` | 1 | Micro-batches per optimiser step. Range 1 to 512. |
| `max_steps` | 100 | Step budget. 0 means use `epochs`. |
| `epochs` | 1.0 | Passes over the data. Used when `max_steps` is 0. |
| `save_steps` | 50 | Save a checkpoint every N steps. 0 or missing means 50; the log says so. |
| `keep_checkpoints` | 5 | Keep the last N complete checkpoints. 0 keeps all. The newest is never pruned. |
| `lr` | 2e-4 | Learning rate, and the fallback for the three rates below. |
| `lr_conv` | `lr` | Rate for the conv blocks. |
| `lr_attention` | `lr` | Rate for the full and sliding attention blocks. |
| `lr_ffn` | `lr` | Rate for every feed-forward block. |
| `weight_decay` | 0.01 | Decoupled weight decay. |
| `warmup_steps` | 5 | Linear warmup steps. |
| `lr_scheduler` | `linear` | `linear`, `cosine` or `constant`. |
| `max_grad_norm` | 1.0 | Gradient clip. 0 disables it. |
| `allow_tf32` | true | Allow TF32 matmuls on Ampere and newer. |

## Adapter

| Key | Default | Effect |
|---|---|---|
| `lora_r` | 16 | Rank of the low-rank update. |
| `lora_alpha` | 32 | Scale numerator; effective scale is `alpha / r`. |
| `lora_dropout` | 0.05 | Dropout on the low-rank input. |

## Memory and speed

| Key | Default | Effect |
|---|---|---|
| `load_in_4bit` | true | NF4 4-bit base. Needs CUDA. |
| `gradient_checkpointing` | true | Trade compute for memory. |
| `ram_percent` | 60 | Real process RAM cap, 0 to 60. 0 means no cap. |
| `train_mode` | `fast` | `full`, `fast` or `core`. On a stock model with no bus, every value is the same. |
| `resume_from` | none | Path to a complete checkpoint to continue from. Restores the adapter, the optimizer, the scheduler and the random state, and skips the batches already trained. May point at another run's checkpoint; the log says so and the shapes are checked on load. A checkpoint without the optimizer, random or scheduler state is refused unless `allow_partial_resume` is true. |
| `allow_partial_resume` | false | Accept a checkpoint that lacks optimizer/random/scheduler state. The resume is then not exact, and preflight says so; use it only for an old checkpoint. |
| `answer_check` | false | After the final checkpoint, generate two short answers with the adapter, cache off, and record them in `result.json`. |
| `answer_prompts` | two prompts | The prompts the answer check uses. |

The three block rates are separate optimiser groups. A config that sets none of them behaves as before; a config that sets them has them recorded in `result.json` under `learning_rates`, so a run can be repeated. A rate of zero is refused.

## The night plan

The preflight turns the measured rate and the measured checkpoint size into a plan, and writes it into `status.json` under `preflight` before the base loads. The trainer also logs it as `plan: ...`.

| Field | Meaning |
|---|---|
| `preflight.plan.requested` | Steps, tokens, checkpoints and disk for this run's `max_steps`. |
| `preflight.plan.8h` / `plan.12h` | What fits in 8 and 12 hours at the measured rate. |
| `preflight.plan_line` | One plain sentence: hours, steps, tokens, passes, checkpoints made and kept, GB on disk, free GB, and the earlier loss line. |
| `preflight.checkpoints_made` / `checkpoints_kept` | From `max_steps`, `save_steps` and `keep_checkpoints`. |
| `preflight.need_bytes` | Peak disk: kept checkpoints plus the one being written, plus 0.5 GB, plus the merged export copy. |

`dataset_train_tokens` is the count the token check uses, and `mix_tokens` (optional, hand-written) is the count the pass figure uses. If `mix_tokens` is absent the plan uses `dataset_train_tokens`, and if that is absent the preflight's own token measure (the token cache's train shards, or a scaled sample). `checkpoint_bytes` is the newest complete checkpoint on this base, not a guess; when no checkpoint exists yet, the disk check uses 2 GB and says so. A run whose peak does not fit the free space on its drive is refused before the base loads, with both numbers in the message. The plan's `export_bytes` and `disk_total_bytes` add the 3.46 GB merged copy; the check covers the run drive, while the target model drive remains a site handoff.

## Written by the site, not by you

`model_path`, `dataset_path`, `run_id`, `snapshot_id`, `base_tokens`, `base_step`, `disabled_sidecars`. They record what the run actually used, so a later reader can rebuild it. The rebuilt site writes `model_path` (absolute), `dataset_path` and `seq_len` (from the page's `context`) beside its own job keys, all in `runs/<run_id>/config.json`.

## Rules the schema enforces

- `max_steps = 0` and `epochs <= 0` is rejected: a run needs a stop condition.
- `seq_len` above 32768 is rejected, matching the page's maximum. The default is 8192: measured 2026-12-12, 8192 fits the 12 GB card and 32768 spills into system memory. The page warns above 8192 and does not block the choice.
- `ram_percent` above 60 is rejected, so one run cannot take the whole machine.
