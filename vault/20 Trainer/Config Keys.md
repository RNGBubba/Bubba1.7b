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
| `expert_lora_r` | none | Expert-block adapter rank for a stock MoE. None leaves experts alone. |
| `expert_lora_alpha` | 0 | Expert adapter scale. |
| `expert_lora_int8` | false | Store experts as int8 to fit a 7B MoE on 12 GB. |
| `expert_host_quantise` | false | Quantise experts on the host before the move to the card. |

## Memory and speed

| Key | Default | Effect |
|---|---|---|
| `load_in_4bit` | true | NF4 4-bit base. Needs CUDA. |
| `gradient_checkpointing` | true | Trade compute for memory. |
| `ram_percent` | 60 | Real process RAM cap, 0 to 60. 0 means no cap. |
| `train_mode` | `fast` | `full`, `fast` or `core`. On a stock model with no bus, every value is the same. |
| `expert_kernel` | true | One grouped multiply over experts instead of a Python loop. It does nothing when the base has no experts. |
| `legacy_moe_adapters` | false | The one flag for the expert keys. Off by default; refused when the base is LFM3. See `expert_lora_r`, `expert_lora_int8`, `expert_host_quantise`. |
| `resume_from` | none | Path to a checkpoint folder to continue from. May point at another run's checkpoint; the log says so and the shapes are checked on load. |
| `answer_check` | false | After the final checkpoint, generate two short answers with the adapter, cache off, and record them in `result.json`. |
| `answer_prompts` | two prompts | The prompts the answer check uses. |

The three block rates are separate optimiser groups. A config that sets none of them behaves as before; a config that sets them has them recorded in `result.json` under `learning_rates`, so a run can be repeated. A rate of zero is refused.

## Written by the site, not by you

`model_path`, `dataset_path`, `run_id`, `snapshot_id`, `base_tokens`, `base_step`, `disabled_sidecars`. They record what the run actually used, so a later reader can rebuild it. The rebuilt site writes `model_path` (absolute), `dataset_path` and `seq_len` (from the page's `context`) beside its own job keys, all in `runs/<run_id>/config.json`.

## Rules the schema enforces

- `max_steps = 0` and `epochs <= 0` is rejected: a run needs a stop condition.
- `seq_len` above 32768 is rejected, matching the page's maximum. The default is 8192: measured 2026-12-12, 8192 fits the 12 GB card and 32768 spills into system memory. The page warns above 8192 and does not block the choice.
- `ram_percent` above 60 is rejected, so one run cannot take the whole machine.
