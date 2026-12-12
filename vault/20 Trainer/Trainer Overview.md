---
title: Trainer Overview
tags: [trainer, overview]
status: in progress
updated: 2026-12-12
path: TrainWebsite/trainer
---

The trainer is a folder of small modules: one loads, one wraps, one trains, one records, and one exports, and each has a single job.

## The files

| File | Job |
|---|---|
| `train.py` | The loop: load, freeze, wrap, train, evaluate, checkpoint, stop. |
| `lora.py` | The hand-rolled LoRA: `LoRALinear`, expert adapters, save and load. |
| `data.py` | Parquet shard reading, packing, batching and a token cache. |
| `export.py` | Merge an adapter into a full folder, or write a GGUF. |
| `checkbase.py` | Compare a folder's disabled sidecars with what the adapter trained. |
| `doctor.py` | Checks the machine and the environment before a long run. |
| `internals.py` | The one-shot J-Space capture process. |
| `rag_trace.py` | Replays retrieval on a throwaway store and records every step. |
| `memory_limit.py` | Applies the run's RAM cap as a real process limit. |
| `compat.py` | One shim for a Transformers quantiser bug with no parallel plan. |
| `expert_kernel.py` | Counts routed experts per step for the stock MoE path. |
| `merge_stream.py` | Streams a merge without holding two full copies in RAM. |
| `pretokenize.py` | Writes a token cache before a run. |

## How a run starts

The site writes `TrainWebsite/runs/<run_id>/config.json` and starts `python train.py --config <path>`. The trainer reads the config, sets the RAM cap, refuses if another trainer is live on the card, loads the model in 4-bit, wraps the linear layers, and writes every step to `metrics.jsonl`.

A run started by hand is the same command. That is the contract: the site adds no training behaviour of its own.

## What the trainer does not do

- It does not download weights. The model folder must exist and pass the hash check.
- It does not choose a dataset or pack it. The site does that before the run.
- It does not push anything. Export is local.
- It does not train a convolution layer today.

## Design rules

- No Unsloth, no TRL, no PEFT. Plain PyTorch, Transformers and bitsandbytes.
- One trainer per card. A second one exits with code 2 and names the live run.
- A stop is a file named `STOP` in the run folder. The loop checks it between steps.
- Every number in `metrics.jsonl` comes from a real tensor or a real clock.
