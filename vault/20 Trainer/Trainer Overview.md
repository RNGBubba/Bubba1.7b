---
title: Trainer Overview
tags: [trainer, overview]
status: in progress
updated: 2026-12-13
summary: The trainer modules, the run lifecycle and the config keys.
path: TrainWebsite/trainer
---

The trainer is a folder of small modules: one loads, one wraps, one trains, one records, and one exports, and each has a single job. The base is Bubba1.7b, an unmodified copy of LFM3-1.7B; the architecture key in the base config stays `lfm3`.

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
| `merge_stream.py` | Streams a merge without holding two full copies in RAM. |
| `pretokenize.py` | Writes a token cache before a run. |
| `model_profile.py` | Reads the geometry from the model folder, refuses an old base, checks that every layer type has an adapter, builds the per-type rate groups. |
| `baseguard.py` | Hashes the base weights before and after a run, and fails when one changed. |
| `runresult.py` | Writes `result.json` once, on every way out of a run. |
| `kvgen.py` | The only generation helper: cache off by default, and a guard that catches an answer that collapses to one token. |
| `rollback.py` | Restores a previous adapter and proves the base did not move. |

## The base name

The base is Bubba1.7b, an unmodified copy of LFM3-1.7B by Liquid AI. `model_profile.py` uses `lfm3` as the architecture key from the base config and refuses a different base with a message that names the Bubba1.7b export. `recordbase.py` records a vendor refresh with the reason `Bubba1.7b vendor refresh`. The preflight mix line says `Bubba estimate`; the shard file is still `configs/mix-lfm3.json` because it is tokenizer data.

## How a run starts

The site writes `TrainWebsite/runs/<run_id>/config.json` and starts `train.py --config <path>` under the interpreter named by `trainer_python` in `configs/paths.json` (here `E:/BubbaAI/.venv/Scripts/python.exe`; the site's own environment has no torch). The trainer reads the config, sets the RAM cap, refuses if another trainer is live on the card, reads the model's own geometry, hashes the base, loads the model in 4-bit, wraps every linear layer, checks that every layer type got an adapter, and writes every step to `metrics.jsonl`. When the process ends, `result.json` says what happened.

A run started by hand is the same command. That is the contract: the site adds no training behaviour of its own.

## What the trainer does not do

- It does not download weights. The model folder must exist and pass the hash check.
- It does not choose a dataset or pack it. The site does that before the run.
- It does not push anything. Export is local.
- It does not train the depthwise `nn.Conv1d` kernel. Every conv layer's projections and feed-forward blocks are trained; that one kernel is 0.011% of the model and has no linear form to wrap.
- It does not generate during training. When it does generate (the answer check), the cache is off: see [[The Adapter Path]].

## Design rules

- No Unsloth, no TRL, no PEFT. Plain PyTorch, Transformers and bitsandbytes.
- One trainer per card. A second one exits with code 2 and names the live run.
- A stop is a file named `STOP` in the run folder. The loop checks it between steps.
- Every number in `metrics.jsonl` comes from a real tensor or a real clock.
