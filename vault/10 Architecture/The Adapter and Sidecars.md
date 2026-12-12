---
title: The Adapter and Sidecars
tags: [architecture, adapter, lora, sidecar]
status: in progress
updated: 2026-12-12
path: TrainWebsite/trainer/lora.py
---

The adapter is a small trained add-on that sits beside the frozen base; the sidecar bus is the old base's way to attach extra modules, and only part of it carries into the new build.

## The adapter, as built

`TrainWebsite/trainer/lora.py` wraps every `nn.Linear` leaf, including bitsandbytes `Linear4bit`, except the tied top-level LM head. Each wrapper keeps the frozen base weight and adds a rank-`r` update. The update starts at zero, so an untrained adapter is exactly the base.

- `LoRALinear`: the frozen projection plus `B @ A`, scaled by `alpha / r`.
- Dropout applies to the input of the low-rank path only.
- The low-rank path runs in the adapter's dtype, which is the base weight's dtype.
- `save_adapter` writes a `safetensors` file plus `adapter.json`.
- `load_adapter_into` restores an adapter into a fresh model.
- `trainable_parameters` reports what actually trains.

Measured: the old build trained with rank 16 and alpha 32 by default. That is a default, not a result for LFM3.

## What is not built

- **Convolution layers.** LFM3 has 13 convolution layers and they are not `nn.Linear`, so today two thirds of the model would stay frozen. The plan is a convolution adapter with the same rank and scale controls, plus a test that proves gradients reach all three layer types.
- **The frozen-base check.** Hash the base before and after a run; any change fails the run.
- **Per-type learning rates.** One rate for attention, one for convolution, one for sidecars.
- **Continued training.** Loading a merged checkpoint and training again.

## The sidecar bus

The old base had a `LatentBus` that attached optional modules by name, and `train_mode` selected `fast`, `full` or `core`. A stock LFM3 model has no bus. The trainer already treats "no bus" as normal: nothing to disable is not an error.

The target is a sidecar wrapper that attaches beside the base without editing base weights. It is planned, not built. The old bus code stays in `E:\BubbaAI`.

## Where the report lands

Each run writes the exact disabled list into `adapter.json` as `disabled_sidecars`. A merged export copies that list into `config.json`, so the graph can be checked against what was trained.
