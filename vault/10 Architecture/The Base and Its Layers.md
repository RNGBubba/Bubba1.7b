---
title: The Base and Its Layers
tags: [architecture, base, lfm3]
status: planned
updated: 2026-12-12
path: bubba/serving/backend.py
---

The base is LFM3-1.7B from Liquid AI: a frozen, decoder-only model with 24 layers, 256k positions and three layer types, and it is the only model the new build is made for.

## The three layer types

| Type | Layers | What it does |
|---|---:|---|
| Convolution | 13 | Mixes neighbouring positions with a short filter. No attention matrix. |
| Sliding-window attention | 5 | Attention inside a window, so cost stays local. |
| Global attention | 6 | Attention over the whole context, which carries long-range recall. |

Measured: nothing. Source: the project plan (`bubba-ai-the-end-goal-and-the-plan-to-it.md`). Phase 1 opens the real `config.json` and records the exact list, because a plan is not a measurement.

Estimate: 1.7B parameters, about 3.4 GB in bf16 and about 0.9 to 1.1 GB in 4-bit, weights only. The KV cache at 256k is the item to measure, not to guess.

## How it is loaded

- `TrainWebsite/trainer/train.py` loads the folder with `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`. It asks for 4-bit NF4 with double quantisation and a bf16 compute dtype when CUDA is present.
- `bubba/serving/backend.py` is the `TransformersBackend`. It loads a folder, keeps one model in memory and generates token by token.
- The site can also drive llama.cpp through `python -m bubba.serving --engine llamacpp --config configs/serving-llamacpp.json`; the site's `site_llamacpp.command` builds that command. The older `TrainWebsite/app/llamacpp.py` is unused dead code and is not the start path.

## Why the base stays frozen

The base is published as it is. Training changes only the adapter and the sidecars. That keeps the release file stable, makes rollback a folder swap, and means a bad adapter cannot corrupt the base.

Not built yet: the frozen-base hash check that proves the base did not change. It is in [[The Training Loop]] as a Phase 2 item.

## The licence

The base's licence allows use and publication with a revenue cap. It is not open source. See [[Licence]].
