---
title: Hardware Budget
tags: [trainer, hardware, vram]
status: in progress
updated: 2026-12-12
path: TrainWebsite/trainer/train.py
---

The card is one RTX 3060 with 12 GB, and every training choice is a trade inside that number, so a run states its peak, its speed and its batch rather than its hopes.

## The measured card

- Total video memory: 12.88 GB, measured by `torch.cuda.get_device_properties(0).total_memory` in the old build's estimate tests.
- One trainer at a time. A second trainer exits with code 2 and names the live run and its step.
- RAM cap: the run's `ram_percent` is applied as a real process limit before the model loads.

## The memory levers

| Lever | Effect | Cost |
|---|---|---|
| 4-bit NF4 base | About 0.9 to 1.1 GB of weights for 1.7B (estimate) | Small quality loss |
| Gradient checkpointing | Cuts activation memory a lot | Slower step |
| Batch 1 plus accumulation | Same effective batch in less memory | More steps |
| Sequence length | Cache and activations grow with it | Shorter training context |
| 8-bit KV cache | Half the cache at long context | Small quality risk; planned |

## Phase 1 gate, for LFM3

| Item | Target | Kind |
|---|---:|---|
| Peak video memory | 9 GB or less | Gate |
| Training speed | 400 tokens a second or more | Gate |
| Loss fall over 400 steps | 0.15 or more | Gate |
| Bad numbers (NaN, inf) | none | Gate |
| A real answer after the run | yes | Gate |

These are targets from the plan, not measurements. Nothing has trained LFM3 yet.

## What the old build measured

- The weight copy before a run was 13.8 GB, measured, for the old 1.785B export. The new base is much smaller; the copy is an estimate until it runs.
- Running the two per-token sidecars in Python made the CPU the bottleneck at 4096 tokens, which is why `fast` mode exists.

## Rules

- Do not start a run without the Doctor check. It proves CUDA, the 4-bit path and the card.
- Do not shrink the context to hide a memory problem. Write the measured number and say it.
- If the gate misses, say by how much. A missed gate with a number is useful; a passed gate with no number is not.
