---
title: Hardware Budget
tags: [trainer, hardware, vram]
status: in progress
updated: 2026-12-12
summary: The measured RTX 3060 card, its limits and the training budget.
path: TrainWebsite/trainer/train.py
---

The card is one RTX 3060 with 12 GB, and every training choice is a trade inside that number, so a run states its peak, its speed and its batch rather than its hopes.

## The measured card

- Total video memory: 12,288 MiB, which is 12.0 GiB (12.88 decimal GB). `nvidia-smi` reports 12,288 MiB; the old build measured 12.88 GB with `torch.cuda.get_device_properties(0).total_memory`.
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

Measured on 2026-12-12, on the copy at `F:/bubba-cache/scratch/lfm3-gate`:

| Gate | Target | Measured | Result |
|---|---:|---:|---|
| Peak video memory | 9 GB or less | 3.854 GiB | pass |
| Training speed | 400 tokens/s or more | 939.0 tokens/s | pass |
| Loss fall over 400 steps | 0.15 or more | 3.213 (3.97135 to 0.75861) | pass |
| Bad numbers | none | 0, 0 skipped steps | pass |
| A real answer after the run | yes | two answers, both at end of text | pass |

The 400 steps used batch 1, `seq_len` 2,048, r=16, and the full adapter path: 153 modules, 16.47M trainable weights, 365,226 tokens.

## What a longer sequence costs

Batch 1, measured on a 45,532-token document so every step was that long:

| Sequence length | Peak card memory | Training speed |
|---:|---:|---:|
| 2,048 | 3.890 GiB | 1,027 tokens/s |
| 8,192 | 8.276 GiB | 954 tokens/s |
| 32,768 | 12,012 MiB used, 19.0 GB reserved | 86 tokens/s (380.8 s for one step) |

The card holds 12.0 GiB. 32,768 does **not** fit: the step used 12,012 MiB and reserved 19.0 GB, so it spilled into host memory, which is why one step took 380.8 s at 86 tokens/s and about 60 W. Do not plan a run at that length on this card. 8,192 costs 4.4 GiB more than 2,048 and keeps its speed; that is the useful upper bound for a real run today.

With `packing: false`, a `seq_len` above the longest row changes nothing: measured at 4,467 tokens over 3 steps for 2,048 and 32,768 alike.

## What the old build measured

- The weight copy before a run was 13.8 GB, measured, for the old 1.785B export. The new base is much smaller; the copy is an estimate until it runs.
- Running the two per-token sidecars in Python made the CPU the bottleneck at 4096 tokens, which is why `fast` mode exists.

## Rules

- Do not start a run without the Doctor check. It proves CUDA, the 4-bit path and the card.
- Do not shrink the context to hide a memory problem. Write the measured number and say it.
- If the gate misses, say by how much. A missed gate with a number is useful; a passed gate with no number is not.
