---
title: Release Plan
tags: [release, gguf, model-card]
status: planned
updated: 2026-12-13
summary: The release artefacts, open work and publish order.
path: docs
---

The release is one base plus one adapter, published as GGUF at two quantisations, with a model card that states the licence, the context and the measured speed.

## The artefacts

| Artefact | Form | State |
|---|---|---|
| Base | Bubba1.7b (LFM3-1.7B), frozen, GGUF | Base and GGUF exist |
| Adapter | A `safetensors` file and `adapter.json`, loaded with a flag | Not trained |
| Quantisations | Q5_K_M and Q6_K, with imatrix | Planned |
| Wrapper | The Python memory and serving process | Code here, not packaged |
| Model card | The licence, the context, the measured speed, the limits | Drafted: `MODEL_CARD.md` |
| Serve command | One command at 256k | Not wired for Bubba1.7b |

## The gate

A clean machine with one 12 GB card follows the model card and gets a 256k chat.

## What the card must state

- The base's licence and its revenue cap. See [[Licence]].
- The context: 256k, and the measured speed at 8k, 32k, 128k and 256k.
- The exact quantisation and the imatrix.
- What it cannot do: no vision, and the measured misses on the target table.
- Every number measured, with the date and the test that made it.

## The speed table

| Context | Hard floor (tokens/s) | Glory target | Kind |
|---|---:|---:|---|
| 8k | 120 | 200 to 300 | Provisional |
| 32k | 45 | 60 | Provisional |
| 128k | 22 | 30 | Provisional |
| 256k | 14 | 20 | Provisional |

The floors are a starting point, not a verdict. Every speed test reports prompt reading and generation as two numbers and never mixes them.

## What is not built

- No adapter.
- No released model card (the draft is in the repo).
- The base is public at `MrBubbaJ/Bubba1.7b`; the release weights are not uploaded.

The code is MIT licensed in `LICENSE`. The weights are not covered by that licence and follow the base licence.
