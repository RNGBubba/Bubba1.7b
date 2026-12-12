---
title: What This Is
tags: [start, overview]
status: done
updated: 2026-12-12
path: README.md
---

Bubba is one product in one folder: a frozen 1.7B base model, a trained adapter, a memory and graph wrapper, and a local website that can train, serve, chat, code and evaluate.

The base is LFM3-1.7B from Liquid AI. Liquid AI states 24 layers: 13 convolution, 5 sliding-window attention and 6 global attention. Source: the project plan, `bubba-ai-the-end-goal-and-the-plan-to-it.md`. That layer split is not measured on this machine yet; Phase 1 measures it.

## The parts

| Part | What it does | State |
|---|---|---|
| The base | LFM3-1.7B, frozen, published as GGUF | Planned. Nothing downloaded in this pass. |
| The adapter | A small trained add-on, loaded with a flag, never merged into the base file | Planned. The trainer exists; convolution-layer support is not built. |
| The wrapper | One Python process that adds memory, a graph, J-Space and retrieval. No video memory. | In progress. The code is here; the store is empty. |
| The site | A local website on `127.0.0.1:8765` that drives training, serving, chat and eval | In progress. The skeleton is here; the rebuild is a later pass. |
| The vault | This Obsidian vault in the repo | Done for this pass. |

## What it is not

- It is not a new base model trained from scratch. The base is pretrained and stays frozen.
- It does not have vision. LFM3 has no image part.
- It does not call a cloud service. Everything runs on this PC.
- It does not write to `C:`. The code, the data, the weights and the backups live on `E:` and `F:`.

## Why a new folder

`E:\BubbaAI` holds the old custom 1.785B decoder and its run history. It stays exactly as it is, as the fallback. The new home holds only what the new build needs, so no old assumption can leak in. [[The Move]] has the full inventory.

## Where to go next

- To run it: [[How to Run It]].
- To see the architecture: [[10 Architecture]].
- To know what is missing: [[Test Run 2026-12-12]] and [[20 Trainer]].
