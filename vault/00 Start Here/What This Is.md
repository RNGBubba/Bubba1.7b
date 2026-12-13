---
title: What This Is
tags: [start, overview]
status: done
updated: 2026-12-12
summary: The parts of Bubba 1.7B and what each one does.
path: README.md
---

Bubba is one product in one folder: a frozen 1.7B base model, a LoRA adapter path, a memory and graph wrapper, and a local website that can train, serve, chat, code and evaluate.

The base is LFM3-1.7B from Liquid AI. It has 24 layers: 13 convolution, 5 sliding-window attention and 6 global attention. The adapter path measured that split on 2026-12-12: it reaches 153 linear modules in all 24 layers. Source: [[The Adapter Path]].

## The parts

| Part | What it does | State |
|---|---|---|
| The base | LFM3-1.7B, frozen, served as a GGUF | In use. `F:/bubba-cache/lfm3`, served as Q4_K_M through llama.cpp on 2026-12-12. |
| The adapter | A small trained add-on, loaded with a flag, never merged into the base file | Built. 153 linear modules in all 24 layers; no adapter is trained for release yet. |
| The wrapper | One Python process that adds memory, a graph, J-Space and retrieval. No video memory. | Memory is live; J-Space capture is not built. |
| The site | A local website on `127.0.0.1:8765` that drives training, serving, chat and eval | Live. Eight rebuilt pages; Train, Serve, Chat and Eval ran on 2026-12-12. |
| The vault | This Obsidian vault in the repo | Done. |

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
- To know what is missing: [[20 Trainer]] and [[80 Release]].
