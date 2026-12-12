---
title: 10 Architecture
tags: [index, architecture]
status: in progress
updated: 2026-12-12
path: bubba
---

How the pieces fit: a frozen base, a small adapter, a wrapper that adds memory, and a server that puts it on a port.

The parts, and what is real today:

- [[The Base and Its Layers]]: LFM3-1.7B, 24 layers, 256k context. Planned; none of it is measured here yet.
- [[The Adapter and Sidecars]]: the hand-rolled LoRA path and the sidecar bus. The adapter code exists; the LFM3 targets are not wired.
- [[The Wrapper]]: `bubba/cognition`, the memory, graph and J-Space code. In progress; the store is empty.
- [[Serving]]: the HTTP server and the two engines the site can drive. The server is real; the LFM3 GGUF is not built.

## The shape

```
site (127.0.0.1:8765)
  -> trainer (4-bit, frozen base + adapter)
  -> serving wrapper (127.0.0.1:8000, OpenAI-like API)
        -> base weights (Hugging Face folder or GGUF)
        -> memory store (SQLite + vectors + graph)
```

The wrapper costs no video memory. The model and the memory run in different processes, and the site talks to both.

## What the new base changes

- The old home had a custom 1.785B decoder with a sidecar bus. The new base is stock LFM3, loaded by `transformers` from a folder or served from GGUF by llama.cpp.
- Two thirds of the layers are convolution. The old adapter reached only `nn.Linear`. Convolution targets are the main trainer job and are not built.
- The old model's geometry classes are gone from this folder. `bubba/config.py` holds paths only.

## Open questions

- Does the convolution adapter train at all on a 12 GB card? Phase 2 answers it.
- Does 256k fit with an 8-bit cache? Phase 9 measures it.
