---
title: 10 Architecture
tags: [index, architecture]
status: in progress
updated: 2026-12-13
path: bubba
---

How the pieces fit: a frozen base, a small adapter, a wrapper that adds memory, and a server that puts it on a port.

The parts, and what is real today:

- [[Base Model 2026-12-13]]: our published Bubba1.7b base, the 22T source and our untrained starting point.
- [[Answer Budget 2026-12-13]]: the 16,384-token answer budget, the context ceiling and the measured cap result.
- [[The Base and Its Layers]]: Bubba1.7b (LFM3-1.7B), 24 layers, 256k context. Planned; none of it is measured here yet.
- [[The Adapter and Sidecars]]: the hand-rolled LoRA path and the sidecar bus. The adapter code exists; the Bubba1.7b targets are not wired.
- [[The Wrapper]]: `bubba/cognition`, the memory, graph and J-Space code. In progress; the live store is present at `E:/BubbaAIv2/store/memory.sqlite3` (222 memory records on 2026-12-12), J-Space capture is not built.
- [[Serving]]: the HTTP server and the two engines the site can drive. The server is real; the Bubba1.7b GGUF is built and served (`F:/bubba-cache/lfm3/LFM3-1.7B-F16.gguf`).

## The shape

```
site (127.0.0.1:8765)
  -> trainer (4-bit, frozen base + adapter)
  -> bubba.serving (llama.cpp release path, proxy on 127.0.0.1:8090)
        -> llama-server child -> GGUF base weights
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
