---
title: Serving
tags: [architecture, serving, api]
status: in progress
updated: 2026-12-12
path: bubba/serving
---

Serving is one HTTP server that answers like OpenAI's chat API and keeps one model loaded, with a second engine option for llama.cpp.

## The server

`bubba/serving/server.py` is a threaded HTTP server. It offers:

- `GET /health`: liveness, model name, context, memory and J-Space flags.
- `GET /v1/models`: the loaded model.
- `POST /v1/chat/completions`: chat, with `stream: true` for server-sent events.
- `POST /v1/completions`: raw text completion.

The site's Chat page sends a normal chat request and copies the frames through, so the page sees the server's own `memory`, `jspace`, `timings` and `usage` fields.

Start it on `127.0.0.1:8000`:

```powershell
.\.venv\Scripts\python.exe -m bubba.serving --model <folder> --port 8000
```

The bind is loopback only. `BUBBA_SERVING_ALLOW_REMOTE=1` lifts that, and it is unsafe: there is no authentication, so anyone who reaches the port can use the model and read the memory store.

## The two engines

| Engine | How it loads | Use |
|---|---|---|
| `pytorch` | `TransformersBackend`, 4-bit from a folder | Training checks and quick local runs |
| `llamacpp` | A GGUF file through llama.cpp | The release path and 256k serving |

The site picks the engine in `TrainWebsite/data/serving.json`. The engine is chosen before a start and never swapped under a live answer.

## The cache is off on purpose

Every decode step re-reads the prefix. That is not a missing feature: the base's own key/value cache repeats one token after the first (` Paris#######################`), so serving never uses it. `allow_cache=True` on `TransformersBackend` is the only opt-in, and no server path passes it. What happens, the measurement and what must be true before the cache returns: [[The Base Cache Defect]].

An answer that still collapses is an error, not a short answer: `generate` and `generate_stream` raise `kvgen.RepeatLoop`, the HTTP server answers `500` with code `degenerate_answer`, and a stream ends with an error frame.

## Measured limits

Measured on 2026-12-12: LFM3-1.7B-Base served from `F:/bubba-cache/lfm3` as bf16 on the RTX 3060, 2,048-token limit, no adapter. One chat question through `create_server` returned a real 64-token answer at **26.82 decode tokens/s**, with a 352.2 ms prefill for 22 prompt tokens. Every forward passes `use_cache=False`; with the config default implicit the same answer ran at 22.33 tokens/s. The full text and the `/health` fields are in [[The Base Cache Defect]].

The old build's context estimate (`TrainWebsite/app/estimate.py`) is real code: weights, cache, attention blocks, last-token logits and activations, with the card read from the machine. Its verdict bands are 0.50 fits easily, 0.80 fits, 1.00 tight, above that will not fit.

Planned for Phase 9: the measured curve at 8k, 32k, 128k and 256k, and an estimate within 10% of reality.

## The wrapper contract

The server imports `bubba.tokenizer` to render the chat template and `bubba.tool_calls` to parse native tool calls. Those two modules are in the new folder, so the server imports without the old model code.
