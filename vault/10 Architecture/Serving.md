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

## Measured limits

Nothing in this pass served a model. The old build's context estimate (`TrainWebsite/app/estimate.py`) is real code: weights, cache, attention blocks, last-token logits and activations, with the card read from the machine. Its verdict bands are 0.50 fits easily, 0.80 fits, 1.00 tight, above that will not fit.

Planned for Phase 9: the measured curve at 8k, 32k, 128k and 256k, and an estimate within 10% of reality.

## The wrapper contract

The server imports `bubba.tokenizer` to render the chat template and `bubba.tool_calls` to parse native tool calls. Those two modules are in the new folder, so the server imports without the old model code.
