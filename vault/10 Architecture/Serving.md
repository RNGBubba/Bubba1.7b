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

The site's Chat page sends through `/api/v2/chat/sessions/{id}/stream`. For tools it runs the serving owner's `ToolLoop` through `TrainWebsite/app/site_tools.py` and shows its own `token`, `tools`, `done` and `stopped` frames; it does not copy the server's raw memory or `jspace` fields.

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

The site picks the engine in its `/api/v2/serve/start` request (`llamacpp` or `pytorch`) and starts the backend's own CLI. The engine is chosen before a start and never swapped under a live answer.

The llama.cpp path runs `llama-server` as a child, keeps its flags in `configs/serving-llamacpp.json`, and puts a loopback proxy in front so the site's chat call, its stream frames and its `timings` do not change. One server at a time, and the exact command is in `result` of `/health`. Tool calls are parsed on that path: `--jinja` turns the template's `<tool_call>` text into `tool_calls`, and `tool_choice` names or refuses the call. The request, the raw reply and the test are in [[The llama.cpp Serving Path]].

## The cache is off on purpose

Every decode step re-reads the prefix. That is not a missing feature: the base's own key/value cache repeats one token after the first (` Paris#######################`), so serving never uses it. `allow_cache=True` on `TransformersBackend` is the only opt-in, and no server path passes it. What happens, the measurement and what must be true before the cache returns: [[The Base Cache Defect]].

An answer that still collapses is an error, not a short answer: `generate` and `generate_stream` raise `kvgen.RepeatLoop`, the HTTP server answers `500` with code `degenerate_answer`, and a stream ends with an error frame.

## Measured limits

Measured on 2026-12-12: LFM3-1.7B-Base served from `F:/bubba-cache/lfm3` as bf16 on the RTX 3060, 2,048-token limit, no adapter. One chat question through `create_server` returned a real 64-token answer at **26.82 decode tokens/s**, with a 352.2 ms prefill for 22 prompt tokens. Every forward passes `use_cache=False`; with the config default implicit the same answer ran at 22.33 tokens/s. The full text and the `/health` fields are in [[The Base Cache Defect]].

The old build's context estimate (`TrainWebsite/app/estimate.py`) is real code: weights, cache, attention blocks, last-token logits and activations, with the card read from the machine. Its verdict bands are 0.50 fits easily, 0.80 fits, 1.00 tight, above that will not fit.

The llama.cpp curve at 4,096, 8,192, 32,768, 131,072 and 262,144 is measured through the release path in [[The llama.cpp Serving Path]]. The estimate's 10% target is still open.

The base alone can answer with reasoning text, as the answer in [[The Base Cache Defect]] does. That is the model, not a serving fault. A chat template that turns thinking off puts the answer in `content` instead.

## The wrapper contract

The server imports `bubba.tokenizer` to render the chat template and `bubba.tool_calls` to parse native tool calls. Those two modules are in the new folder, so the server imports without the old model code.
