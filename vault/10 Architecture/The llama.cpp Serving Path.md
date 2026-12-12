---
title: The llama.cpp Serving Path
tags: [serving, llamacpp, gguf, measured]
status: done
updated: 2026-12-12
path: bubba/serving/llamacpp.py
---

The release path is a GGUF file read by `llama-server`, not the Python model. `bubba/serving/llamacpp.py` starts that child, waits for its health, and puts a thin loopback proxy in front of it. The proxy passes `/v1/*` through raw, so the site's chat call, its stream frames and its `timings` fields do not change. `python -m bubba.serving --engine llamacpp` runs in the project's venv, which has no torch; the Python backend is imported only after the engine check.

## How it runs

- The flags and paths come from `configs/serving-llamacpp.json`. The command is built from that file, never from constants in the code.
- One server at a time. A file lock at `.cache/llamacpp/server.lock` refuses a second start with the running pid and port. If a parent dies without stopping its child, the next start reads `server.json`, sees the old server still answering `/health`, and refuses with that pid instead of starting a second model on the card.
- The health gate polls the child's `/health` until it says `ok`, and records the load time.
- The exact argv goes into the log header, into the state file, into `result` of `/health`, and into the banner the CLI prints before it serves.
- `Ctrl+C` and `Ctrl+Break` stop the child and remove the state file. Exit codes: `2` config or context, `3` already running, `1` startup failure.
- `--memory-store` and `--jspace` are refused with a plain message: the child has no hidden states, and memory stays around this server in the site.

## The exact command

This is the measured 262,144-token command. The port is chosen free at each start; everything else is fixed by the config.

```text
E:\BubbaAI\tools\llama-b13132-cuda12\llama-server.exe -m F:\bubba-cache\lfm3\LFM3-1.7B-F16.gguf --alias lfm3 -ngl 999 -c 262144 -ctk q8_0 -ctv q8_0 -fa on -np 1 --host 127.0.0.1 --port 50719 --seed 42 --cache-idle-slots --jinja --chat-template-file F:\bubba-cache\lfm3\chat_template.jinja --chat-template-kwargs {"enable_thinking":false}
```

| Flag | Why |
|---|---|
| `-ngl 999` | every layer on the GPU |
| `-c 262144` | the context of this row; 4,096 to 262,144 is allowed |
| `-ctk q8_0 -ctv q8_0` | 8-bit key and value cache |
| `-fa on` | flash attention |
| `-np 1` | one slot |
| `--cache-idle-slots` | keep the prompt cache between requests |
| `--jinja` | the chat template drives the turn, and it is the native tool-parse path in this build |
| `--chat-template-kwargs {"enable_thinking":false}` | the answer goes to `content`, not to reasoning |

`--tool-call-parser` does not exist in build b13132 (`llama-server --version`: 1.1.1-dev, commit 756aea708). The config's `tool_call_parser` is null, and the code passes the flag only if `--help` lists it, so a newer build can turn it on without a code change. This build logs a deprecation warning for `enable_thinking` in `--chat-template-kwargs` and suggests `--reasoning off`; the flag still works here, and the answers land in `content`.

## Measured

Measured on 2026-12-12 on the RTX 3060 (12 GB), LFM3-1.7B-F16.gguf from `F:/bubba-cache/lfm3`, CUDA build b13132. One server per row, stopped before the next started. Each row: load, one tiny warmup request (the first request pays CUDA graph capture), then a document with the code at the top and a question at the end, temperature 0, 64 answer tokens maximum. The speeds come from the shipped command. After each row a second short start adds `-lv 4` and sends one tiny request; that flag changes logging only, not allocation, and it is how llama.cpp prints its buffer sizes.

Prompt speed and generation speed are separate columns: prompt tokens per second is llama.cpp's `prompt_per_second`, generation is its `predicted_per_second`. Wall time is the whole request. "Buffers" is llama.cpp's own model, KV and compute allocation. The script also records the card-wide used figure, but the card is shared with the desktop and that figure is not a per-model number, so it is not the table.

| Context | Prompt tokens | Prompt tok/s | Generated tok/s | Buffers MiB | Wall s | Load s |
|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 3,385 | 3,037.9 | 62.1 | 3,393 | 1.9 | 6.55 |
| 8,192 | 7,361 | 3,134.3 | 47.9 | 3,423 | 3.2 | 7.70 |
| 32,768 | 31,077 | 4,237.3 | 52.4 | 3,627 | 8.2 | 7.67 |
| 131,072 | 125,997 | 3,836.0 | 37.9 | 4,527 | 34.0 | 5.83 |
| 262,144 | 252,557 | 2,575.6 | 37.5 | 5,727 | 99.3 | 6.71 |

The run writes `reports/llamacpp_measure_<date>.json` (gitignored); this machine's is `reports/llamacpp_measure_2026-12-12.json`. The short rows are cold: the card was still ramping (load 5.8 to 7.7 s against 3.5 s on a warmer pass) and an earlier pass on the same command read 7,173.6 prompt tokens/s and 79.4 generated tokens/s at 4,096. The 262,144 row agrees with that warmer pass within 3% (2,575.6 against 2,649.1 prompt tokens/s). The card is shared with the desktop, so short rows move by a factor of two; the long row is the steady-state number. Generation rows are about 40 tokens, so the generated column carries sampling noise (27.1 on the warmer pass against 37.5 here at 262,144); the prompt column is the reliable one.

The 262,144 prompt is 252,557 tokens, not 262,144: repeating the filler lets the tokenizer merge across the seams and the builder stops short. The window was 262,144. Buffers grow from 3,393 MiB at 4,096 to 5,727 MiB at 262,144; the weights are 3.3 GB and the KV cache grows with the window.

The answer at 262,144, whole:

> The lighthouse keeper's secret code is 47-B. She writes "The sea was calm that evening, and the lamp turned slowly above the rocks" one line each day in her log.

It names the code that sat at the top of a 252k-token prompt and does not loop.

## Limits

- Context is 4,096 to 262,144. Below and above are refused with the numbers in the message (`exit 2`). Above 32,768 the server warns in plain words about slow prompt reads and more than a gigabyte of cache, and still starts.
- One slot, one model, one server. There is no batching and no second instance.
- The KV cache is 8-bit in this config. This pass did not compare answer quality at both widths, so it claims speed and memory, not quality.
- Flash attention and q8_0 KV are what the config sets. A different build may not support both; the start fails with the log tail in the error.
- Tool calls were not exercised end to end in this pass. The path keeps `--jinja`, and the config can pass a parser flag when a build offers one.
- The base alone can answer with reasoning text. That is the model, not the serving path; this path asks for thinking off, so the chat answer lands in `content`.
- The CLI's `--host`, `--default-max-len` and `--default-max-tokens` are not read on this path: the config's loopback host and `--max-model-len` decide.
- The model file is F16 on `F:`. No conversion was needed; the GGUF exists and the build's converter was not run.

## What still needs the site

1. `TrainWebsite/app/llamacpp.py` builds its own command and looks for `E:\BubbaAIv2\tools\llama-b13132-cuda12\llama-server.exe`; that folder does not exist. The site should start `python -m bubba.serving --engine llamacpp --port <port> --max-model-len <limit>`, or point its builder at `E:\BubbaAI\tools\...` and read the same config. Two flag lists will drift.
2. The site rebuilds health from `/props` and reports `kv_cache.store: f16`. This server reports q8_0, one slot and the exact command in `/health`; the site should pass that through for this engine.
3. The site's job runner chooses the interpreter. This backend runs in `E:\BubbaAIv2\.venv` without torch; the trainer owner owns that runner.
4. Memory and J-space stay in the site and the Python engine. The child cannot capture hidden states, so `--jspace` is refused here.

## Reproduce

```powershell
# the path, the flags, the bounds and one real answer through the proxy
E:\BubbaAIv2\.venv\Scripts\python.exe -m pytest tests\test_serving_llamacpp.py -q

# the CLI the site will call
E:\BubbaAIv2\.venv\Scripts\python.exe -m bubba.serving --engine llamacpp --port 8090

# the five measured rows; writes reports/llamacpp_measure_<date>.json
E:\BubbaAIv2\.venv\Scripts\python.exe scripts\measure_llamacpp.py
```

## Back to

- [[Serving]] for the request path and the Python engine.
- [[The Base Cache Defect]] for why the Python engine decodes on the full prefix.
