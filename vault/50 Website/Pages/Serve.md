---
title: Serve
tags: [website, page, serve, llamacpp]
status: live
updated: 2026-12-12
path: TrainWebsite/web/site/pages.js
route: /serve
api: /api/v2
---

# Serve

Serve starts one model on the local card from the rebuilt site. The release path is llama.cpp: the page starts the serving owner's backend (`python -m bubba.serving --engine llamacpp`), which starts `llama-server` from `configs/serving-llamacpp.json` and puts a loopback proxy in front of it. PyTorch is the second choice, selectable; it needs a model folder and torch, and never starts beside the first.

## What the page shows

- The engine choice: **llama.cpp** (release path, no torch) or **PyTorch** (development).
- For llama.cpp: the model name, alias and GGUF file, the cache type and the config path, all read from `configs/serving-llamacpp.json`. The page holds no flag list and no command of its own.
- Context: 4,096 to 262,144 tokens. Above 32,768 it shows a plain warning and still starts. Outside the range the API refuses with the numbers in the message.
- The port the site talks to. A busy port is refused before anything starts.
- When the server is up, the server's own state: engine, alias, file, context, key and value cache type, llama-server pid and port, the site port, the load time, and the exact command the server ran.
- The backend's own `/health` body, shown whole under "The server's own /health, unchanged". The site passes it through and changes no field.
- The last error in plain words when a start fails, and the job log.
- Tool calls: visibly off. The serving owner has not proved them, so the page offers no control that can turn them on.
- The one-card lease: a train, serve or capture holder blocks the others. One model on the card at a time.

## Calls

`GET /api/v2/serve/engines`, `/serve/status`, `/serve/health`, `/serve/estimate` (PyTorch only), `/serve/logs`, `/serve/fixed-eval-reports`; `POST /serve/start`, `/serve/stop`; `PUT /serve/gguf-path`.

## Tested and seen

- Measured 2026-12-12 on the RTX 3060 from the live site on port 8799: the page started `llama-server` (pid 8248) on model port 51722 with context 8,192 and q8_0 key and value cache. `/health` said ok, and the page showed the exact command and the raw health. A stop from the page ended the server; the model port closed and no `llama-server` stayed.
- `TrainWebsite/tests/test_serve_llamacpp.py` starts and stops the real backend through the same API calls the page makes, checks the health body is unchanged, refuses a second start (site 409, backend exit 3 with pid and port), shows the last error when a start fails, and refuses a context outside 4,096..262,144. It skips with a reason when the GGUF, `llama-server` or card is absent.
- The same test sends one chat turn through the running server; the answer named Paris.
- The page source test checks that the page reads `health.result`, `server.cache_type_k/v` and `status.command`, and holds no `-ctk`, `--jinja`, `-ngl` or `llama-server.exe` string.

Back to [[50 Website]].

## Open

- Tool calls are not proved and stay off.
- The page shows no VRAM figure for the llama.cpp child; the backend's state has no memory number.
- J-Space is not offered: it needs the PyTorch engine and a memory store.
- GGUF export returns `503 gguf_not_built`; the GGUF path setting is the folder for that future export.
- If the site process is killed hard instead of stopped, the backend refuses the next start with the leftover pid and port. The page shows that message; the fix is `taskkill /PID <pid>`.
