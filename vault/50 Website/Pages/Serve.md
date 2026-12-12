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

- The engine choice: **llama.cpp** (release path, no torch) or **PyTorch** (development). PyTorch is marked development in its option text.
- For llama.cpp: the model name, alias and GGUF file, the cache type and the config path, all read from `configs/serving-llamacpp.json`. The page holds no flag list and no command of its own.
- Context: 4,096 to 262,144 tokens. Above 32,768 it shows a plain warning and still starts. Outside the range the API refuses with the numbers in the message.
- The port the site talks to. A busy port is refused before anything starts.
- When the server is up, the server's own state: engine, alias, file, context, key and value cache type, llama-server pid and port, the site port, the load time, and the exact command the server ran.
- **VRAM**, sourced and timed. The server's `/health` is read first; when it reports a byte count the line says "the server's /health" and the moment. When it does not, the site reads `nvidia-smi` and says "nvidia-smi" and the moment; the note says the number covers the whole card and can include another program. When neither can be read the line says "not reported", never zero. The value is read again on each status read; the line's time is the truth of that number.
- Tools: the page says tool calls are on in Chat for llama.cpp, and that the folder is set on Chat, not here. The old disabled checkbox is gone.
- The backend's own `/health` body, shown whole under "The server's own /health, unchanged". The site passes it through and changes no field.
- The last error in plain words when a start fails. The job's log button is shown only while a job runs; the full log stays in the backend log.
- The one-card lease: a train, serve or capture holder blocks the others. One model on the card at a time.

## Calls

`GET /api/v2/serve/engines`, `/serve/status`, `/serve/health`, `/serve/estimate` (PyTorch only), `/serve/logs`, `/serve/fixed-eval-reports`; `POST /serve/start`, `/serve/stop`; `PUT /serve/gguf-path`.

## Tested and seen

- Measured 2026-12-12 on the RTX 3060 from the live site on port 8799: the page's form started `llama-server` (pid 4832) on model port 56312 with context 8,192 and q8_0 key and value cache, site port 8090; the load was 3.522 s at 2026-12-12T10:22:47Z. `/health` said ok, and the page showed the exact command and the raw health.
- The VRAM line read at 2026-12-12T10:22:48+00:00: **1.7 GB** from `nvidia-smi`; the health body had no VRAM field. A later status read at 10:23:04 showed 5.4 GB while the model was loaded, with the same source and a later time. The line never shows a number without a source and a time.
- The Chat page showed the same pid 4832 and context 8,192, and ran one real tool call (see [[Pages/Chat|Chat]]).
- A stop from the API ended the server; no `llama-server` process stayed and the model port closed.
- **Failed start in the browser**: site on port 8798 with `BUBBA_SITE_SERVING_CONFIG` pointing at a copy of the config whose `exe` is the site's Python (a real executable that is not llama-server). The page's own form started it; the last-error block read "The last start failed. llama-server exited with 1 before it was ready. Log tail:"; no server stayed. Screenshot: `proofs/failed-start-20261212.png`.
- `TrainWebsite/tests/test_serve_llamacpp.py` starts and stops the real backend through the same API calls the page makes, checks the health body is unchanged, refuses a second start (site 409, backend exit 3 with pid and port), shows the last error when a start fails, and refuses a context outside 4,096..262,144. It skips with a reason when the GGUF, `llama-server` or card is absent.
- The page source test checks that the page reads `health.result`, `server.cache_type_k/v`, `status.command` and `status.vram`, holds no `-ctk`, `--jinja`, `-ngl` or `llama-server.exe` string, and has no disabled tool checkbox.

## Open

- J-Space is not offered: it needs the PyTorch engine and a memory store.
- GGUF export returns `503 gguf_not_built`; the GGUF path setting is the folder for that future export.
- If the site process is killed hard instead of stopped, the backend refuses the next start with the leftover pid and port. The page shows that message; the fix is `taskkill /PID <pid>`.

Back to [[50 Website]].
