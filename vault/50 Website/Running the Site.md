---
title: Running the Site
tags: [website, run, server]
status: live
updated: 2026-12-12
path: TrainWebsite/start.ps1
---

# Running the Site

The site is the local console for the eight rebuilt pages. It binds loopback only at `127.0.0.1:8765` by default.

## Start

```powershell
cd E:\BubbaAIv2
.\TrainWebsite\start.ps1
```

Open `http://127.0.0.1:8765`. Another port:

```powershell
.\TrainWebsite\start.ps1 -Port 8787
```

The script picks the first interpreter that can import `fastapi`: `.venv\Scripts\python.exe`, then the `trainer_python` named in `configs/paths.json`, then `python`. On this machine `.venv` holds pytest and numpy only, so the script uses `E:/BubbaAI/.venv/Scripts/python.exe`. It runs this from `TrainWebsite/`:

```text
uvicorn app.main:app --host 127.0.0.1 --port <port>
```

## Console

```powershell
.\.venv\Scripts\python.exe TrainWebsite\console.py serve --port 8765
.\.venv\Scripts\python.exe TrainWebsite\console.py status --port 8765
.\.venv\Scripts\python.exe TrainWebsite\console.py stop --port 8765
```

`status` says whether the port is free, ours, or another program's. `stop` refuses unless the listener is Python and answers this site's health route. It never kills another program on the same port.

The serve action puts the server in a Windows job object with `KILL_ON_JOB_CLOSE`. Closing the console window ends every process the console started.

## What was measured

- Started with `TrainWebsite/start.ps1 -Port 8799` on 2026-12-12; the script skipped the local `.venv` (no fastapi) and used `E:/BubbaAI/.venv/Scripts/python.exe`.
- `GET /api/v2/health` returned 200. `/`, `/train`, `/serve`, `/chat`, `/code`, `/memory`, `/eval` and `/settings` each returned 200.
- From the live Serve page the real llama.cpp backend started (`llama-server` pid 8248), `/health` said ok, one chat turn answered, and a stop from the page ended it with no model port left open. The full result is in [[Site Rebuild Results 2026-12-12]].
- A later run on 2026-12-12 started pid 4832, context 8,192; the Serve card showed the sourced VRAM line, and the Chat page streamed a real tool turn that listed `docs` and read `q7-notes.txt` (31-F). The Chat tools switch is on by default; the tool folder is `E:\BubbaAIv2\toolbox` and is editable on Chat. Screenshots: `proofs/chat-tool-call-20261212b.png` and `proofs/failed-start-20261212.png`.
- A browser check on 2026-12-12 showed Start and Train. The Start card named the RTX 3060 and 12.9 GB total video memory. Train showed the no-model state and the 8,192-token warning.
- The boot check used port 8799 with `BUBBA_SITE_DATA` pointing at `E:/BubbaAIv2-test-tmp/boot-site`; the real site still defaults to 8765.

## State the site writes

```
TrainWebsite/runs/<run_id>/      run state, metrics, checkpoints
TrainWebsite/data/               datasets, jobs, chat, serving, site state
TrainWebsite/logs/               server and serving logs
.cache/llamacpp/                 the backend's lock, scratch folder and llama-server.log
```

`BUBBA_SITE_DATA` points the rebuilt API at another site-data folder for tests. It is not a production setting.

## Rules

- Loopback only. Do not bind a public address.
- One server at a time per port.
- A closed browser tab does not stop a job; the supervisor and heartbeat keep it honest.
- Stop only a process the site started and can fingerprint.
- The llama.cpp child starts under the project `.venv` when that interpreter can import `bubba.serving.llamacpp`; it needs no torch. The PyTorch engine starts under `trainer_python`.
- Serve and train never run together: the site lease holds one card consumer.
