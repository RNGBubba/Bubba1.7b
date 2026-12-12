---
title: Running the Site
tags: [website, run, server]
status: done
updated: 2026-12-12
path: TrainWebsite/start.ps1
---

The site runs on loopback at port 8765, as a child of a Windows job object, so closing the window ends every process the console started.

## Start

```powershell
.\TrainWebsite\start.ps1
```

Open `http://127.0.0.1:8765`. A different port:

```powershell
.\TrainWebsite\start.ps1 -Port 8787
```

The script uses `.venv\Scripts\python.exe` when it exists, and falls back to `python` on the path. It runs `uvicorn app.main:app --host 127.0.0.1 --port <port>` from `TrainWebsite/`.

Measured: the app imports and the site tests pass. A full browser session was not run in this pass; the pages are the old skeleton and the rebuild is a later pass.

## Start, check and stop from the console

```powershell
.\.venv\Scripts\python.exe TrainWebsite\console.py serve --port 8765
.\.venv\Scripts\python.exe TrainWebsite\console.py status --port 8765
.\.venv\Scripts\python.exe TrainWebsite\console.py stop --port 8765
```

`status` says whether the port is free, ours, or another program's. `stop` refuses unless the listener is Python and answers our own `/api/health`, so it never kills another program on the same port.

The serve action puts the server in a Windows job object with `KILL_ON_JOB_CLOSE`. Closing the console window closes the last handle, and Windows ends every process in the job.

## The API port

The site listens on 8765. The model server it starts listens on its own port, by default 8000, and the site talks to it over loopback. The two are separate processes: the site can be up while no model is loaded.

## State the site writes

```
TrainWebsite/runs/<run_id>/      run state, metrics, checkpoints
TrainWebsite/data/               datasets, jobs, chat, internals, serving.json
TrainWebsite/logs/               server and serving logs
TrainWebsite/doctor.json         the last doctor report
```

All of it is git-ignored. The site never writes weights into the repo root.

## Rules

- Loopback only. `BUBBA_SERVING_ALLOW_REMOTE=1` is unsafe and needs a reason.
- One server at a time per port.
- A closed browser tab does not stop a model server; use the Server page or the console.
