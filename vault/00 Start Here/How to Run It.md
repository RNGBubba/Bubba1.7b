---
title: How to Run It
tags: [start, run, commands]
status: done
updated: 2026-12-12
path: TrainWebsite/start.ps1
---

This page gives the exact commands to install, start the site, run the tests and serve a model, and it marks which steps are not built yet.

## 1. Make the environment

Run these from `E:\BubbaAIv2`.

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r TrainWebsite/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
pip install pytest
```

Measured: Python 3.15.2. The requirements file pins the packages that ran the kept suite. The CUDA extra index is needed because the pinned `torch` is a CUDA build, not the PyPI default.

If you use Git Bash instead of PowerShell:

```bash
py -3.15 -m venv .venv
source .venv/Scripts/activate
pip install -r TrainWebsite/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
pip install pytest
```

## 2. Start the site

```powershell
.\TrainWebsite\start.ps1
```

Then open `http://127.0.0.1:8765`. The server binds loopback only. `-Port 8787` changes the port.

Measured: the site imports and the kept site tests pass, but a full browser session was not run in this pass. The pages are the old skeleton and are rebuilt in the site pass.

## 3. Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Measured on 2026-12-12: see [[Test Run 2026-12-12]] for the exact counts.

## 4. Serve a model

The wrapper's server takes a local folder that holds `config.json` and the weights:

```powershell
.\.venv\Scripts\python.exe -m bubba.serving --model F:\models\Bubba-1.7B --host 127.0.0.1 --port 8000
```

Not built yet: there is no LFM3 folder on this machine and no GGUF path wired for the new base. The command is the real interface; it fails until a model folder is supplied.

## 5. Train your own

Not built yet for the new base. The trainer that is here reads an export folder and a dataset of parquet shards ([[Trainer Overview]]). The LFM3 gate run is Phase 1.

## Where the settings live

- `configs/paths.json`: the big folders (models, datasets, snapshots, GGUF, token cache, backups).
- `TrainWebsite/requirements.txt`: the pinned packages.
- `.env`: local secrets, copied from `.env.example`. Never committed.
- `TrainWebsite/data/serving.json`: the site's saved serving choice, written at run time.

## Common failures

- **PyTorch cannot see CUDA.** Install the CUDA wheel named in `TrainWebsite/setup.ps1`, then re-run it with `-SkipInstall`.
- **The GPU is busy.** The trainer refuses a second run on one card. Stop the other run, or use the site's process list.
- **A model folder is refused.** The console checks the export hash. `TRAINWEBSITE_ALLOW_UNVERIFIED=1` allows a folder with no recorded hash; a wrong hash is always refused.
