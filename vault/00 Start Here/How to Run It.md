---
title: How to Run It
tags: [start, run, commands]
status: done
updated: 2026-12-12
summary: Install, start, test and serve Bubba on this machine.
path: TrainWebsite/start.ps1
---

This page gives the exact commands to install, start the site, run the tests and serve a model, and it marks which steps are not built yet.

## 1. Make the environment

For the normal first run, double-click `Start-TrainWebsite.cmd` from the project folder. It creates `.venv` when it is missing or incomplete, installs the pinned packages from the CUDA index, starts the local site, and leaves you at `http://127.0.0.1:8765`. A completed install leaves `.venv/.bubba-ready`; a missing marker or failed import reopens the existing setup step instead of skipping it. The first page is **Setup**: it checks the PC, names what is missing, and has one button for the safe local step. It needs no login, account or cloud key.

The manual commands below are the fallback. Run them from `E:\BubbaAIv2`.

```powershell
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r TrainWebsite/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
pip install pytest
```

Measured: Python 3.15.2. The requirements file pins the packages that ran the kept suite. The CUDA extra index is needed because the pinned `torch` is a CUDA build, not the PyPI default.

## 2. Model files

The LFM3-1.7B files are public and are not gated. No account or token is needed. After step 1, download them (about 3.5 GB):

```powershell
.\.venv\Scripts\hf.exe download LiquidAI/LFM3-1.7B --local-dir F:\bubba-cache\lfm3
```

The source is <https://huggingface.co/LiquidAI/LFM3-1.7B>. If the folder is different, set `base_model` in `configs/paths.json`. The LFM Open License v1.0 applies: free for annual revenue under $10 million, not open source. The site does not download the files.

If you use Git Bash instead of PowerShell:

```bash
py -3.15 -m venv .venv
source .venv/Scripts/activate
pip install -r TrainWebsite/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
pip install pytest
```

## 3. Start the site

```powershell
.\TrainWebsite\start.ps1
```

Then open `http://127.0.0.1:8765`. The server binds loopback only. `-Port 8787` changes the port.

Measured: the rebuilt site boots from `E:\BubbaAIv2`; `/api/v2/health` answers and all eight daily pages plus `/setup` return 200. A browser check on 2026-12-12 opened Start, Train and Serve; Start showed the RTX 3060 and 12.9 GB total video memory, the model list showed LFM3 from the new root, and Serve started and stopped the real llama.cpp server. The pages are Setup, Start, Train, Serve, Chat, Code, Memory, Eval and Settings.

## 4. Run the tests

```powershell
E:\BubbaAI\.venv\Scripts\python.exe -m pytest
```

Use the interpreter that runs the site. On this machine the local `.venv` holds pytest and numpy only; a fresh install with the web app in `.venv` can use `.\\.venv\\Scripts\\python.exe`.

Measured on 2026-12-12: the earlier Chat/Eval/site-rebuild group was **90 passed, 4 skipped**; after the latest fixes the Chat/site-rebuild pair is **96 passed, 1 skipped** (67 site-rebuild, 29 stop/tool). The real serve file is **6 passed**. The whole site directory was **733 passed, 11 skipped, 1 failed** before these fixes and was not rerun; the one failure is the path guard on four scripts from another owner (two tracked, two untracked). The carried suite count and its open items are in [[Site Rebuild Results 2026-12-12]]. The old [[Test Run 2026-12-12]] count is not the site pass count.

## 5. Serve a model

The release path is llama.cpp, started by the site's Serve page. The page starts the serving owner's backend:

```powershell
.\.venv\Scripts\python.exe -m bubba.serving --engine llamacpp --port 8090
```

It reads `configs/serving-llamacpp.json` (the `llama-server.exe` under `E:\BubbaAI\tools\llama-b13132-cuda12` and `F:\bubba-cache\gguf-speed\LFM3-1.7B-Q4_K_M.gguf` at 8,192 context), waits for `/health`, and proxies `/v1/*` on loopback. This needs no torch. The exact command, the free model port and the context are on the page when the server is up.

The PyTorch engine remains a second choice for a local folder that holds `config.json` and the weights:

```powershell
.\.venv\Scripts\python.exe -m bubba.serving --model F:\models\Bubba1.7b --host 127.0.0.1 --port 8000
```

It needs the trainer's Python stack; the site starts it under `trainer_python`. Never start both: one model on the card.

Measured 2026-12-12: the LFM3 GGUF served at 8,192 tokens with q8_0 key and value cache; `/health` said ok; one chat turn named Paris; a page stop left no process and no open model port. The evidence is in [[Site Rebuild Results 2026-12-12]].

## 6. Train your own

The trainer is built. The site's Train page writes `TrainWebsite/runs/<run_id>/config.json` (model, dataset, sequence length, batch, accumulation, steps, learning rate and adapter rank) and starts `train.py --config <path>` under the interpreter named by `trainer_python` in `configs/paths.json` (here `E:/BubbaAI/.venv/Scripts/python.exe`, which has torch). A missing value falls back to the site's Python, and the log says why the run stops at `import torch`.

The model is LFM3-1.7B at `F:/bubba-cache/lfm3`; `configs/paths.json` names it `base_model`. The site's model scan lists `F:/bubba-models/lfm3`, a junction to that folder, so no 3.4 GB copy is made. The dataset is parquet shards with `text` or `messages` columns.

Measured 2026-12-12: a 2-step run through the Train page finished, and the 400-step gate run peaked at 3.854 GiB and ran at 939.0 training tokens/s. The limits and the command: [[The Adapter Path]] and [[Trainer Overview]]; the measured plan is [[2026-12-12 Night Plan Proof]].

## Where the settings live

- `configs/paths.json`: the big folders (models, datasets, snapshots, GGUF, token cache, backups).
- `TrainWebsite/requirements.txt`: the pinned packages.
- `.env`: local secrets, copied from `.env.example`. Never committed.
- `TrainWebsite/data/serving.json`: the site's saved serving choice, written at run time.
- `TrainWebsite/data/site/setup.json`: the first-run flag, written only after every Setup check passes.

## Common failures

- **PyTorch cannot see CUDA.** Install the CUDA wheel named in `TrainWebsite/setup.ps1`, then re-run it with `-SkipInstall`. The first-run Setup page reports this check without taking the card.
- **The model files are missing.** The Setup page names the `base_model` folder and the missing files. Download the public files from `huggingface.co/LiquidAI/LFM3-1.7B` (no account or token); the page does not download them. See [[Setup]] and the licence in `MODEL_CARD.md`.
- **A drive or port is short.** The Setup page names the drive with its free and needed space, or the process on the port. It does not free space or stop another program.
- **The GPU is busy.** The trainer refuses a second run on one card. Stop the other run, or use the site's process list.
- **A model folder is refused.** The console checks the export hash. `TRAINWEBSITE_ALLOW_UNVERIFIED=1` allows a folder with no recorded hash; a wrong hash is always refused.
