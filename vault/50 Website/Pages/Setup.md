---
title: Setup
tags: [website, page, setup, first-run]
status: live
updated: 2026-12-12
path: TrainWebsite/app/setup_check.py
route: /setup
api: /api/v2
---

# Setup

Setup is the first-run page. It shows what the PC needs, what it found, and one button that makes the safe local repair in order. It does not ask for a login, an account or a cloud key.

The model files are public at <https://huggingface.co/LiquidAI/LFM3-1.7B>. The repository is not gated: no account and no token are needed to download it. The LFM Open License v1.0 applies. It is free for annual revenue under $10 million and is not open source. The page does not download the files.

## The page

- **What this needs:** Windows 10 or 11, Python 3.12 or newer running in a local virtual environment, one NVIDIA card with 12 GB or more for training, 20 GB free on the project drive and 20 GB on the model drive, the LFM3-1.7B folder, the memory store and the local port.
- **What this PC has:** one line for each check. A found line gives the measured value. A missing line gives the reason and a next action; no failure is blank.
- **One button:** `Set up what is missing` runs the safe step it can make (an empty store) in check order and stops at the first failure. `Finish setup` writes the first-run flag and opens Start. `Run the check again` is shown after setup is complete.
- **Steps:** every attempted step says Found, Fixed or Stopped. The reason and the next action are repeated under the first failure.
- **First-run flag:** `TrainWebsite/data/site/setup.json` records `completed_at` only after every check passes. The flag is a runtime file and is ignored by git. The header keeps a **Setup** link on every page.

## The checks

| Key | What it reads | What a missing line says to do |
| --- | --- | --- |
| `windows` | `platform.system()` | Run this site on Windows 10 or 11. |
| `python` | The running Python version | Install Python 3.12 or newer. |
| `venv` | The active site Python and its `sys.prefix`; a bare `.venv` file is not enough. | Run `Start-TrainWebsite.cmd`; it creates and uses the local `.venv`. |
| `torch` | A child process under `trainer_python` reports `torch` and CUDA | Install the CUDA build of PyTorch and update the NVIDIA driver. |
| `base` | `base_model` in `configs/paths.json` | Put the LFM3-1.7B folder there. Download the public files from `huggingface.co/LiquidAI/LFM3-1.7B` with no account or token; this page does not download them. |
| `model` | `config.json`, a tokenizer file and at least one weight file in the base folder | Add the missing files from the public LFM3-1.7B folder. |
| `disk_project` | Free space on the project drive; at least 20 GB | Free space on that drive. |
| `disk_model` | Free space on the model drive; at least 20 GB | Free space on that drive. |
| `store` | `store/memory.sqlite3`, read-only `quick_check` and schema 4 | The setup button creates an empty store with the project schema. |
| `port` | The configured site port, normally 8765 | Stop the other program or change the local port. |

The checks use a child for torch, so the setup page does not load a model or take the card. It reads the card name, CUDA state and total memory; a card below 12 GB is a named failure. The check does not allocate video memory or start a server.

## API

| Method | Path | Result |
| --- | --- | --- |
| GET | `/api/v2/setup` | `ready`, `completed`, `first_run`, `checks`, `first_failure`, `needs`, `project`, `base_model`, `store`, `port` |
| POST | `/api/v2/setup/run` | The same shape plus `steps`, `stopped_at` and `stopped_reason`; the safe empty-store step only, then the first blocker |
| POST | `/api/v2/setup/complete` | Writes the flag; 409 with the first action when any check is missing |

`POST` needs the normal `X-TrainWebsite: 1` header. There is no authentication.

## Tested and seen

- `TrainWebsite/tests/test_setup_check.py`: **8 passed** without a card or the live store. It covers a ready machine, a bare `.venv` that is not the active environment, a missing base folder, too little model-drive space, no CUDA, the first-run flag, a refused finish and a run that stops at the first missing step.
- `TrainWebsite/tests/test_setup_page.py`: **3 passed**. The page test shows a failed CUDA check with its reason and action; one checks the header link; one checks that `Start-TrainWebsite.cmd` requires the completed-venv marker and rechecks the venv imports.
- Browser, 2026-12-12: `/` redirected to `/setup`; the ready page showed 10 found checks; **Finish setup** wrote the flag, opened Start, and a reload stayed on Start; the header **Setup** link returned to the page. Screenshot: `TrainWebsite/artifacts/setup/01-first-run-ready.png` (local artifact; `artifacts/` is ignored by git).
- Clean run, 2026-12-12: a clone of `c11c076` in `E:\bubba-fresh-run`, with no `.venv`, no `setup.json` and an empty store, ran `Start-TrainWebsite.cmd -Port 8811`. The site answered in **3 min 55 s** (235 s; pip cache warm), and setup finished at **5 min 50 s** (350 s). The model files were already on `F:`, so this time excludes the 3.5 GB download. The page showed 9 found checks and the store missing. The page's **Set up what is missing** button reached **Finish setup** in **30.5 s**; **Finish setup** wrote the flag and reached Start in **17.9 s**; reload stayed on Start after **2.8 s**; the header link returned in **8.5 s**. Stop took **3 s**, left no listener and no Python from the copy, and the copy was deleted. No click was missing; the page's two buttons were enough.
- Marker-loss repair, 2026-12-12: after deleting `.venv/.bubba-ready` from the same clone, `Start-TrainWebsite.cmd -Port 8811` ran the setup step again, found the packages satisfied, wrote the marker, and answered in **62 s**. Stop took **3 s**, left no listener and no scratch Python, and the copy was deleted.
- `setup.ps1` now creates `.venv` when it is missing and installs from the CUDA index. `Start-TrainWebsite.cmd` is the thin first-run entry around the existing `setup.ps1` and `start.ps1`; it is not a second installer.

## Open

- The page does not download the LFM3 weights. The public files are at `huggingface.co/LiquidAI/LFM3-1.7B`; the person downloads them with `hf download LiquidAI/LFM3-1.7B --local-dir <folder>` or puts a copy in the `base_model` folder. No account or token is needed.
- The page does not install or update the NVIDIA driver. It reads CUDA from torch.
- The page does not free disk space or stop another program. It names the drive or port and stops.
- A machine without Windows, Python 3.12+ or a CUDA build of torch cannot finish setup from this page alone.

Back to [[50 Website]].
