---
title: Setup
tags: [website, page, setup, first-run]
status: live
updated: 2026-12-13
summary: The first-run page: machine checks, model source, fit chooser and tested paths.
path: TrainWebsite/app/setup_check.py
route: /setup
api: /api/v2
---

# Setup

Setup is the first-run page. It shows what the PC needs, what it found, and one button that makes the safe local repair in order. It does not ask for a login, an account or a cloud key.

The model source is the `model_source` setting in `configs/paths.json`. It is public and not gated: no account and no token are needed to download it. The LFM Open License v1.0 applies. It is free for annual revenue under $10 million and is not open source. The page does not download the files.

The token goal in `configs/training-target.json` names the 22T amount as the Bubba1.7b target; the number is unchanged.

## The page

- **What this needs:** Windows 10 or 11, Python 3.12 or newer running in a local virtual environment, one NVIDIA card, 20 GB free on the project drive and 20 GB on the model drive, the Bubba1.7b base folder, the memory store and the local port. There is no card-size rule; the fit test reads the card.
- **Quant and context:** the page lists every GGUF file on disk and the planned Q3_K_M. Each built quant shows its real file size, the memory it needs at the chosen context, and a verdict: fits, fits at a smaller context, or does not fit.
- **What this PC has:** one line for each check. A found line gives the measured value. A missing line gives the reason and a next action; no failure is blank.
- **One button:** `Set up what is missing` runs the safe step it can make (an empty store) in check order and stops at the first failure. `Finish setup` writes the first-run flag and opens Start. `Run the check again` is shown after setup is complete.
- **Steps:** every attempted step says Found, Fixed or Stopped. The reason and the next action are repeated under the first failure.
- **First-run flag:** `TrainWebsite/data/site/setup.json` records `completed_at`, the chosen quant, the context and the fit verdict only after every check passes. The flag is a runtime file and is ignored by git. The header keeps a **Setup** link on every page.

## The checks

| Key | What it reads | What a missing line says to do |
| --- | --- | --- |
| `windows` | `platform.system()` | Run this site on Windows 10 or 11. |
| `python` | The running Python version | Install Python 3.12 or newer. |
| `venv` | The active site Python and its `sys.prefix`; a bare `.venv` file is not enough. | Run `Start-TrainWebsite.cmd`; it creates and uses the local `.venv`. |
| `torch` | A child process under `trainer_python` reports `torch` and CUDA | Install the CUDA build of PyTorch and update the NVIDIA driver. |
| `base` | `base_model` in `configs/paths.json` | Put the Bubba1.7b base folder there. Download the public files named by `model_source` with no account or token; this page does not download them. |
| `model` | `config.json`, a tokenizer file and at least one weight file in the base folder | Add the missing files from the public Bubba1.7b folder. |
| `fit` | The chosen GGUF file size plus the KV estimate at the chosen context, against the card's current free memory | Choose a smaller context or a smaller quant, or use a card with more free memory. The detail gives the shortfall in GB. |
| `disk_project` | Free space on the project drive; at least 20 GB | Free space on that drive. |
| `disk_model` | Free space on the model drive; at least 20 GB | Free space on that drive. |
| `store` | `store/memory.sqlite3`, read-only `quick_check` and schema 4 | The setup button creates an empty store with the project schema. |
| `port` | The configured site port, normally 8765 | Stop the other program or change the local port. |

The checks use a child for torch, so the setup page does not load a model or take the card. It reads the card name, CUDA state, total memory and free memory. A missing driver or a non-NVIDIA card is a separate `torch` failure with its own reason; it is not a size failure. The check does not allocate video memory or start a server.

## API

| Method | Path | Result |
| --- | --- | --- |
| GET | `/api/v2/setup` | `ready`, `completed`, `first_run`, `checks`, `first_failure`, `needs`, `project`, `base_model`, `store`, `port`, `selection`, `context_choices`, `quant_options`, `fit` |
| POST | `/api/v2/setup/select` | Saves the chosen quant and context; returns the same shape. It refuses a planned quant or a context outside the offered list |
| POST | `/api/v2/setup/run` | The same shape plus `steps`, `stopped_at` and `stopped_reason`; the safe empty-store step only, then the first blocker |
| POST | `/api/v2/setup/complete` | Writes the flag with `quant`, `context`, `gguf` and `fit`; 409 with the first action when any check is missing |

`POST` needs the normal `X-TrainWebsite: 1` header. There is no authentication.

## Fit and quant chooser

The fit is the chosen file's real `stat` size plus the KV cost at the chosen context. The KV anchor is measured: **1,636 MiB** at **262,144** tokens with q8_0 K and V. A smaller context is scaled from that point and labelled an estimate. The card side is `torch.cuda.mem_get_info(0)` free memory, not total memory and not a fixed card size.

A selected choice passes when `file + KV <= free`. A failure gives the real shortfall, for example `needs 2.8 GB; 2.1 GB free; short by 717.9 MB`, then names the largest smaller context or a smaller built quant that fits. If nothing built fits, it says so and says to use a card with more free memory or add a smaller quant file. Q3_K_M is named only as a planned file that is not a remedy yet.

The live files and sizes on 2026-12-12:

| Quant | File | Bytes | 8,192-token need |
| --- | --- | ---: | ---: |
| F16 | `F:/bubba-cache/lfm3/LFM3-1.7B-F16.gguf` | 3,466,626,336 | 3.5 GB |
| Q8_0 | `F:/bubba-cache/gguf-speed/LFM3-1.7B-Q8_0.gguf` | 1,846,238,496 | 1.9 GB |
| Q6_K | `F:/bubba-cache/gguf-speed/LFM3-1.7B-Q6_K.gguf` | 1,427,638,304 | 1.5 GB |
| Q5_K_M | `F:/bubba-cache/gguf-speed/LFM3-1.7B-Q5_K_M.gguf` | 1,258,663,200 | 1.3 GB |
| Q4_K_M | `F:/bubba-cache/gguf-speed/LFM3-1.7B-Q4_K_M.gguf` | 1,099,627,808 | 1.2 GB |
| Q3_K_M | planned | none | not measured |

The table is generated from the files. The module holds the labels and the measured KV point, never a file-size table. The table below names the actual local files on disk; the Hub copies are `Bubba1.7b-*.gguf`. Q3_K_M is listed as `not built yet`; its size is not invented.

The chooser's saved choice is `settings.json` under `setup` and the setup flag. A default setup value is not a choice: only an explicit save sets `chosen` and lets the pick override the training default. Settings is the live authority; `setup.json` is the completion snapshot, so a later chooser change can make the snapshot older than settings. The choice is the default context for the next Serve start. At 32,768 or less it is also the default context for the next training run. Serve uses the chosen GGUF file. On 2026-12-12 the page saved Q5_K_M at 32,768; `/api/v2/train/defaults` then returned `context: 32768, context_source: setup`. If the current choice does not fit, the button says **Save anyway** and the page says the saved value will not make it fit.

The direct small-card cases on the same files:

| Free memory | Choice | Result |
| ---: | --- | --- |
| 1,100 MiB | Q4_K_M at 4,096 | Pass: 1.1 GB file + 26.8 MB KV estimate fits |
| 2,000 MiB | Q4_K_M at 262,144 | Fail: 2.8 GB needed, short by 717.9 MB; 131,072 fits |
| 1 MiB | Q4_K_M at 262,144 | Fail; no built quant fits; use a bigger card or add a smaller quant file |

Browser: `/setup` showed Q4_K_M, Q5_K_M, Q6_K, Q8_0, F16 and Q3_K_M, their real sizes, and the verdicts. Selecting Q5_K_M at 32,768 and pressing **Use this fit** saved it and redrew the page. Screenshot: `TrainWebsite/artifacts/setup/02-quant-chooser.png` (local artifact). No model was loaded and the card was not taken.

## Tested and seen

- `TrainWebsite/tests/test_setup_check.py`: **11 passed** without a card or the live store. It covers a ready machine, a bare `.venv` that is not the active environment, a missing base folder, too little model-drive space, no CUDA, the first-run flag, a refused finish, a run that stops at the first missing step, a saved choice, a small card that passes at a smaller context, and a card too small for anything with the shortfall.
- `TrainWebsite/tests/test_setup_page.py`: **4 passed**. It covers the failed CUDA check, the header link, the completed-venv marker/import gate, and the quant sizes, context choices and fit verdicts.
- Browser, 2026-12-12: `/` redirected to `/setup`; the ready page showed **11** found checks, including **Quant fit**; **Finish setup** wrote the flag, opened Start, and a reload stayed on Start; the header **Setup** link returned to the page. Screenshot: `TrainWebsite/artifacts/setup/02-quant-chooser.png` (local artifact; `artifacts/` is ignored by git).
- Clean run, 2026-12-12: a clone of `c11c076` in `E:\bubba-fresh-run`, with no `.venv`, no `setup.json` and an empty store, ran `Start-TrainWebsite.cmd -Port 8811`. The site answered in **3 min 55 s** (235 s; pip cache warm), and setup finished at **5 min 50 s** (350 s). The model files were already on `F:`, so this time excludes the 3.5 GB download. The page showed 9 found checks and the store missing. The page's **Set up what is missing** button reached **Finish setup** in **30.5 s**; **Finish setup** wrote the flag and reached Start in **17.9 s**; reload stayed on Start after **2.8 s**; the header link returned in **8.5 s**. Stop took **3 s**, left no listener and no Python from the copy, and the copy was deleted. No click was missing; the page's two buttons were enough.
- Marker-loss repair, 2026-12-12: after deleting `.venv/.bubba-ready` from the same clone, `Start-TrainWebsite.cmd -Port 8811` ran the setup step again, found the packages satisfied, wrote the marker, and answered in **62 s**. Stop took **3 s**, left no listener and no scratch Python, and the copy was deleted.
- `setup.ps1` now creates `.venv` when it is missing and installs from the CUDA index. `Start-TrainWebsite.cmd` is the thin first-run entry around the existing `setup.ps1` and `start.ps1`; it is not a second installer.

## Open

- The page does not download the Bubba1.7b weights. The public files are named by the `model_source` setting; run `python scripts/download_model.py` or put a copy in the `base_model` folder. No account or token is needed.
- The page does not install or update the NVIDIA driver. It reads CUDA from torch.
- The page does not free disk space or stop another program. It names the drive or port and stops.
- A machine without Windows, Python 3.12+ or a CUDA build of torch cannot finish setup from this page alone.

## For the README

[Setup: fit test and quant chooser](vault/50%20Website/Pages/Setup.md) — the card is tested against the chosen file and context; there is no fixed card size.

Back to [[50 Website]].
