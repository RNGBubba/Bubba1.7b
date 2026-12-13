# Bubba 1.7B

## What this is

Bubba is a 1.7B base model with a LoRA adapter path, a memory and graph wrapper, and a local website. Our base is Bubba1.7b, an unmodified copy of LFM3-1.7B by Liquid AI; it stays frozen, and the adapter sits beside it.

Our base is published on Hugging Face as `MrBubbaJ/Bubba1.7b`. It is an untrained starting point until our training finishes. Our own training has not started. Nothing here is trained by us; what we add is the code, the setup, the memory and the site. [What This Is](vault/00%20Start%20Here/What%20This%20Is.md) (the parts and their state).

Liquid AI trained the base on 22T tokens in total (2026-12-13) — [Base Model](vault/10%20Architecture/Base%20Model%202026-12-13.md).

Post-training adds 1.75T tokens of SFT and RL (2026-12-13) — [Base Model](vault/10%20Architecture/Base%20Model%202026-12-13.md).

No adapter is trained for release yet. [What This Is](vault/00%20Start%20Here/What%20This%20Is.md) (the parts and their state).

The wrapper adds memory and a graph.

## What you need

- Windows, a current Python, and one NVIDIA card with 12 GB or more. The card and disk figures are dated 2026-12-12 in [Hardware Budget](vault/20%20Trainer/Hardware%20Budget.md).
- The public base files named by `model_source` in `configs/paths.json`. They are public and not gated: no account and no token are needed.
- The first-run page checks the machine and names every missing item.
- Enough free disk space for the project and the model. [Setup](vault/50%20Website/Pages/Setup.md) (the first-run page names every check and the free space).

## How to run it

Run `Start-TrainWebsite.cmd` from the project folder. It makes the local environment and starts the site on loopback only. There is no login, account or cloud key.

It creates the local virtual environment only when it is missing or incomplete. The site starts training jobs under the interpreter named by `trainer_python`; a missing value falls back to the site's Python.

Our base is already on Hugging Face. If the model is already on this machine, skip the download. If it is not, run:

```powershell
.\.venv\Scripts\python.exe scripts/download_model.py
```

The helper reads `model_source` and `base_model` from `configs/paths.json`. Put a different folder in `base_model`. Open the site and follow the first-run page.

Serve the base:

```powershell
.\.venv\Scripts\python.exe -m bubba.serving --engine llamacpp
```

It starts `llama-server` from the serving config and proxies the loopback API. The exact commands, pages and failure steps are in [How to Run It](vault/00%20Start%20Here/How%20to%20Run%20It.md). The serving path and its evidence are in [The llama.cpp Serving Path](vault/10%20Architecture/The%20llama.cpp%20Serving%20Path.md).

## How to train your own

The Train page reads a base folder and a dataset, takes the run settings, and starts a LoRA adapter on the frozen base. A finished run can merge; a merged checkpoint can start the next run. A stopped or failed run is never merged on its own.

The page writes the run config and starts the trainer.

The gate, the long-run plan, the checkpoint policy and the card limits are in [Training Detail](vault/20%20Trainer/Training%20Detail%202026-12-12.md) with their dates and numbers. The run lifecycle and every config key are in [Trainer Overview](vault/20%20Trainer/Trainer%20Overview.md). The adapter modules are in [The Adapter Path](vault/20%20Trainer/The%20Adapter%20Path.md). The recovery states are in [Recovery States](vault/20%20Trainer/Recovery%20States.md).

## How memory works

Memory keeps the recent turns, one record per turn and tool result, the facts and notes distilled from them, and named procedures. A question searches by keyword, meaning and graph, keeps the best records under a token budget, and writes back a record and any sourced fact.

The store is local; the wrapper does not send memory to a cloud service.

It never deletes a fact on its own: a correction closes the old one with a date and shows both. A fact with no source is not a fact. Decay lowers a ranking; it does not delete.

The store, the tests and the notes are in [Memory Detail](vault/30%20Memory/Memory%20Detail%202026-12-12.md) with their dates and paths. [Memory Tiers](vault/30%20Memory/Memory%20Tiers.md) (working to procedural). [Retrieval](vault/30%20Memory/Retrieval.md) (the steps). [Store Layout and Honesty](vault/30%20Memory/Store%20Layout%20and%20Honesty.md) (files and write rules).

## Licence and status

The upstream base model is **LFM3-1.7B**, used under the **LFM Open License v1.0**. Our published base is **Bubba1.7b**, an unmodified copy. The licence grants the right to reproduce, prepare Derivative Works of, publicly display, publicly perform, sublicense, and distribute the Work and such Derivative Works in Source or Object form (Section 2). Its revenue cap is **10 million US dollars a year**. The licence does not settle the exact boundary at $10M: Section 5(a) conditions commercial use on not exceeding the Threshold, while Section 5(b) excludes a Legal Entity that exceeds it. The safest reading is to stay below $10 million and seek a separate licence at or above it. It is **not open source**. The base stays as it is: it is frozen and unmodified, and its terms apply to the base and to any model made from it; the code is MIT. A public repository does not change those terms.

Bubba 1.7B is a derivative of LFM3-1.7B by Liquid AI, Inc., used under the LFM Open License v1.0. The release notice is [NOTICE.md](NOTICE.md); the derivative statement is [DERIVATIVE_STATEMENT.md](release/DERIVATIVE_STATEMENT.md).

The code is MIT licensed (`LICENSE`); that licence does not cover the weights.

The code and the site are here. Weights and GGUFs publish to Hugging Face when they are ready. This repository never carries them because a Git repository is the wrong place for multi-gigabyte files. No adapter is trained for release yet. Estimate, not measured: F16 weights about 3.5 GB; Q5_K_M about 1.2 GB; Q6_K about 1.4 GB; the LoRA adapter under 0.2 GB.

**Status, 2026-12-12:** no release adapter or release merge. The open list is in [Release Plan](vault/80%20Release/Release%20Plan.md). The model card is [MODEL_CARD.md](MODEL_CARD.md).
