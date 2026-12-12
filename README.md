# Bubba AI v2

Bubba is a frozen 1.7B base model with a trained adapter, a memory and graph wrapper, and a local website that can train, serve, chat, code and evaluate.

The base is LFM3-1.7B. The base stays frozen. The adapter sits beside it. The wrapper adds memory without using video memory. This folder is the new home; the old build stays in `E:\BubbaAI` as the fallback.

## Run it

You need Windows, Python 3.12 or newer, and one 12 GB NVIDIA card for training. The measured environment for this pass is Python 3.15.2.

```powershell
cd E:\BubbaAIv2
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r TrainWebsite/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
pip install pytest
.\TrainWebsite\start.ps1
```

Open `http://127.0.0.1:8765`. The server binds loopback only.

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Measured 2026-12-12: 1002 passed, 12 skipped, 0 failed. The skips need a model export, a live memory store, any model folder, or a local Plotly copy.

Serve a model folder:

```powershell
.\.venv\Scripts\python.exe -m bubba.serving --model <folder> --host 127.0.0.1 --port 8000
```

This command is real. No LFM3 folder exists on this machine yet, so it fails until one does.

The server never uses the base's own key/value cache: with it on, the base repeats one token (` Paris#######################`). What happens, what the safe path is, and what to check when the base changes: [the base cache defect](vault/20%20Trainer/The%20Base%20Cache%20Defect.md).

Commands, ports and failure fixes: [how to run it](vault/00%20Start%20Here/How%20to%20Run%20It.md) (install, start, serve).

## Train your own

Not built for LFM3 yet. Today the trainer reads an export folder and a dataset of parquet shards, and trains a LoRA adapter on a frozen 4-bit base.

```powershell
.\.venv\Scripts\python.exe TrainWebsite\trainer\train.py --config <run>\config.json
```

The supported path is the site's New Run page, which writes that config for you: model, dataset, sequence length, batch, accumulation, steps, learning rate and adapter rank. The dataset format is parquet shards with `text` or `messages` columns, built by the site or by `scripts/build_mix_v2.py`.

Time: no LFM3 estimate exists. The old base measured 211.9 training tokens a second, and a 1.2B-token mix would take about 65 days at that speed. That number is from the old build and is not a promise for this one.

The loop, the keys and the limits: [trainer overview](vault/20%20Trainer/Trainer%20Overview.md) (load, wrap, step, save).

## How memory works, in plain words

The memory stores four things: the last few turns, a record of every turn and tool result, the facts and notes distilled from them, and named procedures.

When you ask a question, it cleans the question, searches by keyword, by meaning and through the graph, fuses the three lists, keeps the best 12 items under a token budget, and puts the strongest item last. Then it answers and writes back one record and any new fact that has a source.

It never deletes a fact. A correction closes the old fact with a date and shows both. A fact with no source is not a fact. The model may propose a fact; it may never write one as true. Decay lowers a ranking; it does not delete.

The store is empty today, and the meaning search still uses a hash embedder. Say "planned" when you mean the real embedder.

Tiers, retrieval and the rules: [memory tiers](vault/30%20Memory/Memory%20Tiers.md) (working, episodic, semantic, procedural) and [retrieval](vault/30%20Memory/Retrieval.md) (the six-step loop).

## Where the details live

- [What this is](vault/00%20Start%20Here/What%20This%20Is.md) (the parts and their state).
- [Architecture](vault/10%20Architecture/10%20Architecture.md) (base, adapter, wrapper, serving).
- [Trainer](vault/20%20Trainer/20%20Trainer.md) (loop, lifecycle, every key).
- [Memory](vault/30%20Memory/30%20Memory.md) (tiers, facts, the graph).
- [Data](vault/40%20Data/40%20Data.md) (the mix, areas, licences).
- [Website](vault/50%20Website/50%20Website.md) (pages, API, running the site).
- [Testing](vault/60%20Testing/60%20Testing.md) (suites, gates, the real run).
- [Operations](vault/70%20Operations/70%20Operations.md) (drives, backups, secrets, the move).
- [Release](vault/80%20Release/80%20Release.md) (model card, licence, Hugging Face).
- [Log](vault/90%20Log/90%20Log.md) (what changed on 2026-12-12).
- [Inventory](INVENTORY.md) (every file that moved, and its reason).

Open `vault/` as its own Obsidian vault. Every folder has an index, and every note has a title, a status and a link back.

## Licence

There is no licence file in this repo yet. That choice is mrbubba's.

The base's licence allows use and publication with a 10 million US dollar revenue cap, and it is not open source, per the project plan. The model card must say so. Read the base's licence before publishing anything. The open decisions: [licence note](vault/80%20Release/Licence.md) (what the base allows) and [decisions log](vault/00%20Start%20Here/Decisions%20Log.md) (every choice and its reason).

## What is missing

- LFM3 is not downloaded, not trained and not served on this machine.
- The adapter does not reach the 13 convolution layers. Two thirds of the model would stay frozen.
- The site is the old skeleton. The rebuild has not started.
- The memory store is empty and the real embedder is not installed.
- The GitHub repo and the licence need mrbubba's yes.
- The old site contract (`TrainWebsite/CONTRACT.md`) still describes the old exports. It is the site's internal contract, not a description of this base.

## The five rules

1. Everything is researched and tested, never guessed.
2. If a document and a test disagree, the document is wrong.
3. Every pass is tested end to end.
4. A review comes before the doc audit.
5. Nothing is withheld.
