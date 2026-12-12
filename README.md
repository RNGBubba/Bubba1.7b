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

The web app runs in its own environment. The trainer, the doctor and the internals view need torch, so the site starts those jobs under the interpreter named by `trainer_python` in `configs/paths.json`. On this machine that is `E:/BubbaAI/.venv/Scripts/python.exe`, which already has torch; it is not installed twice. A missing value falls back to the site's own Python, and the log says why a run will then stop at `import torch`.

Run the tests with the interpreter that runs the site. On this machine that is `E:\BubbaAI\.venv\Scripts\python.exe`; a fresh install with the app in `.venv` uses `.\\.venv\\Scripts\\python.exe`:

```powershell
E:\BubbaAI\.venv\Scripts\python.exe -m pytest
```

Measured 2026-12-12, after the trainer close: the full carried suite was **1,108 passed, 4 failed, 21 skipped** in 532 s. None of the failures is in a trainer file. Two memory-eval tests (`test_run_questions_aggregates_exactly`, `test_validate_and_run_share_one_snapshot`) were intermediate failures that pass now in the 19-test eval/fusion and 30-test mixed memory suites. The other two are the serving owner's `test_the_guard_is_the_trainers_single_rule` (a second `kvgen` module object appears when `bubba/serving` and the tests load it in one session; the order decides) and the site's `test_d03` adoption check, which failed once on a fingerprint race and then passed on every rerun. The serve pass later fixed D03's exit-code read, reran the site files (**55 passed, 6 skipped**) and ran the whole `TrainWebsite/tests` directory: **690 passed, 14 skipped, 1 failed**, the path guard catching fixed drive paths in two other workstreams' files. A full carried run was stopped at 37% when another workstream's tests hung; no new full-carried-suite count is claimed there. The trainer's own suite is **32 passed**.

The memory evaluation has its own tests. The S0 and fusion tests run on `E:` in under a second:

```bat
.\.venv\Scripts\python.exe -m pytest tests\test_memory_eval.py tests\test_memory_fusion.py --basetemp=E:\BubbaAIv2\.cache\pytest-tmp -q
```

**19 passed, 0 failed** on 2026-12-12 (15 S0, 4 fusion). The S1 embedder tests need the S1 environment and the cached model:

```bat
E:\BubbaAIv2-s1-venv\Scripts\python.exe -m pytest tests\test_memory_s1.py --basetemp=E:\BubbaAIv2\.cache\pytest-s1 -q
```

**4 passed, 0 failed** on 2026-12-12; the 173-record index test takes most of the 43 s. The S2 tests need the same S1 venv and the cached BGE and reranker models; the command is in `data/eval/memory/README.md`. **7 passed, 0 failed** on 2026-12-12. The four memory suites together were **30 passed** in 103.71 s in one mixed session. The scoped memory suite without S1, S2 and rows was **80 passed** (the 80 include the 19 above); the 4 S1 and 7 S2 tests are separate. The graph suite was **14 passed** after the plan assertion changed. The site path guard was **2 passed** after the S1 script removed the fixed drive literal. The full suite above was not rerun in the S0, S1 or S2 pass. `test_memory_rows.py` needs `pyarrow`, which the S0 environment does not have. A broad `pytest -k memory` in the S0 venv stops on unrelated torch imports; use the scoped command.

## The rebuilt site (2026-12-12)

`/` and the seven named pages are the rebuilt surface, not the old skeleton. They are Start, Train, Serve, Chat, Code, Memory, Eval and Settings. The pages call `/api/v2`; the old `/api` stays for the carried tests. The new pages are served before the old static mount, so a page name that exists in both places resolves to the new page.

- [Start](vault/50%20Website/Pages/Start.md), [Train](vault/50%20Website/Pages/Train.md), [Serve](vault/50%20Website/Pages/Serve.md), [Chat](vault/50%20Website/Pages/Chat.md), [Code](vault/50%20Website/Pages/Code.md), [Memory](vault/50%20Website/Pages/Memory.md), [Eval](vault/50%20Website/Pages/Eval.md), [Settings](vault/50%20Website/Pages/Settings.md).

The measured rebuild result is [here](vault/50%20Website/Site%20Rebuild%20Results%202026-12-12.md): 55 passed, 6 skipped in the site files; 16 features built, 20 partial, 13 open and 2 dropped in the honest [51-row parity table](vault/50%20Website/Parity%202026-12-12.md). It is not a finished parity pass.

The merge policy is `finished_only`: only a clean finish may merge. A stopped or failed checkpoint is never merged automatically. The site is loopback only, with no login and no users. The model registry scans only the new home's configured roots; there is no alias map to the old folder. The memory page reports the expected store path and invents no rows.

The LFM3 folder in the new home is a junction to `F:/bubba-cache/lfm3` (no 3.4 GB copy), so the registry lists it as ready and a run can start from the Train page. Export/merge, the eval runner, the EvalScope dashboard, the doctor, J-Space capture, Graph RAG, the code agent and memory snapshots return a plain `not_built` line in this pass. D05, D08, D10, D12, D17, D18, D24, D29 and D34 are not fully closed. All of this is listed in the results note, not hidden.

Serve a model from the Serve page. It starts the release path, like this:

```powershell
.\.venv\Scripts\python.exe -m bubba.serving --engine llamacpp --port 8090
```

The backend reads `configs/serving-llamacpp.json`, starts `llama-server` from `E:\BubbaAI\tools\llama-b13132-cuda12`, waits for `/health` and proxies `/v1/*` on loopback. It runs without torch. The page shows the server's own state and exact command. Measured 2026-12-12: one real start at 8,192 tokens, q8_0 key and value cache, a real chat answer and a real stop. The PyTorch engine (`--model <folder>`) is the second choice and needs the trainer's Python stack; the site starts it under `trainer_python`. The LFM3 weights are at `F:/bubba-cache/lfm3`; the site reaches them through the junction above.

The server never uses the base's own key/value cache: with it on, the base repeats one token (` Paris#######################`). What happens, what the safe path is, and what to check when the base changes: [the base cache defect](vault/20%20Trainer/The%20Base%20Cache%20Defect.md).

Commands, ports and failure fixes: [how to run it](vault/00%20Start%20Here/How%20to%20Run%20It.md) (install, start, serve).

## Train your own

Measured on LFM3-1.7B. The trainer reads a model folder and a dataset of parquet shards, and trains a LoRA adapter on a frozen 4-bit base. A 400-step gate run on this card peaked at 3.854 GiB and ran at 939 training tokens a second. The details, the limits and the one defect in the base's cache: [the adapter path](vault/20%20Trainer/The%20Adapter%20Path.md).

Longer sequences, measured 2026-12-12 on one 45,532-token document at batch 1:

| Sequence length | Peak card memory | Training speed | Note |
|---:|---:|---:|---|
| 2,048 | 3,983 MiB | 1,027 tokens/s | 3 steps |
| 8,192 | 8,475 MiB | 954 tokens/s | 3 steps |
| 32,768 | 12,012 MiB used, 19.0 GB reserved | 86 tokens/s | one step, 380.8 s |

The card holds 12,288 MiB (12.0 GiB). 32,768 does **not** fit: PyTorch reserved 19.0 GB, so the step spilled into system memory and ran about 11 times slower than 8,192. Use 8,192 or less. The Train page warns above 8,192 and does not block the choice up to 32,768.

A model folder runs its own Python, so the trainer loads one only when its weights match a manifest. A vendor base ships no manifest. To start a run on one, add a trust record at `TrainWebsite/data/site/models.d/<model id>.json` with `{"trusted": true, "trust_reason": "why you trust it", "model_sha256": "<sha256 of model.safetensors>"}`. The hash is the gate: the site hashes the weight file before the job and refuses with a plain message naming the file when one byte changed, when the record has no hash, or when the record is missing. A matching record starts the run with `TRAINWEBSITE_ALLOW_UNVERIFIED=1`, and the job record and `train.log` say it is trusted by record, not by a manifest. The base lives at `F:/bubba-models/lfm3` (a junction to `F:/bubba-cache/lfm3`, outside this tree); its record is on this machine.

```powershell
.\.venv\Scripts\python.exe TrainWebsite\trainer\train.py --config <run>\config.json
```

The supported path is the site's New Run page, which writes that config for you: model, dataset, sequence length, batch, accumulation, steps, learning rate and adapter rank. The dataset format is parquet shards with `text` or `messages` columns, built by the site or by `scripts/build_mix_v2.py`.

Time: at 939 tokens a second, a 1.2B-token pass takes about 14.8 days of pure training time, before loading and data waits. The old build measured 211.9 tokens a second; that number is not this base.

The loop, the keys and the limits: [trainer overview](vault/20%20Trainer/Trainer%20Overview.md) (load, wrap, step, save).

## How memory works, in plain words

The memory stores four things: the last few turns, a record of every turn and tool result, the facts and notes distilled from them, and named procedures.

When you ask a question, it cleans the question, searches by keyword, by meaning and through the graph, fuses the three lists, keeps the best 12 items under a token budget, and puts the strongest item last. Then it answers and writes back one record and any new fact that has a source.

It never deletes a fact. A correction closes the old fact with a date and shows both. A fact with no source is not a fact. The model may propose a fact; it may never write one as true. Decay lowers a ranking; it does not delete.

The store in this folder does not exist yet, so it holds no vectors. The live store's embedder is still the hash. The real BGE model is installed for the S1 evaluation on the old store; it is not yet the store's default. Say "planned" when you mean the real embedder in the live path.

S0 measured the old store on 2026-12-12: recall@5 **12.06%**, recall@20 **31.21%** on the 141 retrieval questions (150 labelled, 9 state checks). Lexical search alone finds **99.29%** at 20; the sum-RRF fusion was throwing those hits away. S1 fixed the fusion: **97.16%** recall@5 and **99.29%** recall@20 with the old hash vector, and **0.8365** MRR with the real BGE. The BGE adds ranking quality, not recall on this set. A symmetric vector-only protection was trialled and cost 5 points; keyword-first is accepted (99.29% against 94.33% and 90.78%) and the symmetric rule is not built. [S0 baseline](vault/30%20Memory/S0%20Baseline%202026-12-12.md) has the baseline; [S1](vault/30%20Memory/S1%20Fusion%20and%20Embedder%202026-12-12.md) has the cause, the three columns, the trial and the cost.

S2 re-embedded the 49 old records on a snapshot: `S0-SEM-038` closed 1→0, and the 222-record BGE index scores **99.29% @5 and 100% @20** on the store-word set. It also wrote 40 no-shared-word paraphrases. On those, the BGE vector channel finds **77.5% @20**, but the keyword-first fused path finds **35%**: the rule protects lexical noise and pushes out 17 of the 31 vector hits. The real embedder earns its time; the fusion rule is the bottleneck on that set. The rule is unchanged; a conditional rule is a decision for mrbubba. The cross-encoder is rejected: the fair batch-1 mean is over the 170 ms budget, and it lowers paraphrase recall@5 and MRR. Its 512-token window truncates the longest record (2,675 words); a chunked reranker is a later experiment. S1 has no paraphrase baseline, so the S1 no-worse gate is store-word only. [S2](vault/30%20Memory/S2%20Paraphrase%20and%20Reranker%202026-12-12.md) has both tables and the reranker numbers.

Tiers, retrieval and the rules: [memory tiers](vault/30%20Memory/Memory%20Tiers.md) (working, episodic, semantic, procedural) and [retrieval](vault/30%20Memory/Retrieval.md) (the six-step loop).

## Where the details live

- [What this is](vault/00%20Start%20Here/What%20This%20Is.md) (the parts and their state).
- [Architecture](vault/10%20Architecture/10%20Architecture.md) (base, adapter, wrapper, serving).
- [Trainer](vault/20%20Trainer/20%20Trainer.md) (loop, lifecycle, every key).
- [Memory](vault/30%20Memory/30%20Memory.md) (tiers, facts, the graph). The measured baseline is [S0](vault/30%20Memory/S0%20Baseline%202026-12-12.md); the fusion fix and the embedder are [S1](vault/30%20Memory/S1%20Fusion%20and%20Embedder%202026-12-12.md); the 49 re-embed, paraphrase set and reranker are [S2](vault/30%20Memory/S2%20Paraphrase%20and%20Reranker%202026-12-12.md).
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

- LFM3 is downloaded at `F:/bubba-cache/lfm3` and linked into the new home. Serve loads it through llama.cpp; it has no trained adapter, so no merge exists yet.
- The adapter reaches all 153 linear modules, including the 65 in the 13 convolution layers. `conv.conv`, the depthwise kernel, has no adapter: 0.011% of the model stays frozen.
- The rebuilt pages are live and a 2-step run through the Train page finished on 2026-12-12, from a shell with no opt-in: the run's own record carries it. No merged model exists yet, so Chat has no adapter to load. On this machine `.venv` holds pytest and numpy only; the site runs under `trainer_python`, which has the web app and torch. The llama.cpp child starts under `.venv` and needs no torch.
- The HF download, export/merge, eval runner and memory capture workers are open; their pages say so.
- The memory store in this folder is missing, not empty: `E:\BubbaAIv2\store\memory.sqlite3` does not exist. The Memory page says `missing` and shows no rows. S0, S1 and S2 are measured against the old store; the fusion is fixed, but the real embedder is only in the evaluation path, not the live store. The live store still has no active vector for the 49; S2 closed `S0-SEM-038` on the snapshot only. The 3 multi-hop strict misses need the graph. Keyword-first is accepted for the store-word set; the paraphrase set shows it costs 17 of 31 BGE vector hits, and a conditional rule is a decision. The reranker is rejected on rank and latency.
- The GitHub repo and the licence need mrbubba's yes.
- The old part of `TrainWebsite/CONTRACT.md` describes the old exports. A generated `/api/v2` route list is appended so the carried route test covers the rebuilt surface too.

## The five rules

1. Everything is researched and tested, never guessed.
2. If a document and a test disagree, the document is wrong.
3. Every pass is tested end to end.
4. A review comes before the doc audit.
5. Nothing is withheld.
