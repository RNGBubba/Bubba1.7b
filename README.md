# Bubba 1.7B

Bubba is a frozen 1.7B base model with a LoRA adapter path, a memory and graph wrapper, and a local website that can train, serve, chat, code and evaluate. The base is **LFM3-1.7B**; it stays frozen, the adapter sits beside it, and the memory wrapper adds no video-memory cost.

**State, 2026-12-12:** no adapter is trained for release yet; any merge so far is a test run. The base's GGUF serving path through llama.cpp is proven. The 2026-12-12 break pass has browser proofs for the real trainer kill and both serve breaks. The literal model-file move is open (Windows locks the open weight); its path-removal behaviour is proven. [Break Pass](vault/50%20Website/Break%20Pass%202026-12-12.md) (the cases and the Windows file-lock limit). [What This Is](vault/00%20Start%20Here/What%20This%20Is.md) (the parts and their state).

## Run it

You need Windows, Python 3.12 or newer, one 12 GB NVIDIA card for training and serving, and free space on `E:` and `F:`. The measured machine is an RTX 3060 with 12,288 MiB and Python 3.15.2; `E:` holds the code, the store and the run checkpoints, and `F:` holds the base, the cache and the snapshots.

```powershell
cd E:\BubbaAIv2
py -3.15 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r TrainWebsite/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
.\TrainWebsite\start.ps1
```

Open `http://127.0.0.1:8765`. The server binds loopback only; `-Port 8787` changes the port. The site starts training jobs under the interpreter named by `trainer_python` in `configs/paths.json` (here `E:/BubbaAI/.venv/Scripts/python.exe`, which has torch). A missing value falls back to the site's Python, and the log says why a run stops at `import torch`.

Serve the base:

```powershell
.\.venv\Scripts\python.exe -m bubba.serving --engine llamacpp --port 8090
```

It reads `configs/serving-llamacpp.json`, starts `llama-server` from `E:\BubbaAI\tools\llama-b13132-cuda12`, waits for `/health`, and proxies `/v1/*` on loopback. It needs no torch. Measured 2026-12-12 on the RTX 3060: the full serving group was **54 passed, 0 skipped** twice (**93.06 s** and **112.37 s**); the live-store test runs as a real child under the S1 venv. The record is [Serving Full Pass](vault/90%20Log/2026-12-12%20Serving%20Full%20Pass.md).

The exact install, start, test and failure steps: [How to Run It](vault/00%20Start%20Here/How%20to%20Run%20It.md) (every command). The eight pages and the browser proofs: [Running the Site](vault/50%20Website/Running%20the%20Site.md) (start and stop). The serving path and its measured answers: [The llama.cpp Serving Path](vault/10%20Architecture/The%20llama.cpp%20Serving%20Path.md) (memory in the prompt).

## Train

The trainer reads a model folder and parquet shards with `text` or `messages` columns, and trains a LoRA adapter on the frozen 4-bit base. The supported path is the site's Train page: choose the model and dataset, set sequence length, batch, accumulation, steps, learning rate and adapter rank, then Start. The page writes `TrainWebsite/runs/<run_id>/config.json` and runs the trainer.

Measured 2026-12-12 on the RTX 3060: a 400-step gate run peaked at 3.854 GiB and ran at 939.0 training tokens/s; the 200-step packed run measured 1,036.5 tokens/s. From that rate, the 8-hour plan is 7,287 steps and 29.8M tokens, 0.027 of one pass over the 1.098B-token mix (2026-12-12, [Night Plan Proof](vault/90%20Log/2026-12-12%20Night%20Plan%20Proof.md) (the measured plan)). 8,192 tokens fits. 32,768 spills into system memory and runs about 11 times slower, so use 8,192 or less; measured 2026-12-12, table in [Hardware Budget](vault/20%20Trainer/Hardware%20Budget.md) (the measured table).

A run whose process is gone is marked **`interrupted`** by `TrainWebsite/trainer/recover.py`, with its step, last complete checkpoint and resume command; `--write` puts that checkpoint in the config. A **merged checkpoint is a base for the next run**: the trainer loads the full merged folder, adds a fresh LoRA, and carries `continued_from`, `base_step` and `base_tokens` into the config, the result and the lineage. A merge now writes a `manifest.json` even for the real LFM3 base (which has no `bubba_export.json`), so the preflight's base hash check passes after a merge and after a rollback to a merged snapshot. **Proven on the card 2026-12-12:** four 2-step runs and three merges loaded a merged 4-bit folder, kept `continued_from` through a second merge, and resumed from a rolled-back snapshot; every run finished and each base hash stayed unchanged. The report is `E:/BubbaAIv2-proof/continued-card-20261212/report.json`; the details are in [Continued Training](vault/90%20Log/2026-12-12%20Continued%20Training.md). The site's merge policy is `finished_only`. A stopped or failed checkpoint is never merged automatically; an `interrupted` run is not merged either. Export is also for a finished run only; the run page names the blocking state and step, shows an existing export's path, and offers a retry after a failed export. The four recovery states and the page's action are in [Recovery States](vault/20%20Trainer/Recovery%20States.md).

**Long-run audit (2026-12-12, CPU only):** a resumed packed cache now skips inside the reader, a stop checkpoint records its own token count, a data-worker failure stops the run instead of hanging it, a one-shard cache trains, and the preflight reserves the merged export as well as the checkpoints. An 8-hour night at **1,036.5 tok/s** is **7,287 steps / 29.85M tokens**; it makes **146 checkpoints**, keeps **5** and peaks at **6**, for **1.19 GB** of checkpoints, plus a **3.46 GB** merged export and a **40 MiB** log cap. The site handoffs are the missing pre-run snapshot, cross-drive merge staging cleanup, and the target-drive free check. Details and the checkpoint and log file counts: [Trainer Long-Run Audit](vault/90%20Log/2026-12-12%20Trainer%20Long-Run%20Audit.md).

The adapter reaches 153 linear modules in all 24 layers, including the convolution projections; the depthwise `conv.conv` kernel has no adapter (0.011% of the model). The limits and the gate run: [The Adapter Path](vault/20%20Trainer/The%20Adapter%20Path.md) (what trains). The base cache defect: [The Base Cache Defect](vault/20%20Trainer/The%20Base%20Cache%20Defect.md) (why it repeats). The loop and every config key: [Trainer Overview](vault/20%20Trainer/Trainer%20Overview.md) (the run lifecycle).

## Memory

Memory stores four things: the last turns, one record per turn and tool result, the facts and notes distilled from them, and named procedures. On a question it searches by keyword, by meaning and through the graph, keeps the best records under a token budget, answers, and writes back one record and any new fact that has a source.

It never deletes a fact on its own: a correction closes the old one with a date and shows both. A fact with no source is not a fact; the model may propose one, but it may never write one as true. Decay lowers a ranking; it does not delete.

The store is `E:/BubbaAIv2/store/memory.sqlite3`, with BGE as the embedder and `vector_first` as the fusion rule; it held 224 active records and one current procedure on 2026-12-12. Each record carries its source, date and confidence; a file, code or tool result wins over the record. [Memory Tiers](vault/30%20Memory/Memory%20Tiers.md) (working to procedural). [Retrieval](vault/30%20Memory/Retrieval.md) (the six steps). [Store Layout and Honesty](vault/30%20Memory/Store%20Layout%20and%20Honesty.md) (files and write rules). [S8](vault/30%20Memory/S8%20Memory%20Honesty%202026-12-12.md) (the honesty proof). [S9](vault/30%20Memory/S9%20Project%20Memory%202026-12-12.md) (project isolation).

**Project memory (2026-12-12):** every record, fact, graph node, edge and procedure carries a `project_id`. A turn reads its own project plus the explicit `shared` scope, never another project; the store moved all 228 rows to `default` with a verified backup, schema **4**. Low-level list, node and edge reads require a project or an explicit `all_projects=True`; by-id record reads default to the default project. The real CPU proof answered `ALPHA-731` in project A with no beta code and left **0** proof rows. Details: [S9](vault/30%20Memory/S9%20Project%20Memory%202026-12-12.md).

**Paraphrase memory (2026-12-12):** the real 256/32 store still uses `vector_first`. S10 froze 20 same-words and 20 different-words questions against 6,103 records, then measured query instruction, hybrid fusion, stem, synonym, PRF, cross-encoder and small reranker arms. No arm cleared both recall and the 150 ms median / 250 ms p95 CPU gate. The tiny int8 reranker reached **60/60** different words and **95/95** same words but cost **247 ms median / 337 ms p95**; the full reranker cost **3.0 s / 4.5 s**. Details: [S10](vault/30%20Memory/S10%20Paraphrase%20Retrieval%202026-12-12.md).

**S11 larger set and index (2026-12-12):** the set is now **100** questions, 50 same-words and 50 different-words, with 37 short, 38 long and 21 two-record answers. The exact shard control scored **88% same / 52% different at 5** and **96% / 64% at 20** at **122.1 ms median / 238.6 ms p95**. A cached exact candidate stage (not an approximate cut: it still scans every vector) keeps all 100 top-20 sets and cuts search to **71.0 / 153.6 ms**. TinyBERT top-10 raised same R@5 to **94%** and different R@5 to **58%**, but its p95 failed 4 of 7 runs; **no reranker is adopted**. Details: [S11](vault/30%20Memory/S11%20100-Question%20Paraphrase%20and%20Index%202026-12-12.md).

**S13 write path (2026-12-12):** search measured **43.1 / 49.8 ms** over 30 repeats, with a **3.7 ms** exact vector compare and **no reranker**. One add was **144 ms**, one edit through supersede **126 ms** and one delete **12.7 ms**. A one-transaction `add_many` / `edit_many` path cut **50 adds from 9.455 s to 3.867 s** and **50 edits from 3.324 s to 0.710 s**. Frozen search quality stayed at **88/96 same** and **52/64 different** at R@5 / R@20. Int8 shortlists, fewer dimensions and keyword prefilters all changed the exact top-20 set and were rejected. Details: [S13](vault/30%20Memory/S13%20Write%20Path%20and%20Search%20Levers%202026-12-12.md).

**Reasoning-loop memory (2026-12-12, harness only):** the harness is ready and no model or card has run. It will compare the packed-prompt control with a `search_memory` tool and a `read_record` tool on the same 20 frozen questions (10 same-words, 10 different-words; 6,103-record store, hash `b887be6d…`, frozen `2026-12-12`). Each answer is scored on a used gold record id, not only on matching words; the report records tool calls, prompt and output tokens, wall time, peak GPU memory and the cost ratios, and names which tool arm used the tool better (accuracy, then source rate, then tool calls, then wall time). A correct hint with no source fails. The CPU proof is 7 passed and a stub report; the real run waits for Chat 3. Details: [S12](vault/30%20Memory/S12%20Reasoning-Loop%20Memory%202026-12-12.md).

**Snapshot page (2026-12-12):** the Train Snapshots page lists each snapshot with its source run. Roll back asks first and names the snapshot, model and run; it says that later runs stay on disk but stop being the current lineage. It calls the app's proven `snapshots.rollback`, which saves a before-rollback copy of the current weights. Delete asks first, removes one snapshot folder only, and refuses a snapshot named by the current lineage's `base` or `rolled_back_to`; the refusal names the run that depends on it. The routes call `snapshots.rollback` and `snapshots.delete`; they do not copy or delete weights themselves. Details: [Pages and API](vault/50%20Website/Pages%20and%20API.md) and [Site Rebuild Results](vault/50%20Website/Site%20Rebuild%20Results%202026-12-12.md).

**The site is project-aware:** the Memory page has a project switch, shows `Project alpha + shared` above a one-project-plus-shared graph, and counts records in that scope. The Chat page names the next turn's project and saves the project on each answer, so a saved answer says `This turn ran as Project alpha + shared.` Old saved answers have no project field and say `Project: unknown, saved before projects.`; the page never invents a project. Both graph routes require `project_id`; `all_projects=true` is the only admin whole-store read. The live browser proof (no model) showed `default` with 41 nodes, 36 edges and 227 records, `shared` with none, and a stale `ghost` value resolving to `default`. The one-shot card proof is `scripts/prove_project_chat.py`; its free check passed and it is ready to run. Run `E:/BubbaAIv2-s1-venv/Scripts/python.exe scripts/prove_project_chat.py` after the free check; it has not run a model yet. Details: [Graph Endpoint Project Scope](vault/50%20Website/Graph%20Endpoint%20Project%20Scope%20Note%202026-12-12.md).

**Chat memory evidence (2026-12-12, no model):** under each Chat answer, a plain list gives one line per used record: its id, project, the day it was written, its first text line, the match score, the matched words and the live-check state. A lexical-only record that shares a subject word is labelled as a word match only. A record whose live check did not run says **not re-checked** with the reason; a failed check says when it was attempted and why it did not verify; a verified record says what it was checked against and when. An answer with no used records says so in one line and says whether the model answered from its weights or refused. The list is under the answer itself, not a card or a second panel, and the answer text is not changed. A finished reply carries the evidence in both `bubba_memory` and `X-Bubba-Memory`; a stream carries it in `X-Bubba-Memory`. Both use one evidence shape, and only the full record text is omitted from the header. No second scorer exists. Tests: **29 passed** in `tests/test_serving_memory.py` (including a real finished-reply proxy header), **22 passed** in `TrainWebsite/tests/test_chat_tools.py`, and the new Playwright test `TrainWebsite/tests/test_chat_memory_page.py` **1 passed**; no model or card ran. The older browser screenshots show the earlier id/source/badge UI; the new list is proved by the page test, not by a new screenshot.

## Documentation

- [00 Start Here](vault/00%20Start%20Here/00%20Start%20Here.md): the vault front door.
- [10 Architecture](vault/10%20Architecture/10%20Architecture.md): base, adapter, wrapper, serving.
- [20 Trainer](vault/20%20Trainer/20%20Trainer.md): loop, config, checkpoints.
- [30 Memory](vault/30%20Memory/30%20Memory.md): tiers, facts, graph, S0-S12.
- [40 Data](vault/40%20Data/40%20Data.md): the mix and its licences.
- [50 Website](vault/50%20Website/50%20Website.md): pages, API, browser proofs.
- [60 Testing](vault/60%20Testing/60%20Testing.md): suites, gates, every run.
- [70 Operations](vault/70%20Operations/70%20Operations.md): drives, backups, secrets, move.
- [80 Release](vault/80%20Release/80%20Release.md): model card, licence, release gate.
- [90 Log](vault/90%20Log/90%20Log.md): what changed, dated.
- [Inventory](INVENTORY.md): every moved file and why.

## Licence and limits

The base model is **LFM3-1.7B**, used under the **LFM Open License v1.0**. The licence grants the right to reproduce, prepare Derivative Works of, publicly display, publicly perform, sublicense, and distribute the Work and such Derivative Works in Source or Object form (Section 2). Its revenue cap is **10 million US dollars a year**. The licence does not settle the exact boundary at $10M: Section 5(a) conditions commercial use on not exceeding the Threshold, while Section 5(b) excludes a Legal Entity that exceeds it. The safest reading is to stay below $10 million and seek a separate licence at or above it. It is **not open source**. The base stays as it is: it is frozen and unmodified, and its terms apply to the base and to any model made from it; the code is MIT. A public repository does not change those terms.

The code is MIT licensed (`LICENSE`); that licence does not cover the weights.

The code and the site are here. Weights and GGUFs publish to Hugging Face when they are ready. This repository never carries them because a Git repository is the wrong place for multi-gigabyte files. No adapter is trained for release yet. Expected sizes, not measured: F16 weights about 3.5 GB; Q5_K_M about 1.2 GB; Q6_K about 1.4 GB; the LoRA adapter under 0.2 GB.

**If we publish weights:** a merged model is a derivative work. The licence does not name an adapter; the safe reading is to treat an adapter alone as a derivative work too. Any published weights must include a copy of the LFM Open License v1.0, keep the base's copyright, patent, trademark and attribution notices, mark changed files, and include any NOTICE attribution. The licence does not prescribe a specific attribution sentence; a safe wording is: "Bubba 1.7B is a derivative of LFM3-1.7B by Liquid AI, Inc., used under the LFM Open License v1.0."

The release notice is [NOTICE.md](NOTICE.md); the derivative statement is [DERIVATIVE_STATEMENT.md](release/DERIVATIVE_STATEMENT.md).

The card holds 12,288 MiB; 8,192 tokens is the safe sequence and 32,768 does not fit. Measured 2026-12-12, [Hardware Budget](vault/20%20Trainer/Hardware%20Budget.md) (the table).

What is not built: no release adapter or release merge; the Hugging Face download and the rest of the export chain are open; the S2 benchmark is repinned and **8 passed** against the 228-row / 224-active store (2026-12-12); the dashboard (D17) and the eval consumer (D08) are unfinished; there is no vision. The full list: [Release Plan](vault/80%20Release/Release%20Plan.md) (what ships), [Test Run](vault/60%20Testing/Test%20Run%202026-12-12.md) (open tests), [Site Rebuild Results](vault/50%20Website/Site%20Rebuild%20Results%202026-12-12.md) (open defects), [Licence](vault/80%20Release/Licence.md) (the terms).
