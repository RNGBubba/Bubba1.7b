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

Measured 2026-12-12, after the overnight-safety pass and its audit fixes: the full suite was **1,195 passed, 35 skipped, 9 failed** in 419.5 s. All 9 failures are outside this pass's files: 2 in `tests/test_store_guard.py` because `python -m bubba` could not run (`bubba/__main__.py` was missing; it is now added, so the store-guard file is **6 passed**, but the full suite was not rerun), and 7 in `TrainWebsite/tests` while another owner's `llama-server` held the card (PID 11300, base GGUF, port 58215, 3,744 MiB) and a new chat stream route was not yet in `CONTRACT.md`. No trainer, overnight or path-guard test failed. The release-chain run before it was **1,166 passed, 20 skipped**, 0 failed in 433 s. The earlier run in this pass was 1,121 passed, 6 failed, 20 skipped, 6 errors; every failure and error was outside the trainer, in the serving owner's files and the site path guard; the serving failures and the earlier guard failure now pass. The path guard caught two fixed drive literals this pass had added to `scripts/chain_release.py`, and one in an `export.py` docstring; all three are fixed, the chain reads every path from `configs/paths.json`, and the guard passed the files of that pass at that run; the current four-script failure is recorded in the rebuilt-site section. The new trainer files and the two overnight scripts read every drive from `configs/paths.json`, and `recordbase.py` names no drive in its help text. The two new memory scripts read the project root from `__file__`, so the site path guard passed the files of that pass; the current four-script failure is recorded in the rebuilt-site section. The guard note is [Path Guard Known Issues](vault/50%20Website/Path%20Guard%20Known%20Issues.md). The trainer's own suite is **45 passed** (34 build, 7 signals, 4 chain seams); the overnight tests are **19 passed** and the night-plan tests **14 passed**. The trainer batch that covers this pass is **74 passed**: build, chain seams, overnight, night plan, backup and the site path guard. The rebuilt site suite (`test_site_rebuild.py`) was **49 passed, 6 skipped** at that earlier run; the current site counts are in the rebuilt-site section below, and the other site files are the website owner's.

The memory evaluation has its own tests. The S0 and fusion tests run on `E:` in under a second:

```bat
.\.venv\Scripts\python.exe -m pytest tests\test_memory_eval.py tests\test_memory_fusion.py --basetemp=E:\BubbaAIv2\.cache\pytest-tmp -q
```

**24 passed, 0 failed** in the eval/fusion pair (16 S0/eval, 8 fusion); S3 adds 7. The S1 embedder tests need the S1 environment and the cached model:

```bat
E:\BubbaAIv2-s1-venv\Scripts\python.exe -m pytest tests\test_memory_s1.py --basetemp=E:\BubbaAIv2\.cache\pytest-s1 -q
```

**5 passed, 0 failed** on 2026-12-12; the 173-record index test takes most of the 41 s. The S2 tests need the same S1 venv and the cached BGE and reranker models; the command is in `data/eval/memory/README.md`. **8 passed, 0 failed** after S3. The S3 tests are **7 passed** in 0.63 s with the real `Retriever`/`run_questions` model; the real-store and readiness files add **4 passed**. The S2-close mixed session was **30 passed** in 103.71 s; with S3 the pieces are 24 + 5 + 8 = 37, but the mixed session was not rerun. The current scoped memory suite (7 files, no S1/S2/S3/rows) is **80 passed** in 28.86 s; it includes the 8 writable/confirmation tests and the vector-first fusion test. S1 is **5 passed**, S2 is **8 passed**, S3 is **7 passed**, the real-store file is **2 passed**, readiness is **2 passed**, and `tests/test_store_guard.py` is **6 passed** after `python -m bubba` was made to work. The site path guard was **2 passed** after the two memory scripts stopped hard-coding a drive; the current guard has one external four-script failure, recorded below. The full suite above was not rerun in the S0, S1, S2, S3 or S5 pass. `test_memory_rows.py` needs `pyarrow`, which the S0 environment does not have. A broad `pytest -k memory` in the S0 venv stops on unrelated torch imports; use the scoped command. The S5 evidence is in [S5](vault/30%20Memory/S5%20Real%20Content%20Memory%202026-12-12.md).

## The rebuilt site (2026-12-12)

`/` and the seven named pages are the rebuilt surface, not the old skeleton. They are Start, Train, Serve, Chat, Code, Memory, Eval and Settings. The pages call `/api/v2`; the old `/api` stays for the carried tests. The new pages are served before the old static mount, so a page name that exists in both places resolves to the new page.

- [Start](vault/50%20Website/Pages/Start.md), [Train](vault/50%20Website/Pages/Train.md), [Serve](vault/50%20Website/Pages/Serve.md), [Chat](vault/50%20Website/Pages/Chat.md), [Code](vault/50%20Website/Pages/Code.md), [Memory](vault/50%20Website/Pages/Memory.md), [Eval](vault/50%20Website/Pages/Eval.md), [Settings](vault/50%20Website/Pages/Settings.md).

The measured rebuild result is [here](vault/50%20Website/Site%20Rebuild%20Results%202026-12-12.md): the Chat/Eval/site-rebuild group is **90 passed, 4 skipped** (61 site-rebuild, 29 stop/tool/eval); the real serve file is **6 passed**; the whole site test directory is **733 passed, 11 skipped, 1 failed**. The one failure is the path guard on four scripts from another owner's arm measurement (`scripts/adopt_check.py`, `scripts/measure_memory_arms.py`, `scripts/measure_refusal_arms.py`, `scripts/rate_arms.py`); the site's own files are clean. The 11 skips are 4 open defects (D05, D12, D17, D29) and 7 carried skips. The honest [51-row parity table](vault/50%20Website/Parity%202026-12-12.md) is 17 built, 20 partial, 13 open and 1 dropped. Chat tools are built: the release path runs the serving owner's one loop, the page shows the steps, and the real tool turn read 31-F from `toolbox/docs/q7-notes.txt`. Chat Stop is server-side and survives a reload. The Eval page has a GGUF/PyTorch transport and shows `fixed set: 300 items`; a 1-item GGUF run scored 1/1, and the 300-item run is mrbubba's to start. The Serve page shows a sourced VRAM line and a real failed-start block. It is not a finished parity pass.

The merge policy is `finished_only`: only a clean finish may merge. A stopped or failed checkpoint is never merged automatically. The site is loopback only, with no login and no users. The model registry scans only the new home's configured roots; there is no alias map to the old folder. The memory store is live at `E:\BubbaAIv2\store\memory.sqlite3`; `/memory/status` reports 223 live records after the browser turns (222 at the start of the proof) and `available:true`. Chat sends `memory:true` when the store and serving's own `/health` probe both agree, shows each used record's id, source and kind, and marks an answer with no record id **Unsourced**. The browser proof returned `Blue Heron 42` with five record ids; the unknown lighthouse-cat question returned `I do not know.`

The LFM3 folder in the new home is a junction to `F:/bubba-cache/lfm3` (no 3.4 GB copy), so the registry lists it as ready and a run can start from the Train page. The fixed eval runner is built with a GGUF or PyTorch transport; a 1-item GGUF run scored 1/1. Export/merge, the EvalScope dashboard, the doctor, J-Space capture, Graph RAG, the code agent and memory snapshots return a plain `not_built` line in this pass. D05, D08, D12, D17, D18 and D29 are not fully closed; D24 and D34 are closed by real tests. All of this is listed in the results note, not hidden.

Serve a model from the Serve page. It starts the release path, like this:

```powershell
.\.venv\Scripts\python.exe -m bubba.serving --engine llamacpp --port 8090
```

The backend reads `configs/serving-llamacpp.json`, starts `llama-server` from `E:\BubbaAI\tools\llama-b13132-cuda12`, waits for `/health` and proxies `/v1/*` on loopback. It runs without torch. The page shows the server's own state and exact command. Measured 2026-12-12: one real start at 8,192 tokens, q8_0 key and value cache, a real chat answer and a real stop. The served GGUF remains `F:/bubba-cache/gguf-speed/LFM3-1.7B-Q4_K_M.gguf`: it scored 10/10 on the 10-item fixed_v2 smoke eval, equal to F16, at 117/130/158 generation tok/s for 8,192/32,768/131,072 context. Q4_K_M is the fastest at long context and uses the least memory. It clears the 100 tok/s goal, not the 200-300 target. The refusal-arm pass measured the exact 32,768 long question: Q4_K_M is **137.338 tok/s** and the raw answer still prefixes "I do not know"; the Arm 4 strip removes that prefix on both proxy paths (**135.867 tok/s**, starts with the record, real id, `sourced:true`), and the unknown question still refuses with `sourced:false` at both 8,192 and 32,768 when the cap is 1,024. The stream is buffered and stripped too; a memory answer does not show live tokens. Q5_K_M is clean on that question at **125.777 tok/s**, but at 32,768 it calls the lighthouse record the submarine answer (`sourced:true`) and fails the existing unknown-question test; Q6_K does the same at **117.203**. F16 is clean on both: its last measured exact-long answer was clean at **57.724** (prior 67.55; the final rerun was blocked at 614 MiB), its 32,768 short answer was **69.387** in the prior arm, and its 32,768 unknown answer refuses with `sourced:false`. F16 is about half Q4's speed (51/55/49/54 against 117/130/158) and uses more memory, so Q4_K_M stays by the speed decision; the prefix is stripped on both paths, memory streams are buffered, and mrbubba has the clean-but-slow F16 choice. The Q5 speed cost is **13.967 tok/s (10.0%)** at the exact 32,768, **6.155 (3.5%)** at 8,192, and **12.236 (7.7%)** at 131,072. The clean same-card Q4 baseline is **131.647/120.404/121.392/120.323 tok/s**; batch 1,024 is rejected on the 4,096 row (**125.785**), and KV f16 held **149.733/175.591/175.258/173.650** but was rejected after its real group produced two invented record ids (45 passed, 3 failed). q8_0 KV stays. The current full group is **50 passed, 1 skipped in 82.87 s** (the 3.15 live-store wheel); the real stream-hook test passed inside it. The earlier 48/1 was before the two new proxy tests; the 32/19 runs were card-blocked; the copied-store S1 test is **1 passed**; tool choice is **5/5** real ids and **0** invented; the stop tests pass. The PyTorch engine (`--model <folder>`) is the second choice and needs the trainer's Python stack; the site starts it under `trainer_python`. The LFM3 weights are at `F:/bubba-cache/lfm3`; the site reaches them through the junction above.

Memory now reaches the prompt on this path. The proxy searches the configured store, puts the top records in one system message with their ids and sources, and adds a `bubba_memory` result so an unsourced answer is not shown as remembered. Before the split, the fast serving checks were **24 passed** and the full serving group was **31 passed, 18 skipped**; every real test skipped because another owner's `llama-server` (PID 14220) held the card, and the live test skipped under the 3.15 venv where ONNX Runtime has no wheel. After the split, the fast group is **34 passed, 18 deselected**, and the earlier real group was **48 passed, 1 skipped** plus S1 **1 passed**. The current full group is **50 passed, 1 skipped** in 82.87 s; the one skip is the 3.15 live-store wheel, and the S1 copy test is **1 passed in 9.72 s**. The earlier 48/1 was before the two new proxy tests; the busy 32/19 runs were card-blocked. The earlier threads-2 repeat that overlapped the trainer is discarded; no further model was stacked. On a quiet card the earlier full run was **45 passed, 1 skipped**, and the live-store proof was **1 passed** under `E:/BubbaAIv2-s1-venv`. The model chose `search_memory` on its own for five store-only questions (**5/5** tool, **5/5** real ids, **0** invented); the automatic block stays the default. The v2 live store and BGE were proved through this path on 2026-12-12 under the S1 venv: `/health` reported `memory_available:true` against `E:/BubbaAIv2/store/memory.sqlite3`; the code-name question returned `Blue Heron 42` with `rec_5094f082b7d52a80` (`sourced:true`, six records used, one left out by the 3,000-character budget); the lighthouse question returned **“I do not know”** because the v2 store has no lighthouse record. The lighthouse test facts live only in the serving fixtures. The proof ran under the S1 venv. The site launcher now chooses that interpreter (`site_llamacpp.python_exe()` prefers `E:/BubbaAIv2-s1-venv/Scripts/python.exe`), and a site-started serving reports `memory_available:true` with the real store path. The pre-fix 32,768 run used 26,092 prompt tokens, 5.80 s, 3,953 MB peak, block 542/1,600. The current Q4 exact run is **26,093 prompt tokens, 137.338 tok/s** raw; the Arm 4 proxy answer is **135.867 tok/s**, record-first, `sourced:true`. The final clean arms are batch 1,024 (**125.785/124.746/129.924/121.227**, rejected at 4,096) and KV f16 (**149.733/175.591/175.258/173.650**, speed holds but its real group had two invented ids, so rejected). q8_0 KV and the default batch stay. See [the llama.cpp serving path](vault/10%20Architecture/The%20llama.cpp%20Serving%20Path.md#speed-pass-2026-12-12). The live-store test now copies the store to a temp root and uses a temp config, so pytest does not open the owner's file and no maintenance flag is used; that copy test passed **1 passed in 9.72 s** on the quiet card. The full-suite line above is the site/trainer run before this serving pass, not a new whole-project run. The order, the real answers, the five tool-choice questions, the long and combined runs, the live store and the stop proof: [the llama.cpp serving path](vault/10%20Architecture/The%20llama.cpp%20Serving%20Path.md#memory).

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

A model folder runs its own Python, so the trainer loads one only when its weights match a manifest. A vendor base ships no manifest. To start a run on one, add a trust record at `TrainWebsite/data/site/models.d/<model id>.json` with `{"trusted": true, "trust_reason": "why you trust it", "model_sha256": "<sha256 of model.safetensors>"}`. The hash is the gate: the site hashes the weight file before the job and refuses with a plain message naming the file when one byte changed, when the record has no hash, or when the record is missing. A matching record starts the run with `TRAINWEBSITE_ALLOW_UNVERIFIED=1`, and the job record and `train.log` say it is trusted by record, not by a manifest. The base lives at `F:/bubba-models/lfm3` (a junction to `F:/bubba-cache/lfm3`, outside this tree); its record is on this machine. `configs/paths.json` names the real folder as `base_model` (`F:/bubba-cache/lfm3`), and the chain and the trainer read that key; the junction stays only for the site's model scan.

```powershell
.\.venv\Scripts\python.exe TrainWebsite\trainer\train.py --config <run>\config.json
```

The supported path is the site's New Run page, which writes that config for you: model, dataset, sequence length, batch, accumulation, steps, learning rate and adapter rank. The dataset format is parquet shards with `text` or `messages` columns, built by the site or by `scripts/build_mix_v2.py`.

Time: at 939 tokens a second, a 1.2B-token pass takes about 14.8 days of pure training time, before loading and data waits. The old build measured 211.9 tokens a second; that number is not this base.

The loop, the keys and the limits: [trainer overview](vault/20%20Trainer/Trainer%20Overview.md) (load, wrap, step, save).

## A run that survives the night

A run that starts before bed must not fail silently at hour four. The trainer writes every checkpoint atomically, keeps the last five, saves every 50 steps when the run asked for no interval, and continues from a checkpoint with the optimizer, the scheduler and the random state restored. The proof is [2026-12-12 Overnight Safety](vault/90%20Log/2026-12-12%20Overnight%20Safety.md).

- **Resume is exact.** 40 steps straight against 20 + stop + resume: all 40 losses matched to five decimals (max difference **0.000000**, **0 of 40** over 1e-4) and the final adapter file has the same sha256. The resumed stream skips the 20 batches the first segment trained, so no batch is trained twice.
- **No half checkpoint.** The writer fills `.step_*.tmp-<pid>`, flushes every file, then renames. A real kill during the write left the previous checkpoint readable and no `step_*` folder behind. An incomplete folder with a final name is moved aside, never deleted.
- **Preflight refuses with a number.** It reports the dataset's rows and tokens, free space for the checkpoints, the base hash against its record, the context against the card, and a time estimate from the rate this base measured. A 65,536-token run was refused before the base loaded: "needs about 50400 MiB; the card has 12287 MiB".
- **A dead run says so.** `python TrainWebsite/trainer/recover.py --run-dir <run>` checks the recorded pid. When it is gone it marks the run `interrupted`, names the step and the last complete checkpoint, and prints the resume command; `--write` puts that checkpoint in the config and `--json` prints `dead: true` and the ready command for a page. Until a human or the site runs it, `status.json` still says `running`; automatic detection belongs to the site supervisor (its owner).
- **The rate line is measured.** `tok_s` is the tokens of the step that just finished over its own seconds; `eta` is the smoothed step time times the steps left.
- **The plan is printed before the run.** The preflight turns the measured rate and the measured checkpoint into an 8-hour and a 12-hour plan (steps, tokens, passes, checkpoints, disk) and logs one plain sentence before the base loads; the same line is in `status.json` under `preflight.plan_line`. The two proof runners share `scripts/proof_harness.py` for the config, the launch, the result and the curve; `overnight_proof.py` keeps the stop watcher and `night_plan_run.py` keeps the night-plan report, so both scripts remain but the harness has one copy. On the real packed mix the median was **1,019.4 tokens/s**, one checkpoint is **197.9 MB**, keep-5 peaks at **1.19 GB**, and **8 hours is 7,167 steps / 29.4M tokens / 0.03 of one pass**. A 200-step run on the real rows measured **1,050.1 tokens/s (+3.0%)**, **808.8 s** against a 803.6 s plan, and loss **2.62 -> 1.01**. The proof is [2026-12-12 Night Plan Proof](vault/90%20Log/2026-12-12%20Night%20Plan%20Proof.md).
- **A base changes only by record.** `python TrainWebsite/trainer/recordbase.py --model-path <base> --confirm-updated --reason "..."` re-records the hash. Without the flag it refuses; with it, the old and new hashes, the user and the reason go into the record and `models.d/record-base.log`.

The GGUF converter is a pinned copy at `tools/llama.cpp` (commit `aa16847d`, in `PIN.json`); the chain no longer reads the old tree. The copy is local, not in git, because it is 211 MB; the pin file is tracked. A fresh clone rebuilds it with one command, `python scripts/fetch_llama_cpp.py`; `--check` verifies the copy against the pin's converter SHA-256 without the network.

## How memory works, in plain words

The memory stores four things: the last few turns, a record of every turn and tool result, the facts and notes distilled from them, and named procedures.

When you ask a question, it cleans the question, searches by keyword, by meaning and through the graph, fuses the three lists, keeps the best 12 items under a token budget, and puts the strongest item last. Then it answers and writes back one record and any new fact that has a source.

It never deletes a fact. A correction closes the old fact with a date and shows both. A fact with no source is not a fact. The model may propose a fact; it may never write one as true. Decay lowers a ranking; it does not delete.

The live store is **`E:/BubbaAIv2/store/memory.sqlite3`**; the BGE shard is beside it at `store/vectors/bge-small-en-v1.5/vectors.f32`. The one config value that names it is `memory_root` in `configs/serving-llamacpp.json`; the memory reader appends `store/memory.sqlite3`. BGE is the live embedder, set by `configs/memory.json`; `vector_first` is the live fusion rule. The live store has **223 active records and 445 BGE rows** after the browser proof wrote one record (222 and 222 at the start); the old hash arm still has 222 rows. The old `E:/BubbaAI/store` copy remains only as a fallback and is not written by v2.

S0 measured the old store on 2026-12-12: recall@5 **12.06%**, recall@20 **31.21%** on the 141 retrieval questions (150 labelled, 9 state checks). Lexical search alone finds **99.29%** at 20; the sum-RRF fusion was throwing those hits away. S1 fixed the fusion: **97.16%** recall@5 and **99.29%** recall@20 with the old hash vector, and **0.8365** MRR with the real BGE. The BGE adds ranking quality, not recall on this set. A symmetric vector-only protection was trialled and cost 5 points; keyword-first is accepted (99.29% against 94.33% and 90.78%) and the symmetric rule is not built. [S0 baseline](vault/30%20Memory/S0%20Baseline%202026-12-12.md) has the baseline; [S1](vault/30%20Memory/S1%20Fusion%20and%20Embedder%202026-12-12.md) has the cause, the three columns, the trial and the cost.

S2 re-embedded the 49 old records on a snapshot: `S0-SEM-038` closed 1→0, and the 222-record BGE index scores **99.29% @5 and 100% @20** on the store-word set. It also wrote 40 no-shared-word paraphrases. On those, the BGE vector channel finds **77.5% @20**, but the keyword-first fused path finds **35%**: the rule protects lexical noise and pushes out 17 of the 31 vector hits. The real embedder earns its time; the fusion rule is the bottleneck on that set. The cross-encoder is rejected: the fair batch-1 mean is over the 170 ms budget, and it lowers paraphrase recall@5 and MRR. Its 512-token window truncates the longest record (2,675 words); a chunked reranker is a later experiment. S1 has no paraphrase baseline, so the S1 no-worse gate is store-word only. [S2](vault/30%20Memory/S2%20Paraphrase%20and%20Reranker%202026-12-12.md) has both tables and the reranker numbers.

S3 built the conditional rule. Confidence is the top keyword hit's coverage of the query's content words; the threshold is **1/6**, the lowest store-word coverage. On BGE it gives **99.29/100 store and 37.5/70 paraphrase**; on hash it gives **0/2.5**, so the hash conditional was never adopted. S4 moved the working 222-record BGE store into v2 and made BGE live. The same 222-record index gives **store 97.16/100/0.8731 and paraphrase 42.5/77.5/0.3343** on the vector-first union, against **99.29/100/0.8853 and 37.5/70/0.3140** on conditional. Store R@20 ties at **1.000**; paraphrase R@20 rises **7.5 points** to **0.775**. Vector-first is adopted because the gate was R@20 on both sets. It gives up 2.13 store R@5 points and 0.0122 store MRR, recorded as the trade-off. The store is writable: a live id/source write was found by both arms, an unconfirmed forget was refused, and a confirmed forget plus compaction returned the BGE shard to 222. PRF expansion is rejected: 35/77.5 against 42.5/77.5, at 3.3× the mean time. The reranker is out for good. [S4](vault/30%20Memory/S4%20Live%20Writable%20Store%202026-12-12.md) has the move hashes, the arm table and the write/forget proof; the corrected capacity table is in [S5](vault/30%20Memory/S5%20Real%20Content%20Memory%202026-12-12.md); [S3](vault/30%20Memory/S3%20Conditional%20Fusion%2C%20Live%2049%20and%20Expansion%202026-12-12.md) has the conditional run.

S5 added a separate real content store. `E:/BubbaAIv2/real-store/store/memory.sqlite3` holds **10,000** BGE chunks (53,768,269 bytes) from the vault, README, repo docs, code comments and plans; chunks are 96 characters with 16 overlap and carry their path and full heading. The build skipped **11** exact duplicate bodies and left **2,591** chunks beyond the cap, and took **464.5 s**. On 40 real project questions it scores **R@5 70.0%, R@20 85.0%, MRR 0.5619** overall; the 20 same-word questions score **90/95%** and the 20 different-word questions **50/75%**. A fresh process loads the saved store and BGE in **0.688 s** and answers without re-embedding. The corrected 50-add capacity run is **126.7/99.7/105.6 ms** median add and **13.5/22.0/75.7 ms** median search at 222/2,000/10,000; the old 230.8/175.8 ms pair was one cold add and is withdrawn. [S5](vault/30%20Memory/S5%20Real%20Content%20Memory%202026-12-12.md) has the store, the question set, the restart and serving proofs, the readiness probe and the three cleanups.

Tiers, retrieval and the rules: [memory tiers](vault/30%20Memory/Memory%20Tiers.md) (working, episodic, semantic, procedural) and [retrieval](vault/30%20Memory/Retrieval.md) (the six-step loop).

## Where the details live

- [What this is](vault/00%20Start%20Here/What%20This%20Is.md) (the parts and their state).
- [Architecture](vault/10%20Architecture/10%20Architecture.md) (base, adapter, wrapper, serving).
- [The llama.cpp serving path](vault/10%20Architecture/The%20llama.cpp%20Serving%20Path.md) (memory in the prompt, the real answers, the fixed set and the eval).
- [Trainer](vault/20%20Trainer/20%20Trainer.md) (loop, lifecycle, every key).
- [Memory](vault/30%20Memory/30%20Memory.md) (tiers, facts, the graph). The measured baseline is [S0](vault/30%20Memory/S0%20Baseline%202026-12-12.md); the fusion fix and the embedder are [S1](vault/30%20Memory/S1%20Fusion%20and%20Embedder%202026-12-12.md); the 49 re-embed, paraphrase set and reranker are [S2](vault/30%20Memory/S2%20Paraphrase%20and%20Reranker%202026-12-12.md); the conditional rule, live BGE write and expansion are [S3](vault/30%20Memory/S3%20Conditional%20Fusion%2C%20Live%2049%20and%20Expansion%202026-12-12.md); the v2 move, vector-first and writable rules are [S4](vault/30%20Memory/S4%20Live%20Writable%20Store%202026-12-12.md); the real content store, 40 real questions, corrected capacity, restart, serving, readiness and cleanups are [S5](vault/30%20Memory/S5%20Real%20Content%20Memory%202026-12-12.md).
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
- The HF download, export/merge, EvalScope, dashboard and memory capture workers are open; their pages say so. The fixed eval runner is built with a GGUF/PyTorch transport.
- The live memory store is `E:\BubbaAIv2\store\memory.sqlite3`, with BGE as the live embedder and `vector_first` as the live fusion rule. S0, S1, S2 and S3 are measured against the old tree; S4 copied the working 222-record BGE store into v2 and re-verified 1.000 store R@20 and `S0-SEM-038` rank 1. The 49 still have no active **hash** vector; the old hash arm is not the live path. The 3 multi-hop strict misses need the graph. Vector-first was adopted on the R@20 gate (store 100%, paraphrase 77.5% against conditional 100%/70%); it costs 2.13 store R@5 points and 0.0122 store MRR. PRF expansion is rejected; the reranker is rejected for good. The separate real content store is `E:\BubbaAIv2\real-store\store\memory.sqlite3`, and its 10,000-record recall is measured in [S5](vault/30%20Memory/S5%20Real%20Content%20Memory%202026-12-12.md); it is not the live 222 store. The site serving launcher now prefers the S1 Python 3.12 environment, which has the backend and FastEmbed; without it, serving's own health reports memory false with the import reason.
- The GitHub repo and the licence need mrbubba's yes.
- The old part of `TrainWebsite/CONTRACT.md` describes the old exports. A generated `/api/v2` route list is appended so the carried route test covers the rebuilt surface too.

## The five rules

1. Everything is researched and tested, never guessed.
2. If a document and a test disagree, the document is wrong.
3. Every pass is tested end to end.
4. A review comes before the doc audit.
5. Nothing is withheld.
