---
title: 2026-12-12 Site Rebuild
tags: [log, website, rebuild]
status: open
updated: 2026-12-12
path: TrainWebsite/web/site
---

# 2026-12-12: site rebuild

## What changed

- Replaced the old single-page surface with eight pages in `TrainWebsite/web/site`: Start, Train, Serve, Chat, Code, Memory, Eval and Settings.
- Added `/api/v2` in `site_api.py` (92 routes after the Chat tools routes). The old `/api` stays for the carried tests.
- Added one job state machine and recovery (`site_jobs.py`), one model registry (`site_models.py`), one dataset registry with the guarded delete (`site_datasets.py`), one settings/error store (`site_store.py`) and a test-only stand-in launcher (`site_standin.py`).
- Registered the new page routes before the old static mount, so `/eval` resolves to the rebuilt shell.
- Added `TrainWebsite/tests/test_site_rebuild.py` and the eight page notes, the parity table and the results table.

## Measured

- The site boots from `E:\BubbaAIv2` on 127.0.0.1. `/api/v2/health` returns 200; all eight pages return 200.
- The site files: **72 passed, 7 skipped, 0 failed**, including a real 40,960-token start and 17 no-card Chat tool tests. The whole site test directory is **707 passed, 16 skipped, 0 failed** in 214.30 s; the path guard passed. The 16 skips include the real failed-start test (another workstream's `llama-server` was recorded) and the six named defects. See [[Path Guard Known Issues]].
- Defects: D10 now passes on a real llama.cpp start and stop; D11 checks the serving config. See [[Site Rebuild Results 2026-12-12]].
- Features: **17 built, 20 partial, 13 open, 1 dropped**; feature 51, Chat tools, is built. See [[Parity 2026-12-12]].
- No real training run. The model is in the new root, and Serve answered through llama.cpp. The memory store is missing and the page lists its path.

## The Serve page, same day

- The page no longer starts `TrainWebsite/app/llamacpp.py` or a `tools/` path. It starts `bubba.serving --engine llamacpp` with `configs/serving-llamacpp.json`, and shows the exact command from the server's own state.
- Measured: `llama-server` pid 8248, model port 51722, site port 8090, context 8,192, q8_0 key and value cache, load 9.333 s, `/health` ok, one chat answer naming Paris, and a page stop with no process or model port left.
- A second start is refused with the running pid and port; a failed start shows the backend's plain last error; a context outside 4,096..262,144 is refused with both numbers. The later Chat tools pass turned the tool switch on: a real page turn listed `docs` and read `q7-notes.txt` (31-F), with the steps on the page. [[Pages/Serve|Serve]] has the detail.

## What broke or stayed open

- The old static page files remain on disk for carried tests; they are not served. Nothing was deleted.
- Feature 50 (the separate EvalScope form) is dropped by decision and stays open; feature 51 (Chat tools) is built with the serving owner's loop.
- The eval consumer half of D08 and the export half of D18 do not have a worker; both stay open.
- The carried full suite was 1088 passed, 20 skipped, 3 failed. One site-owned failure was the missing v2 route table in `CONTRACT.md`; it is fixed and the contract test passes. Two failures come from another workstream's tests and were not edited here.

## Chat memory evidence, later the same day

- The Chat answer now has a plain list under it, one line per used record: id, project, day, first text line, score, matched words, search channels and live-check state. A lexical-only subject-word record says it is a word match only; an unchecked or failed record says **not re-checked** with the reason. No records says whether the answer came from weights or refused. It is not a card or a panel, and the answer text is unchanged.
- Serving carries the evidence in `bubba_memory` and in `X-Bubba-Memory` for both streamed and finished replies. The finished non-stream proxy now sends the marker too. The evidence shape is shared; only the full record text is omitted from the header. No second scorer was added.
- Measured with no model or card: `tests/test_serving_memory.py` **29 passed**; `TrainWebsite/tests/test_chat_tools.py` **22 passed**; `TrainWebsite/tests/test_chat_memory_page.py` **1 passed**; the focused Chat/project group **65 passed**; `test_site_rebuild.py` was **94 passed, 1 skipped** after the page assertion was updated. The page test covers two records, a failed live check, no records, and the list under the body outside any card or panel. The new browser pictures from the later pass are below; the old screenshots show the superseded id/source/badge UI.

## Live project turn and evidence pictures

- `scripts/prove_project_chat.py` ran on the card on 2026-12-12. It answered `ALPHA-731` from `rec_1771c6bed6346417`; beta `BETA-942` was absent. The saved line was `This turn ran as Project alpha + shared.` The server stopped, the session was deleted, the store restored to **228 records, 449 vectors and 1 procedure**, and **0 proof rows** remained. The card was free again. Result: `data/eval/memory/project_chat_proof.json`.
- The evidence list was read in the real Chat page with a temporary saved conversation. Pictures are under `TrainWebsite/artifacts/chat-evidence/`: `01-all-three-answers.png`, `02-answer-with-records.png`, `03-answer-failed-check.png`, `04-answer-no-records.png`. The fixture was deleted after the pass.

## First-run Setup page

- `/setup` checks Windows, Python 3.15.2, the local `.venv`, PyTorch 2.15.0+cu132 on the RTX 3060, the base and its model files, the chosen quant/context fit, both drives (20 GB each), the store and port 8765. All 11 were found on this machine; no model or card ran.
- Fit and chooser: Q4_K_M, Q5_K_M, Q6_K, Q8_0 and F16 are read from disk; Q3_K_M is planned with no file. Q4 at 8,192 needed 1.2 GB against 11.8 GB free. Q5_K_M at 32,768 saved and became the Train default. A 1,100 MiB card passed Q4 at 4,096; a 2,000 MiB card failed Q4 at 262,144 with a 717.9 MB shortfall and named 131,072.
- The page makes the safe local step (an empty store) and stops at the first blocker with a plain action. `Finish setup` writes `TrainWebsite/data/site/setup.json`; the header keeps the way back. Browser: `/` redirected to `/setup`, Finish opened Start, a reload stayed on Start, and the header link returned. Screenshot: `TrainWebsite/artifacts/setup/01-first-run-ready.png`.
- `Start-TrainWebsite.cmd` is the thin entry around `TrainWebsite/setup.ps1` and `start.ps1`; `setup.ps1` now creates `.venv` and uses the CUDA index. Tests: `test_setup_check.py` **11 passed**, `test_setup_page.py` **4 passed**, contract **1 passed**.
- Clean run, 2026-12-12: clone of `c11c076` in `E:\bubba-fresh-run` with no `.venv`, no `setup.json` and an empty store; `Start-TrainWebsite.cmd -Port 8811` answered in **3 min 55 s** (235 s, pip cache warm), and setup finished at **5 min 50 s**; the model files were already on `F:`, so the 3.5 GB download is extra. 9 found checks and store missing; page button reached Finish in **30.5 s**, Finish wrote the flag and opened Start in **17.9 s**, reload stayed Start in **2.8 s**, header returned in **8.5 s**. Stop in **3 s**; no listener or scratch Python; copy deleted. No click was missing.
- Marker repair, same clone: deleting `.venv/.bubba-ready` made `Start-TrainWebsite.cmd` run setup again; requirements were satisfied, the marker was rewritten, and the site answered in **62 s**. Stop in **3 s**; no listener or scratch Python; copy deleted.
- Weights: `LiquidAI/LFM3-1.7B` is public on Hugging Face, and direct config and licence requests returned **200** with no token. The page and README now name that source, say no account is needed, and state the LFM Open License v1.0 terms.

## Links

- [[Site Rebuild Results 2026-12-12]]
- [[Parity 2026-12-12]]
- [[Page Audit 2026-12-12]]
