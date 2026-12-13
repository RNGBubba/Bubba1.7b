---
title: Site Rebuild Plan
tags: [website, plan, rebuild]
status: open
updated: 2026-12-12
path: TrainWebsite/web/site
---

# Site Rebuild Plan

The site is rebuilt, not patched. The old pages grew by patching and kept the same defects. The new surface is in `TrainWebsite/web/site` and calls `/api/v2`.

## Build order

1. **Audit.** Read the old site and write every defect with a reproduction. The accepted audit has 38 defects and 51 features.
2. **Interface.** Freeze the API in `E:\BubbaAI\reports\website_api_2026-12-12.md`. It is the design of record.
3. **Rebuild.** Build the eight pages fresh against `/api/v2`. Do not patch `web/app.js` page by page.
4. **Parity.** Carry every feature or drop it with a written reason. Feature 50 stays dropped; feature 51 (Chat tools) is built in the later pass on the serving owner's loop.
5. **Break.** Kill a run, remove a model file, test low disk, feed a bad dataset. The site must say what happened.

## The eight pages

Start, Train, Serve, Chat, Code, Memory, Eval and Settings. See [[50 Website]] for the links and [[Pages and API]] for the routes.

## What this pass did

- Registered the eight page routes before the old static mount, so `/eval` resolves to the rebuilt shell.
- Added `site_store`, `site_models`, `site_datasets`, `site_jobs`, `site_standin` and `site_api`, with 88 `/api/v2` routes at that point. The later Setup page added three; the measured total on 2026-12-12 is **103** `/api/v2` method routes and **203** method routes in the app.
- Added the shell, CSS, page script and page router under `web/site`.
- Built one eight-state job machine with a lock, heartbeat, fingerprint and recovery; one model registry for the new home; one dataset registry with the guarded delete; one error envelope; one context budget.
- Kept the old `/api` and old static files only for carried tests.
- Added `TrainWebsite/tests/test_site_rebuild.py`; a later pass added `test_chat_stop.py` and `test_eval_gguf.py`. The earlier group was **90 passed, 4 skipped**; after the latest fixes the Chat/site-rebuild pair is **96 passed, 1 skipped** (67 site-rebuild, 29 stop/tool). The real serve file is **6 passed**.
- Confirmed the site boots from `E:\BubbaAIv2` and all eight pages return 200.

## What is not done

The pass is not at feature parity. See [[Parity 2026-12-12]]: 17 built, 21 partial, 12 open, 1 dropped. The fixed eval runner is built with a GGUF/PyTorch transport, and a finished run now records an export job; the doctor, EvalScope, dashboard, J-Space, Graph RAG and code-agent workers are open. D05, D12, D18 and D29 have passing tests; D05, D18 and D29 are this pass's fixes, and D12 is a regression guard on a cleanup that existed at HEAD. D08 is partial on the eval consumer and D17 has no dashboard worker; both are the eval workstream's and were left there. D10 is closed by the real llama.cpp start and stop; D24 and D34 are closed by real eval tests. The site says `not_built` or `Unknown` for the rest; it does not fake a result.

## The gate

- Every page answers from the new folder. **Met.**
- A fresh machine with one card follows the guide with no terminal. **Partially met**; `Start-TrainWebsite.cmd` creates `.venv` and starts the site, and `/setup` shows every check and writes the first-run flag. The person still needs to put the LFM3 files in the base folder and install the NVIDIA driver; the page names both but downloads neither. On this machine the local `.venv` holds pytest and numpy (not the web app), the site runs under `trainer_python`, and the model sits on `F:` through a junction.
- The site has no hard-coded drive, base name or context limit. **Met on the final run**; paths come from config, the new model roots are new-home roots, and the old folder is not aliased. The path guard has **1 failed test** on four scripts from another owner (one tracked, three untracked); the full site suite is **733 passed, 11 skipped, 1 failed**. See [[Path Guard Known Issues]].
- Every page passes the break pass. **Partially open.** Broken dataset and low disk are proven; the real trainer kill and the port-taken case are exact; the serve kill is proven on an open request with no visible token; the literal model-file move is open because Windows locks the open weight, while its path-removal behaviour and restore are proven. See [[Break Pass 2026-12-12]].
