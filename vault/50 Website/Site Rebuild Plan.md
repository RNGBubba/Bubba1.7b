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
4. **Parity.** Carry every feature or drop it with a written reason. Features 50 and 51 are dropped and stay open.
5. **Break.** Kill a run, remove a model file, test low disk, feed a bad dataset. The site must say what happened.

## The eight pages

Start, Train, Serve, Chat, Code, Memory, Eval and Settings. See [[50 Website]] for the links and [[Pages and API]] for the routes.

## What this pass did

- Registered the eight page routes before the old static mount, so `/eval` resolves to the rebuilt shell.
- Added `site_store`, `site_models`, `site_datasets`, `site_jobs`, `site_standin` and `site_api`, with 88 `/api/v2` routes.
- Added the shell, CSS, page script and page router under `web/site`.
- Built one eight-state job machine with a lock, heartbeat, fingerprint and recovery; one model registry for the new home; one dataset registry with the guarded delete; one error envelope; one context budget.
- Kept the old `/api` and old static files only for carried tests.
- Added `TrainWebsite/tests/test_site_rebuild.py`: 40 pass, 7 skip.
- Confirmed the site boots from `E:\BubbaAIv2` and all eight pages return 200.

## What is not done

The pass is not at feature parity. See [[Parity 2026-12-12]]: 16 built, 20 partial, 13 open, 2 dropped. The worker-backed features (doctor, export, eval runner, dashboard, J-Space, Graph RAG, code agent) are open. Eight defects are not fully closed: D05, D08, D12, D17, D18, D24, D29, D34. D10 is closed by the real llama.cpp start and stop. The site says `not_built` or `Unknown` for them; it does not fake a result.

## The gate

- Every page answers from the new folder. **Met.**
- A fresh machine with one card follows the guide with no terminal. **Not met**; the local `.venv` holds pytest and numpy (not the web app), the site runs under `trainer_python`, and the model sits on `F:` through a junction.
- The site has no hard-coded drive, base name or context limit. **Mostly met**; paths come from config, the new model roots are new-home roots, and the old folder is not aliased.
- Every page passes the break pass. **Met for the testable breaks**; the worker-backed breaks cannot run.
