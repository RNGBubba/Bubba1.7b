---
title: 50 Website
tags: [index, website, site]
status: open
updated: 2026-12-12
path: TrainWebsite
---

# 50 Website

The website is the local console for training, serving, chatting, coding and evaluating. This index points at the rebuilt pages in `E:\BubbaAIv2`, not the retired old skeleton.

## The eight pages

- [[Pages/Start|Start]]: `/` - health, card, RAM, models, active job, snapshot, hidden legacy count.
- [[Pages/Train|Train]]: `/train` - models, datasets, new run, runs, snapshots.
- [[Pages/Serve|Serve]]: `/serve` - llama.cpp release path, context 4,096 to 262,144, the server's own health and exact command, the sourced VRAM line, start and stop.
- [[Pages/Chat|Chat]]: `/chat` - sessions, streaming, the 256k request rule, the tool switch and the visible tool steps.
- [[Pages/Code|Code]]: `/code` - local tree, file view, save, guarded edits.
- [[Pages/Memory|Memory]]: `/memory` - the empty store and its expected path; no invented rows.
- [[Pages/Eval|Eval]]: `/eval` - one form with a suite choice; runner still open.
- [[Pages/Settings|Settings]]: `/settings` - folders, theme, process registry, legacy count.

## The state today

- The new pages are live from `E:\BubbaAIv2`. `/api/health` answers; all eight pages return 200.
- The pages call `/api/v2` (92 routes). The old `/api` remains for the carried tests.
- The site files are **72 passed, 7 skipped, 0 failed**, including 17 no-card tool tests. The whole site test directory is **707 passed, 16 skipped, 0 failed** in 214.30 s; the path guard passed. The 16 skips include the real failed-start test (another workstream's server was recorded) and the six named defects. The site's files are clean; the fixed guard files are on [[Path Guard Known Issues]].
- Feature parity is **17 built, 20 partial, 13 open, 1 dropped**. Chat tools are now built (feature 51); the rest of this is not a finished parity pass.
- D05, D08, D12, D17, D18, D24, D29 and D34 are not fully closed. D10 is closed by the real serve test; D11 now checks the serving config. The rest of the 38 have a passing test or a stated reason.
- The model is in the new home's root: `F:/bubba-models/lfm3`, a junction to `F:/bubba-cache/lfm3`. Serve answered through llama.cpp on 2026-12-12; Chat answers through that server (the base; no adapter is loaded) and now runs the tool loop.
- The memory store is missing. The page lists `E:\BubbaAIv2\store\memory.sqlite3` and shows no rows.

## Notes

- [[Pages and API]]: every page and the API groups.
- [[Running the Site]]: start, port, console and state.
- [[Site Rebuild Plan]]: the build order and what the pass did.
- [[Site Rebuild Results 2026-12-12]]: boot evidence, the 38-defect table, break results and open work.
- [[Parity 2026-12-12]]: all 51 features with the honest status.
- [[Page Audit 2026-12-12]]: every file created, edited or deleted in this pass.
- [[Path Guard Known Issues]]: the seven fixed files and the green final guard.

The old site contract in `TrainWebsite/CONTRACT.md` still describes old exports. The new interface is the contract in `E:\BubbaAI\reports\website_api_2026-12-12.md`; do not treat the old internal contract as the new design.
