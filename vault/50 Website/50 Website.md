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
- [[Pages/Serve|Serve]]: `/serve` - llama.cpp release path, context 4,096 to 262,144, the server's own health and exact command, start and stop.
- [[Pages/Chat|Chat]]: `/chat` - sessions, streaming, the 256k request rule.
- [[Pages/Code|Code]]: `/code` - local tree, file view, save, guarded edits.
- [[Pages/Memory|Memory]]: `/memory` - the empty store and its expected path; no invented rows.
- [[Pages/Eval|Eval]]: `/eval` - one form with a suite choice; runner still open.
- [[Pages/Settings|Settings]]: `/settings` - folders, theme, process registry, legacy count.

## The state today

- The new pages are live from `E:\BubbaAIv2`. `/api/health` answers; all eight pages return 200.
- The pages call `/api/v2` (90 routes). The old `/api` remains for the carried tests.
- The site files are **55 passed, 6 skipped, 0 failed**. The skips need a GGUF, a worker or a card that this pass did not provide.
- Feature parity is **16 built, 20 partial, 13 open, 2 dropped**. This is not a finished parity pass.
- D05, D08, D12, D17, D18, D24, D29 and D34 are not fully closed. D10 is closed by the real serve test; D11 now checks the serving config. The rest of the 38 have a passing test or a stated reason.
- The model is in the new home's root: `F:/bubba-models/lfm3`, a junction to `F:/bubba-cache/lfm3`. Serve answered through llama.cpp on 2026-12-12; Chat still has no adapter and uses the same server.
- The memory store is missing. The page lists `E:\BubbaAIv2\store\memory.sqlite3` and shows no rows.

## Notes

- [[Pages and API]]: every page and the API groups.
- [[Running the Site]]: start, port, console and state.
- [[Site Rebuild Plan]]: the build order and what the pass did.
- [[Site Rebuild Results 2026-12-12]]: boot evidence, the 38-defect table, break results and open work.
- [[Parity 2026-12-12]]: all 51 features with the honest status.
- [[Page Audit 2026-12-12]]: every file created, edited or deleted in this pass.

The old site contract in `TrainWebsite/CONTRACT.md` still describes old exports. The new interface is the contract in `E:\BubbaAI\reports\website_api_2026-12-12.md`; do not treat the old internal contract as the new design.
