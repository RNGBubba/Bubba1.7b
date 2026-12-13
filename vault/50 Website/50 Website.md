---
title: 50 Website
tags: [index, website, site]
status: open
updated: 2026-12-13
path: TrainWebsite
---

# 50 Website

The website is the local console for training, serving, chatting, coding and evaluating. This index points at the rebuilt pages in `E:\BubbaAIv2`, not the retired old skeleton.

## The pages

- [[Pages/Setup|Setup]]: `/setup` - the first-run check: Windows, Python, venv, CUDA torch, base, model files, two drives, store and port; one button for the safe missing steps.
- [[90 Log/2026-12-13 One-Stop Setup|One-Stop Setup]]: `Setup.cmd` / `Setup.sh`, the shared 14 checks, the model table and the missing-item flow.
- [[Pages/Start|Start]]: `/` - health, card, RAM, models, active job, snapshot, hidden legacy count.
- [[Pages/Train|Train]]: `/train` - models, datasets, new run, runs, snapshots.
- [[Pages/Serve|Serve]]: `/serve` - llama.cpp release path, context 4,096 to 262,144, the server's own health and exact command, the sourced VRAM line, start and stop.
- [[Pages/Chat|Chat]]: `/chat` - sessions, streaming, the 256k request rule, the tool switch and the visible tool steps.
- [[Pages/Code|Code]]: `/code` - local tree, file view, save, guarded edits.
- [[Pages/Memory|Memory]]: `/memory` - the live store (223 records, 41 graph nodes, 36 edges), a typed-confirmation delete, and no invented rows.
- [[Pages/Eval|Eval]]: `/eval` - one form with a GGUF or PyTorch transport, preview, jobs, stop and score rows; the fixed runner is built, EvalScope still open.
- [[Pages/Settings|Settings]]: `/settings` - folders, theme, process registry, legacy count.

## The state today

- The new pages are live from `E:\BubbaAIv2`. `/api/health` answers; all eight daily pages and `/setup` return 200. The first visit opens `/setup` until the setup flag is written.
- The pages call `/api/v2` (103 method routes on 2026-12-12; 203 method routes in total). The old `/api` remains for the carried tests.
- The earlier Chat/Eval/site-rebuild group was **90 passed, 4 skipped**. After the latest fixes, the Chat/site-rebuild pair is **96 passed, 1 skipped** (67 site-rebuild, 29 stop/tool); the only defect skip is D17. The whole site test directory was **733 passed, 11 skipped, 1 failed** before these fixes and was not rerun; its one failure is the path guard on four scripts from another owner (two tracked, two untracked). [[Path Guard Known Issues]] has the guard state.
- Feature parity is **17 built, 21 partial, 12 open, 1 dropped**. Chat tools are built (feature 51), and the train export row is now partial with a real job. The rest is not a finished parity pass.
- D05, D12, D18 and D29 have passing tests. D05, D18 and D29 are this pass's fixes; D12 is a regression guard on a cleanup that existed at HEAD. D08 is partial on the eval consumer and D17 has no dashboard worker; both belong to the eval workstream and were left there. D10 is closed by the real serve test; D11 checks the serving config; D24 is closed by a real eval result row; D34 is closed by the eval-stop ownership test. The rest of the 38 have a passing test or a stated reason.
- The model is in the new home's root: `F:/bubba-models/lfm3`, a junction to `F:/bubba-cache/lfm3`. Serve answered through llama.cpp on 2026-12-12; Chat answers through that server (the base; no adapter is loaded) and now runs the tool loop.
- The memory store is present at `E:\BubbaAIv2\store\memory.sqlite3`; `/memory/status` reports `available:true` and 223 memory records after the browser turns (222 at the proof start) on 2026-12-12. Chat sends `memory:true` when the store and serving's own probe both agree; the switch is on and each used record is listed under the answer with its id, project, day, first line, score, matched words and live-check state. A check that did not run says not re-checked; an attempted check that failed says when it ran and why it did not verify; no records says whether the answer came from weights or refused.

## Notes

- [[Card Fit and Quant Chooser 2026-12-13]]: the measured fit rule, the five file sizes and the rejected small-card choices.
- [[90 Log/2026-12-13 Serve and Dataset Proof]]: the chosen-quant serve run and the two dataset paths.
- [[Dataset Checks 2026-12-13]]: the Hub and folder paths, their space and format gates, and the live runs.
- [[Pages and API]]: every page and the API groups.
- [[Running the Site]]: start, port, console and state.
- [[Site Rebuild Plan]]: the build order and what the pass did.
- [[Site Rebuild Results 2026-12-12]]: boot evidence, the 38-defect table, break results and open work.
- [[Parity 2026-12-12]]: all 51 features with the honest status.
- [[Page Audit 2026-12-12]]: every file created, edited or deleted in this pass.
- [[Path Guard Known Issues]]: the seven fixed files and the green final guard.

The old site contract in `TrainWebsite/CONTRACT.md` still describes old exports. The new interface is the contract in `E:\BubbaAI\reports\website_api_2026-12-12.md`; do not treat the old internal contract as the new design.
