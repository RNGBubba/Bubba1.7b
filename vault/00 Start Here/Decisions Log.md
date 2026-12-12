---
title: Decisions Log
tags: [start, decisions]
status: done
updated: 2026-12-12
path: README.md
---

One row per decision, with the date, the choice and the reason. A decision that changes gets a new row, not an edit.

| # | Date | Choice | Reason |
|---|---|---|---|
| D1 | 2026-12-12 | The new home is `E:\BubbaAIv2`. | It is the registered project path. The name is stable and the drive has room. |
| D2 | 2026-12-12 | The old folder `E:\BubbaAI` stays untouched. | It is the fallback. Nothing in this pass reads its state or writes to it. |
| D3 | 2026-12-12 | Only files with a written reason move. Unclear files stay behind. | A copy "because it is there" carries an old assumption into the new build. |
| D4 | 2026-12-12 | `bubba/config.py` keeps only `ProjectPaths`. | The old model geometry is dead in the new build. Keeping it would invite old-base code back. |
| D5 | 2026-12-12 | The vault starts empty. Only one dated log note mentions the old folder. | Old notes describe a system that will not exist. Fresh notes match the new code. |
| D6 | 2026-12-12 | Git is local only. No GitHub repo yet. | A public repo needs mrbubba's yes. |
| D7 | 2026-12-12 | No licence file yet. | The licence choice needs mrbubba's yes. The base's own licence has a revenue cap and is not open source. |
| D8 | 2026-12-12 | The environment is Python 3.15.2, and `.python-version` says 3.15. | That is the measured interpreter that imported the code and ran the kept suite. |
| D9 | 2026-12-12 | Old-base tests and modules stay behind. | They import `bubba.modeling`, the old custom decoder, which the LFM3 build does not use. |
| D10 | 2026-12-12 | Config paths point at `E:/Datasets`, `F:/Snapshots` and `F:/bubba-cache`. | These are the existing big folders. Only `E:` and `F:` are writable. |
| D11 | 2026-12-12 | The memory vault mirror is excluded from git, the hand-written vault is tracked. | The mirror is machine-written and private. The notes are the public explanation. |
| D12 | 2026-12-12 | The site stays at folder name `TrainWebsite`. | The paths, tests and start scripts use that name. Renaming it is a separate decision. |
| D13 | 2026-12-12 | The project brief `bubba-ai-the-end-goal-and-the-plan-to-it.md` stays on disk but out of git. | It holds private instructions and machine details. The vault cites it as a source; it must not reach a public repo. |
| D14 | 2026-12-12 | The public repo is `RNGBubba/Bubba-1.7B`, and a push there is allowed. | mrbubba created it and asked for the work to go there. No other remote is used. |
| D15 | 2026-12-12 | The push stops until the home-folder path in two committed proof files is resolved. | The plan forbids absolute paths that name the account in a public repo. Rewriting history is mrbubba's call. |
| D16 | 2026-12-12 | The code is MIT licensed; the weights are not covered and follow the base licence. | MIT fits a small open project. Apache-2.0 is a one-line change if the patent grant is wanted. |
| D17 | 2026-12-12 | The local history is rewritten to strip the home path and drop the screenshots, and local `main` is force-pushed once to `RNGBubba/Bubba-1.7B`. | Nothing was public yet, so the rewrite is safe. The remote held only GitHub's one-line README. |
| D18 | 2026-12-12 | The public tree may name the drives and the card. It never names the account, the home folder, a token or a permission note. | The plan's README rules ask for the drives and the card; the private list names the account paths, not the hardware. |

## How to add a decision

Use [[Decision Template]], give it the next number, and add one row here. The reason must say why, not what.
