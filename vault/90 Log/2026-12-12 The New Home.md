---
title: 2026-12-12 The New Home
tags: [log, move, phase0]
status: done
updated: 2026-12-12
path: INVENTORY.md
---

This pass created the new home at `E:\BubbaAIv2`, moved 236 files with a written reason, wrote the vault and the README, started local git, and ran the kept suite to a clean pass.

## What the old folder was

`E:\BubbaAI` holds the old build: a custom 1.785B hybrid decoder with a sidecar bus, its 88 GB of runs and exports, its audit screenshots, its reports and its vault. It produced real work and real numbers.

We left it because the base changed. LFM3-1.7B is a stock Hugging Face model with 24 layers, 13 of them convolution, and the old decoder's code, configs and tests cannot describe it. Keeping both in one folder would have meant two models, two name tables and two sets of paths in every file. The old folder stays exactly as it is, untouched, as the fallback.

## What changed in this pass

| Item | Count | Kind |
|---|---:|---|
| Files copied | 236 | Measured |
| Files in the old tree, outside the big stores | 5,713 | Measured |
| Test functions removed as old-base | 9 | Recorded in `INVENTORY.md` |
| Test files removed as old-base | 2 | `test_v2_model.py`, `test_hf_datasets.py` |
| First test run | 37 failed, 989 passed, 9 skipped | Measured |
| Final test run | 1000 passed, 12 skipped, 0 failed | Measured |
| Vault notes written | 46 | Measured, `vault/**/*.md` |
| Git commits | 1 | The first commit, local only |

## The order of work

1. Found the new folder. It held only the plan document and `.freebuff`.
2. Walked the old folder and wrote the rules: what comes, what stays, what is unclear.
3. Copied the 236 files, keeping their structure.
4. Cuts: `bubba/config.py` keeps only `ProjectPaths`; `bubba/modeling` keeps two pure tables and a package marker; old geometry, names and exports stayed.
5. Wrote `configs/paths.json` for the new home and made the first model root absolute.
6. Added `pyproject.toml`, `.gitignore`, `.env.example`, `.editorconfig`, `.python-version` and a measured `requirements.lock`.
7. Ran the kept suite. It failed 37 times, all for old-base reasons. Fixed the paths, copied the three scripts the kept code needs, and removed nine functions and two files that test removed code.
8. Ran it again: 1000 passed, 12 skipped.
9. Wrote the vault: 9 folders, each with an index, and real notes for the code that exists.
10. Wrote the README.
11. Started git locally (no remote), made the first commit, cloned it to a temp folder and checked the clone.

## What broke, and what was done

- The first run failed 37 tests. Each cause is listed in [[Test Run 2026-12-12]].
- `bubba/cli.py` was left behind by mistake, and the memory console script needs it. It came over.
- The cognitive router needs `bubba/modeling/router.py`, a pure-Python table. It came over.
- Three old scripts were imported by kept code. They came over.
- A relative first model root broke a paths test. The root is now absolute.
- The memory vault mirror writes its own folders into `vault/`. They are git-ignored; the design issue is listed in [[Store Layout and Honesty]].

## What is open

- The GitHub repository and the licence need mrbubba's yes. No remote exists.
- LFM3 has not been downloaded, trained or served.
- The convolution adapter, the frozen-base hash check and per-type learning rates are not built.
- The site rebuild has not started.
- The memory store is empty; the real embedder is not installed.
- `INVENTORY.md` says 36 rule groups; the exact per-file reasons are in `inventory.json`.
