---
title: The Move
tags: [operations, move, inventory]
status: done
updated: 2026-12-12
path: INVENTORY.md
---

The move copied 237 files from `E:\BubbaAI` into `E:\BubbaAIv2`, each with one written reason, and left everything else behind.

## The counts

| Item | Count | Kind |
|---|---:|---|
| Files copied | 237 | Measured, `inventory.json` |
| Files in the old tree, outside the big stores | 5,713 | Measured 2026-12-12 |
| Rule groups with a reason | 37 | Measured |
| Files later removed | 2 files, 8 functions, 1 case | See below |

The old tree is 88 GB, most of it `TrainWebsite/runs`, exports and the audit screenshots. The 5,713 count excludes `.git`, `.venv`, caches, runs, exports, audit, reports, store, data, checkpoints, vault and inbox. It is a count of source-shaped files, not of every file on disk.

## What came over

- `bubba/cognition`: memory, graph, J-Space, router, workspace, compression, GNN, runtime.
- `bubba/serving`: the wrapper server, backend, KV support, streaming, prompts, names.
- `bubba/tokenizer`, `bubba/tool_calls`, `bubba/util`, `bubba/log`, `bubba/budgets`, `bubba/minhash`, `bubba/cli`.
- `bubba/data_pipeline`, `bubba/evaluation`, `bubba/training/data.py`.
- `bubba/modeling/families.py` and `router.py`, plus a package marker. The rest of `bubba/modeling` stayed.
- `TrainWebsite/app`, `common`, `trainer`, `web`, `tests`, `console.py`, `CONTRACT.md`, `requirements.txt`, `setup.ps1`, `start.ps1`.
- The kept library tests, the configs the site and the mix read, the mix and ops scripts, and one plan file.

## What stayed, and why

- **The old decoder** (`bubba/modeling` except two pure-Python tables): LFM3 is loaded from Hugging Face.
- **Old model geometry and names** (`configs/core*.json`, `architecture*.json`, `model-names.json`): the new base has its own.
- **Weights, runs, exports, snapshots, store, vault, audit, reports, data, checkpoints, inbox, tools, caches**: artifacts, not source.
- **Old docs**: the vault is written fresh, because the old notes describe a system that will not exist.
- **Old-base tests**: they import the removed decoder.
- **`.github/workflows`**: a public repo is not approved.
- **`LICENSE`**: the choice is open.

The full list, with one line per group, is in `INVENTORY.md`. `inventory.json` has one entry per copied file.

## Added after the review

- `bubba/release_manifest.py`, pure Python: the merge path imports it to write `manifest.json`, and a missing module made the merge silently skip its manifest.
- `TrainWebsite/tests/test_export_geometry.py`: two tests that prove the GGUF geometry comes from the export's config and that a missing field is refused.
- `TrainWebsite/trainer/export.py`: the old core GGUF exporter now refuses a non-`bubba_core` model instead of writing a file that would drop LFM3's convolution weights; `_core_geometry` reads the folder's config, not the removed presets.

## Removed after the copy

The first test run showed old-base expectations in kept files. These were removed, not weakened:

- `TrainWebsite/tests/test_v2_model.py`, whole file: old v2 names and exports.
- `tests/test_hf_datasets.py`, whole file: it imports an old download script.
- Two name tests in `tests/test_serving.py`, three in `TrainWebsite/tests/test_serving_page.py`: they assert the old model-names table.
- One geometry test in `tests/test_graph_temporal.py`, one export-tokenizer test in `tests/test_memory_rows.py`, one old probe test in `tests/test_runtime_links.py`, one case in `tests/test_reaudit_fixes.py`.

## What was added

- `bubba/config.py` with `ProjectPaths` only: the old geometry was cut.
- `bubba/modeling/__init__.py`: a package marker so the two pure tables import.
- `configs/paths.json` for the new home.
- `pyproject.toml`, `.gitignore`, `.env.example`, `.editorconfig`, `.python-version`, `requirements.lock`.
- The vault, the README, `INVENTORY.md` and `inventory.json`.

## The gate

- The new folder imports cleanly: checked.
- The kept suite runs: [[Test Run 2026-12-12]].
- A fresh clone has what it needs: checked by a local clone in a temp folder.
- Every copied file has a reason: `inventory.json`, checked by a test in the next pass.
