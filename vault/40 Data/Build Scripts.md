---
title: Build Scripts
tags: [data, scripts, build]
status: planned
updated: 2026-12-12
path: scripts
---

Five scripts turn the mix contract into shards, and each one writes a manifest so the next step can check what it got instead of guessing.

## The order

| Step | Script | What it does | Writes |
|---|---|---|---|
| 1 | `scripts/build_mix_v2.py` | Renders every slice into area shards | `E:/Datasets/bubba-mix-v2/shards/area-*.parquet` and a manifest |
| 2 | `scripts/build_mix_sample.py` | Builds a small sample for a smoke run | A sample folder with the same shape |
| 3 | `scripts/measure_mix.py` | Counts tokens per area and compares with the contract | A measurement report |
| 4 | `scripts/prepare_smoke_data.py` | Tokenises a small slice for the trainer | A token cache under `token_cache_root` |
| 5 | `scripts/run_evaluation.py` | Scores a checkpoint with the eval harness | An eval report |

## The extras the builder imports

- `scripts/tool_rows.py`: renders tool-call rows with the schema in the prompt.
- `scripts/_bootstrap.py`: puts the repo root first on `sys.path` for every script.
- `scripts/retire_embedder_shard.py`: retires an old vector shard. Not part of the mix; it is here because the memory tests run its dry run.

## The paths

All large paths come from `configs/paths.json`:

- `datasets_root` is `E:/Datasets`.
- `token_cache_root` is `F:/bubba-cache/tokenized`.
- `gguf_root` is `F:/bubba-cache/gguf`.

A relative path is read from the project folder. A script never writes to `C:`.

## How to run a build

```powershell
.\.venv\Scripts\python.exe scripts\build_mix_v2.py --config configs\mix-v2.json
.\.venv\Scripts\python.exe scripts\measure_mix.py --config configs\mix-v2.json
```

Not run in this pass. The commands are the script interfaces; a real build needs the source folders on `E:` and takes about 1 to 2 days, an estimate from the plan.

## Known gaps

- `build_mix_v2.py` imports `tool_rows` by module name, so it must be run from the `scripts/` folder or with `scripts/` on the path. The file now exists in the new home.
- The mix has not been re-rendered for LFM3's tokenizer. Phase 4 is the gate.
