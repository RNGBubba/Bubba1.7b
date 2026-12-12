---
title: Drives and Folders
tags: [operations, drives, paths]
status: done
updated: 2026-12-12
path: configs/paths.json
---

All work lives on `E:` and `F:`, and one file, `configs/paths.json`, says where each big folder is.

## Measured space, 2026-12-12

| Drive | Size | Used | Free | Use |
|---|---:|---:|---:|---|
| `E:` | 1.9 TB | 411 GB | 1.5 TB | Code, the new home, datasets |
| `F:` | 239 GB | 167 GB | 73 GB | Snapshots, GGUF, token cache |

Measured with `df -h` on the machine. Free space moves; check it before a copy.

## The configured folders

| Key | Path | Holds |
|---|---|---|
| `model_roots` | `E:/BubbaAIv2/TrainWebsite/exports`, `E:/BubbaAIv2/exports` | Model folders, searched in order |
| `datasets_root` | `E:/Datasets` | Dataset shards |
| `snapshots_root` | `F:/Snapshots` | Pre-run weight copies |
| `gguf_root` | `F:/bubba-cache/gguf` | GGUF files |
| `converter_path` | `F:/bubba-cache/py-gguf` | The llama.cpp converter's `gguf-py` |
| `token_cache_root` | `F:/bubba-cache/tokenized` | Packed token shards |
| `backup_root` | `E:/BubbaAIv2-backups` | The main backup and five rotating slots |
| `evalscope_root` | `F:/tools/evalscope` | The local EvalScope install |

A relative path is read from the project folder. The first model root is absolute on purpose, so a new model folder is made at the same place whatever folder you run from.

## What never goes on `C:`

- Weights, GGUF, datasets, token caches, snapshots, backups, logs.
- The project itself.
- The Hugging Face cache. Set `HF_HOME` to a folder on `E:` or `F:` before a download if the default would land on `C:`.

## The old folder

`E:\BubbaAI` stays exactly as it is, as the fallback. It is read-only for this build. Its 88 GB of site state, runs and exports are not needed and are not copied. [[The Move]] has the line-by-line reason list.

## The site's own folders

```
TrainWebsite/runs/       run folders
TrainWebsite/data/       datasets, jobs, chat, internals, serving.json
TrainWebsite/logs/       server logs
TrainWebsite/exports/    merged models made here
```

All are git-ignored. The site creates them at start when they are missing.
