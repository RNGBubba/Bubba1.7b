---
title: 2026-12-12 Trainer Long-Run Audit
tags: [trainer, audit, long-run, checkpoints, disk]
status: done
updated: 2026-12-12
path: TrainWebsite/trainer
---

# Trainer long-run audit, 2026-12-12

Read the plan's training sections, `TrainWebsite/CONTRACT.md`, and the real trainer path: page start, config, dataloader, checkpoint, stop, resume, merge, sidecar check, run record, logs and disk.

No model, no training and no card: the card is with Chat 5 for the live-store test, and Chat 3 is next. The backup is `E:/BubbaAIv2-backups/trainer-longrun-audit-20261212`.

## What breaks on an 8-hour run that a 2-step proof cannot show

| Step | Risk on a long run | Result |
| --- | --- | --- |
| Resume | The trainer consumed `start_step * grad_accum` batches through the prefetcher before step one. On a packed cache that is an index jump; on parquet it can re-encode for hours. | **Fixed** in `data.make_batches`/`packed_batches`: the reader skips by index. Parquet still has to read the rows because the shuffle depends on them; that cost is logged and remains a known slow resume, not a silent stall. |
| Stop | The stop branch saved a checkpoint without setting `config["_tokens_seen"]`, so a stop checkpoint could record the previous periodic save's token count (or 0). | **Fixed** in `train.py`: the stop branch writes the live token count before the checkpoint. |
| Dataloader | A worker exception killed the prefetch thread and the step loop waited for a batch that never came. | **Fixed** in `data.prefetched`: the worker returns the exception and the main loop raises it; a bad shard stops the run instead of hanging. |
| Dataloader | A one-shard token cache was treated as eval-only, so training waited forever. | **Fixed**: one shard now trains (and eval reads it too). |
| Checkpoints | Incomplete `step_*.broken-*` folders accumulated after crashes; only `.tmp-*` was cleaned. | **Fixed** in `clean_stale_temps`: broken folders are removed at start. |
| Run record | `RunResult` summed every step in `metrics.jsonl`. After a resume it counted the earlier segment's tokens again and reported the wrong sustained rate. | **Fixed**: `summarise_metrics(..., start_step)` counts only this segment; the result carries `start_step`. |
| Resume | A checkpoint at or past the new `max_steps` would make an empty loop and a final checkpoint at a lower step number. A changed `max_steps` also shifts the LR curve without a word. | **Fixed**: the trainer refuses `start_step >= total_steps`, and warns when the saved config's `max_steps` differs. |
| Disk | The preflight checked checkpoint bytes plus 0.5 GB on the run drive, but not the merged export, which is a second full copy of the weights. | **Fixed** in the trainer: `preflight.check_gate` reserves `weight_bytes(model_path)`, the plan carries `export_bytes`/`disk_total_bytes`, and the plan line says `plus 3.46 GB for the merged export`. |

## Handoffs to the site owner (site files were not edited)

1. **Pre-run snapshot.** `TrainWebsite/CONTRACT.md` says the console copies the model folder into `<snapshots_root>/` before every run. The current `site_jobs` train start does not. A night run from merged weights therefore has no rollback copy unless a person snapshots it. Either add the copy or change the contract/page to say no automatic snapshot exists.
2. **Cross-drive merge staging.** `snapshots.merge_and_promote` / `_swap_in` copies when the staging folder and the model target are on different drives, and leaves the staging copy behind. One 3.46 GB duplicate per merge on `E:`; the next merge can then need another 3.46 GB. Remove the staging tree after a successful promote, and check the export drive's free space as well as the run drive.
3. **Two-drive free check.** The trainer now reserves the merged export on the run drive, but the target model drive is separate. The current free space is **E: 1,436.14 GB** and **F: 36.15 GB**; the site should refuse a start when either drive cannot take its copy.
4. **Stop/export ownership.** The trainer now writes the stop checkpoint's token count. The site still owns the stop signal, merge start and the export/merge cleanup; the merge is not done by the trainer.
5. **Site start reserve.** `site_api.py` checks only 2 GB free before a start; the trainer now refuses when the 8 h plan needs about 4.65 GB (checkpoints plus merged export). The site's early check can pass and the trainer then refuses; use the trainer's plan line or raise the site reserve.
6. **Stale contract.** `TrainWebsite/CONTRACT.md` still lists three checkpoint files (`adapter.safetensors`, `optimizer.pt`, `state.json`), a `note` metrics type that `train.py` rejects, and a pre-run snapshot the current site does not take. The contract is historical; update it or label it so a reader does not trust it over the code.

## Accepted, not a night failure

- Parquet resume re-reads rows to rebuild the shuffle; a packed cache resume is now fast. This is correctness first, speed second.
- `metrics.jsonl` has no rotation; the 8 h file is about 2.4 MB. The trainer's `RunResult` reads it whole once at the end. The site's metrics reader already caps its tail and page (1 MB / 4 MB), so this is a trainer-only 32-day concern, not a site read of the whole file.
- `hash_folder` reads the base twice in total (before and after), not once per step; 3.457 GB per read is acceptable.
- A console Ctrl-C does not write a checkpoint; the page's Stop path does. Keep using the page Stop for an attended stop.

## Disk maths for one current night

Measured rate **1,036.5 tok/s**, seq 4096, batch 1, grad-accum 1; current mix **1.098B tokens**; checkpoint **197,934,842 bytes** (the current complete `step_000040` checkpoint).

| Item | Count | Bytes | GB |
| --- | ---: | ---: | ---: |
| Steps in 8 h | 7,287 | 29,847,552 tokens | 0.027 of the mix |
| Checkpoints made | 146 | 28,898,486,932 written over the night | 28.90 written |
| Checkpoints kept | 5 | 989,674,210 | 0.99 |
| Peak while writing | 6 | 1,187,609,052 | 1.19 |
| Files per checkpoint | 6 (`adapter.json`, `adapter.safetensors`, `optimizer.pt`, `scheduler.pt`, `rng.pt`, `state.json`) | — | — |
| Checkpoint files written / kept | 876 / 30 | — | — |
| `train.log` | 4 files (current + 3 × 10 MiB) | 41,943,040 cap | 0.04 |
| `metrics.jsonl` | 1 file, ~7,287 step rows | ~2.4 MB | 0.002 |
| `status.json`, `config.json`, `result.json`, owner, heartbeat, lock | 6 small files | < 1 MB | < 0.001 |
| Merged export | 11 files in the proof merged folder (1 weight + 10 small aux/scripts/records) | 3,457,635,448 | 3.46 |

Peak on the run drive `E:`: **1.19 GB checkpoints + 3.46 GB merge staging = 4.65 GB** (plus logs). Peak on the model drive `F:`: **3.46 GB incoming merged folder** while the old target is still present. If the staging and target are on the same drive, the peak is the same 4.65 GB, not twice. The current free space is **E: 1,436.14 GB** and **F: 36.15 GB**, so this night fits with wide margin.

If the contract's pre-run snapshot is used, add one **6.94 GB** full model-folder copy under `F:/Snapshots`; that copy is per run and is not pruned by this trainer. Five nightly snapshots alone would use about **34.71 GB** of F:'s **36.15 GB** free, leaving 1.44 GB: enough for the snapshot, not for the next 3.46 GB merge. The current site start does not make that copy (handoff 1).

## Checks

- `tests/test_trainer_longrun.py`: **4 passed**.
- `tests/test_night_plan.py`: **15 passed**.
- `tests/test_trainer_build.py`: **34 passed**.
- `tests/test_overnight.py`: **22 passed**.
- No card, no model, no training run. The card was not touched.

The changes are CPU-only and are committed locally; no push.
