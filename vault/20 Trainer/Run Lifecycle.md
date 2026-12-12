---
title: Run Lifecycle
tags: [trainer, runs, lifecycle]
status: in progress
updated: 2026-12-12
path: TrainWebsite/app/jobs.py
---

A run moves through a fixed set of states, and every state has a reason written into the run folder so a crash can be told apart from a stop.

## States

| State | Meaning |
|---|---|
| `queued` | Accepted, not started. |
| `starting` | Copying the snapshot, loading the tokenizer or the weights, preparing adapters. |
| `running` | Steps are being written. |
| `stopping` | A stop was asked for; the current step finishes. |
| `stopped` | Stopped by a person, with the reason. |
| `interrupted` | The process is gone and `recover.py` wrote this state. It is resumable, not a failure. |
| `completed` | The step budget finished. A merge follows. |
| `failed` | Something broke. The reason is in `status.json` and `train.log`. |

The four recovery states and the page's action are in [[Recovery States]].

Download jobs have their own set: `queued`, `starting`, `running`, `cancelling`, `cancelled`, `completed`, `failed`.

## The folder

```
TrainWebsite/runs/<run_id>/
  config.json        the RunConfig the run started with
  status.json        state, message, pid, updated_at, launch stages
  metrics.jsonl      one JSON object per line
  result.json        the one file the site reads when the process ends
  train.log          trainer stdout and stderr
  checkpoints/step_000100/{adapter.safetensors,optimizer.pt,state.json}
  STOP               present while a stop is pending
```

## Before the first step

The site copies the model folder into `<snapshots_root>/<folder>-<timestamp>/` and writes `snapshot.json` there. It checks free space first. If the copy fails, the run is `failed` with the reason and no trainer starts. The run config then carries `snapshot_id`, `base_tokens` and `base_step`.

Measured on the old build: that copy was 13.8 GB of weights, and the run page showed the copy bytes while it ran. The new base is about 3.4 GB in bf16, an estimate, not measured here.

## The result file

`result.json` is written once, at the end of every run, by `runresult.py`. It carries a `schema` of `bubba.trainer.result/1`, the `status` (`completed`, `failed` or `stopped`), `steps_done`, `total_steps`, `loss_first`, `loss_last`, `tokens_per_second` (steps 2 to N, so the first step's data wait is not counted), `peak_vram_gib`, `adapter_path`, `base_hash`, `learning_rates`, the layer types and adapter counts, `started_at`, `ended_at`, and `error` plus a `log_tail` when the run failed.

A run that never reached the loop still leaves the file: the preflight checks (base geometry, base hash, dataset folder) fail before the loop starts, and the top of `main` records that failure before it returns. A process killed outright cannot write it; the site reads a missing `result.json` as a crash, not as a clean finish.

## After a completed run

The trainer's exit is followed by a merge into `exports/<folder>`. The old folder is renamed aside, the new one renamed in, and the old one removed. `lineage.json` records model, base, run id, date, step and token totals. A failed merge leaves the run `completed` with `merge.state = failed` and its reason; the current weights do not change.

## After a crash

The site reads the lock and the heartbeat, not a guess. A train run whose process is gone and whose `status.json` says `interrupted` becomes `interrupted` in the job record; it is resumable. The four states and the page action are in [[Recovery States]]. [[Pages and API]] says which routes show it.

## Rollback

`POST /api/snapshots/{id}/rollback` first takes a new snapshot of the current weights, then copies the chosen snapshot back and writes its lineage. Delete removes one snapshot folder. Both refuse while a snapshot, merge or rollback is running.
