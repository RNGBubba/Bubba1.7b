---
title: 2026-12-12 Continued Training
tags: [trainer, continuation, merge, rollback, recover]
status: done
updated: 2026-12-12
path: TrainWebsite/trainer/continuation.py
---

# Continued Training, 2026-12-12

mrbubba asked for a merged checkpoint to be loadable and trainable again, so learning is never thrown away. Chat 3 held the card for its break pass, so this piece is the code and the CPU proofs; the card proof is named at the end and still waits.

## 1. `recover.py`: the state is `interrupted`

`recover.py` writes `status.state = "interrupted"` when the recorded pid is gone. The tests already expected it, and it is the honest value:

- The process never reached a verdict, so `failed` would report an error that did not happen.
- `interrupted` is one of the states the resume path and the page accept (`stopped`, `failed`, `interrupted`, `finished`), so the checkpoint is offered, not hidden.
- `inspect` returns `needs_recovery: true` for it and `--write` puts the checkpoint in `config.json`.

The two recovery tests now pass. No site file was edited for the recover choice; the continuation path does change `TrainWebsite/app/jobs.py` and `TrainWebsite/app/snapshots.py` (section 4). The site's recovery scan and two site tests still expect `failed`; that is a site-owner handoff, named in Open.

## 2. The continuation record

`trainer/continuation.py` reads the model folder's `lineage.json`:

| Field | Meaning |
|---|---|
| `continued_from` | The run whose merged checkpoint produced the starting weights. |
| `merged_from` | The same run id when the starting weights are a merge. |
| `continued_from_merged` | True when the chain contains a merge. |
| `base_step` / `base_tokens` | The step and token counts the starting weights already carry. |
| `rolled_back_to` | The snapshot the weights were restored from, when they were. |

`continuation.apply` writes `continued_from`, `base_step` and `base_tokens` (and `continued_from_merged` when true) into the run's `config.json` only when the site did not already set them; a site value wins. The trainer logs the merged checkpoint and records all the fields above, including `merged_from` and `rolled_back_to`, in `result.json` through `RunResult`.

A merge writes `merged: true`, `run_id` and `continued_from` (the previous merge) into `lineage.json`. Snapshot manifests carry `run_id`, `continued_from`, `merged` and `steps_total`.

## 3. The loader and the base hash

A merged folder is a full export, not an adapter. The existing load (`AutoModelForCausalLM`, 4-bit, `trust_remote_code`) and a fresh LoRA work unchanged; `require_verified_export` checks the merged `manifest.json`.

A merge writes `manifest.json` even when the base has no `bubba_export.json` (the real LFM3 folder); the minimal manifest names the merged weight hash. A CLI merge is read from `export.json`, so it is also recognized as a continuation.

The preflight's trust gate compares the weight hash with `models.d/<id>.json`, which still names the vendor weights after a merge. It now accepts the folder's `manifest.json` when that manifest names the current weight hash and the old record is stale (`record_stale: true`). When the record is stale too, a manifest whose hash does not match the weights refuses. A rollback to a merged snapshot carries that snapshot's own manifest, so it passes too.

## 4. Config, site and rollback

- `jobs._prepare_snapshot` adds `continued_from` and `continued_from_merged` from the model lineage to the run config.
- `snapshots.promote` records `merged`, `continued_from`, `base_step`, `base_tokens` and `weights_manifest`.
- `snapshots.rollback` restores the snapshot's lineage instead of writing `run_id: None`, so a rollback to a merged checkpoint is still a continuation; `rolled_back_to` names the snapshot.
- `trainer/rollback.py` adds the continuation facts to its evidence beside the base hash before and after.

## 5. Tests and what waits for the card

CPU tests, 2026-12-12:

- 7 continuation tests: facts, config write, fresh base, site value wins, run-result fields, a CLI `export.json`-only merge with no `bubba_export.json`, manifest trust accept and refuse.
- 43 passed in the root overnight/night/continuation group.
- 22 passed, 2 skipped in `TrainWebsite/tests/test_snapshots.py`, including a merged run config, the promotion chain and a rollback that keeps the merged run id.
- 32 passed in merge safety, model notes and the merge loop.
- No GPU run and no real merge were made in this piece.

Only the card can prove:

1. Loading a merged 4-bit folder and training a few steps from it.
2. The full site chain: merge -> a run from the merged folder -> a second merge.
3. A real rollback to a merged snapshot, then a resumed run.

## Open

- The site owner must include `interrupted` in the startup/train recovery scan and update the two site tests that still expect `failed`; the page already accepts `interrupted`.
- The 0.03-of-a-pass question stays with mrbubba.
- The card proof above.
