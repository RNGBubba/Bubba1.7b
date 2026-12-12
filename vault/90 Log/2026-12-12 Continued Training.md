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

The two recovery tests now pass. No site file was edited for the recover choice in this piece; the continuation path does change `TrainWebsite/app/jobs.py` and `TrainWebsite/app/snapshots.py` (section 4). The site's recovery scan and two site tests now accept `interrupted`; that was a cross-owner change made on the review coordinator's instruction in the handoff pass. See [[Recovery States]] and Site handoff.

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

## Site handoff (cross-owner, 2026-12-12)

This was a **cross-owner change, made on the review coordinator's instruction**. The site's recovery vocabulary was the only site change: the startup/train scan now accepts `interrupted` and treats it as resumable, matching `trainer/recover.py`.

- Files: `TrainWebsite/app/site_store.py` (`STATES`, `TERMINAL`), `TrainWebsite/app/site_jobs.py` (`_finish`, `record_recovery`, `recover`), `TrainWebsite/app/site_api.py` (`train_recover` scan, state filter, delete), `TrainWebsite/app/config.py` (shared terminal set), `TrainWebsite/web/site/site.js` (state class, recovery text, Stop/Delete arrays) and the recovery tests in `TrainWebsite/tests/test_site_rebuild.py`.
- `interrupted` is terminal and resumable. A stale pid is still `failed` (D07); a killed stand-in still fails because it never wrote `interrupted`.
- No other site behavior changed.
- Tests: **75 passed, 1 skipped** in `TrainWebsite/tests/test_site_rebuild.py`; **2 passed** in the root recover tests; **13 passed** in `test_jobs_app.py` (2026-12-12).
- The shared definition is [[Recovery States]].

## Open

- The 0.03-of-a-pass question is **settled**: section 14 of `plans/bubba-mix-v2.md` locks the mix. Per the coordinator's instruction, there is no more data work; the mix runs as it stands and is revisited only if the pilot is flat. The night plan and the run length do not change.
- The card proof above is not run: Chat 3's `bubba.serving` held the card again at pid 8816 (port 8090, child `llama-server` pid 12880) on the last check. It freed briefly, but another serving started before the proofs began; no GPU work was stacked. `scripts/continued_card_proof.py` is ready to run the three proofs when the card is free.
