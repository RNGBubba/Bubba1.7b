---
title: 2026-12-12 Continued Training
tags: [trainer, continuation, merge, rollback, recover]
status: done
updated: 2026-12-12
path: TrainWebsite/trainer/continuation.py
---

# Continued Training, 2026-12-12

mrbubba asked for a merged checkpoint to be loadable and trainable again, so learning is never thrown away. This piece was first the code and CPU proofs, with the card proof waiting behind Chat 3. The card freed on 2026-12-12, and all three proofs now pass; section 5 has the measured result.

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

## 5. Tests and the card proof

CPU tests, 2026-12-12:

- 7 continuation tests: facts, config write, fresh base, site value wins, run-result fields, a CLI `export.json`-only merge with no `bubba_export.json`, manifest trust accept and refuse.
- 43 passed in the root overnight/night/continuation group.
- 22 passed, 2 skipped in `TrainWebsite/tests/test_snapshots.py`, including a merged run config, the promotion chain and a rollback that keeps the merged run id.
- 32 passed in merge safety, model notes and the merge loop.
- The CPU tests made no GPU run and no real merge in that piece; the card proof below did both.

The card proof ran on 2026-12-12 on an isolated copy.

| Proof | Result | Record |
| --- | --- | --- |
| 1. Merged 4-bit load | Run `proof-run1-154939` merged, then `proof-run2-154939` loaded the merged folder in 4-bit and finished 2 steps. `continued_from` and `merged_from` name `proof-run1-154939`; peak VRAM 2.354 GiB. | `report.json` `proof_1`; train.log says `4-bit True` |
| 2. Full site chain | Merge 1 -> run 2 -> merge 2. The second lineage has `continued_from: proof-run1-154939`, 4 steps and 168 tokens total. | `report.json` `proof_2`; `merge.log` says sidecars closed as exported |
| 3. Rollback and resume | Snapshot `lfm3-20261212-215608` was taken after merge 2. Run 3 and merge 3 moved the weights, then rollback restored run 2. Run 4 finished from it with `continued_from: proof-run2-154939` and `rolled_back_to` naming the snapshot. | `report.json` `proof_3` |

Each run finished; no run was left going. The four base-hash lines in the train logs all say `(unchanged)`: `20c3da40...` before merge 1, `084b4958...` before merge 2, and `15b0e12a...` before and after merge 3/rollback. Total proof time **792.8 s**. The card ended with **0 active jobs**, **no card holder**, **port 8090 free** and **519 MiB** used on the GPU.

The proof exposed five real gaps, now fixed:

- `site_store.write_json` used a direct `os.replace`. On Windows a reader could hold `job.json`, the watch thread died with `WinError 5`, and the job record stopped updating. It now uses the existing `atomicio` retry and read retry; the watch thread also logs a save failure and retries instead of exiting.
- `export.py` refused a run outside `TrainWebsite/runs`. It now reads `BUBBA_RUNS`, and `snapshots.merge_and_promote` passes the active run root to the merge process.
- `export.py` wrote a Bubba `auto_map` and copied only Bubba code. It now copies the base's own `*.py` files and restores the base's own `auto_map`; a merged LFM3 folder keeps `configuration_lfm3.py` and `modeling_lfm3.py`. The sidecar check now passes a model with no bus when no sidecar is expected.
- A run trusted by record, not by a manifest, could train but its merge refused the same base. The merge now uses the run's `TRAINWEBSITE_ALLOW_UNVERIFIED` opt-in.

Tests after the fixes: `TrainWebsite/tests/test_site_rebuild.py` **90 passed, 1 skipped**; the touched group (site rebuild, atomic write, snapshots, merge, export) **149 passed, 3 skipped**.

## Site handoff (cross-owner, 2026-12-12)

This was a **cross-owner change, made on the review coordinator's instruction**. The site's recovery vocabulary was the only site change: the startup/train scan now accepts `interrupted` and treats it as resumable, matching `trainer/recover.py`.

- Files: `TrainWebsite/app/site_store.py` (`STATES`, `TERMINAL`), `TrainWebsite/app/site_jobs.py` (`_finish`, `record_recovery`, `recover`), `TrainWebsite/app/site_api.py` (`train_recover` scan, state filter, delete), `TrainWebsite/app/config.py` (shared terminal set), `TrainWebsite/web/site/site.js` (state class, recovery text, Stop/Delete arrays) and the recovery tests in `TrainWebsite/tests/test_site_rebuild.py`.
- `interrupted` is terminal and resumable. A stale pid is still `failed` (D07); a killed stand-in still fails because it never wrote `interrupted`.
- No other site behavior changed.
- Tests: **75 passed, 1 skipped** in `TrainWebsite/tests/test_site_rebuild.py`; **2 passed** in the root recover tests; **13 passed** in `test_jobs_app.py` (2026-12-12).
- The shared definition is [[Recovery States]].

## Open

- The 0.03-of-a-pass question is **settled**: section 14 of `plans/bubba-mix-v2.md` locks the mix. Per the coordinator's instruction, there is no more data work; the mix runs as it stands and is revisited only if the pilot is flat. The night plan and the run length do not change.
- The card proof is **done**: all three proofs passed on 2026-12-12 in 792.8 s. The report is `E:/BubbaAIv2-proof/continued-card-20261212/report.json`; no run or model server is left. The site's own snapshot rollback and delete routes now call the app paths used by the proof; the page names the source run and the dependent run. The route tests are in `TrainWebsite/tests/test_site_rebuild.py`, with a browser page test in `tests/test_snapshot_page.py`.
