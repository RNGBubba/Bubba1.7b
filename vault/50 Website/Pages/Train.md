---
title: Train
tags: [website, page, train]
status: partial
updated: 2026-12-13
path: TrainWebsite/web/site/site.js
route: /train
api: /api/v2
---

# Train

Train is the data and run workbench. It is live at `/train`.

## What the page shows

- Five tabs: New run, Models, Datasets, Runs and Snapshots.
- The New run form: model, dataset, context 4,096 to 32,768 (default 8,192), batch, gradient accumulation, max steps and learning rate.
- The warning above 8,192 tokens. The warning is shown; the value is not blocked up to 32,768.
- The free-space fact names the drive of the run root (`free_drive`), not a hard-coded `E:`. A run root on `F:` says `Free on F:`.
- Dataset import by reference or managed copy, preview with format detection, and guarded delete.
- Run records only. A folder without a job record is not a run; legacy folders are counted and hidden.
- Stop, guarded delete, metrics and log readers.
- Resume from a complete checkpoint. The run detail lists the checkpoints with their steps and starts a new run with `RunConfig.resume_from` set; it shows the checkpoint and the step the new run starts at. It never edits the old run.
- Recovery on every page load or refresh: `POST /api/v2/train/recover` runs `trainer/recover.py` for each train run whose `status.json` still says active. That includes a run the startup supervisor already closed as failed; the route puts the trainer's reason, step and last good checkpoint back on the job, and the job becomes `interrupted`, not `failed`. A run whose recorded pid is alive is never marked dead. The page renders before the route runs, so a slow subprocess cannot block it. The four states and the page action are in [[Recovery States]].
- A second run is refused only by a live run: its `run.lock` is held, its heartbeat is no more than 30 s old, and its owner pid is still the trainer for that run. A dead pid, a reused pid, a stale heartbeat, a free lock or a finished run does not block. A refusal names the run and its start time. The browser proof is in [[Second Run Guard 2026-12-12]].
- The merge policy `finished_only`.
- Export is only for a finished run. The run record carries `export` advice: the page says export waits for a live run, says a stopped, interrupted or failed run has no export at step N, and shows an existing merged or GGUF path. A finished run with a failed export offers Export again. The route keeps `409` and returns `error.reason` (`run_not_finished`, `run_stopped`, `run_interrupted` or `run_failed`).
- If the model weight file is removed during a run, the trainer checks the path before each step and stops with `failed`, a plain message naming the file and step, and a failed metrics row. The job's terminal reason uses that message. The site's job card keeps the last complete checkpoint and offers Resume. The real mid-run path removal ran on 2026-12-12; see [[Break Pass 2026-12-12]]. Windows blocks a literal rename of the open memory-mapped file, so that proof removed and restored the model folder's hard link; the trainer saw the exact path disappear, and the same inode and bytes came back. The literal move remains **open**; the trainer behavior and restore are proven.
- **Check plan**, before Start: the page posts the form to `POST /api/v2/train/preflight`. The route runs the trainer's own `preflight_report.py` and returns `preflight.plan_line`; the page shows the steps, tokens, hours and disk in plain words. Start runs the same check when the form has no current plan; it never starts on the first click. A form change clears the plan. A refusal or `No measured rate yet` blocks the start and shows the trainer's own text unchanged; the page invents no number.

## Calls

`GET /api/v2/train/defaults`, `/train/runs`, `/train/runs/{id}/checkpoints`, `/models`, `/datasets`, `/snapshots`; `POST /api/v2/train/runs` (with optional `resume_from`), `/train/preflight`, `/train/recover`, `/train/runs/{id}/export`, `/train/snapshots/{id}/rollback`, `/datasets/import`, `/datasets/preview`; `DELETE /datasets/{id}`, `/train/runs/{id}` and `/train/snapshots/{id}`. The export route starts a real `export` job with `trainer/export.py`; it returns `202` and the job record.

## Tested and seen

- `/train` returns 200 and renders the form in the browser.
- With no model and no dataset the selects and Start are disabled, and the page names the missing part. After the base and the datasets were added, both lists are no longer empty.
- Typing 8,193 shows the warning; the value is not blocked up to 32,768.
- The second-run guard is `tests/test_train_guard.py`: **8 passed** on 2026-12-12; fail-first was **5 failed, 2 passed** at `bbd4731`, and the later cross-root test covers a second run root. The browser refused a real fake live run and passed the next run after it died. The full site-rebuild file is **90 passed, 1 skipped** on 2026-12-12 after the merged-chain fixes; the skip is D17 (no dashboard worker). The new break tests cover the stand-in kill with a kept checkpoint and step reason, the trainer failure reason reaching the job, the broken-dataset file and JSON line, the `BUBBA_RUNS` proof root, the run-drive free-space label, the trainer's `stop_if_base_missing` status, and the missing shard path. The break pass note is [[Break Pass 2026-12-12]]. D05 (context trim), D12 (temporary export-file cleanup), D18 (the export route records a job from a finished run; its test mocks the process start) and D29 (missing quantizer falls back to BF16 with a warning) now have passing tests. It covers the form shape, the 256k request boundary, import/copy, guarded delete, resume, recover, preflight plan/refusal and the error shape. The export tests cover every live state plus stopped, interrupted and failed, a checkpoint-only step, a failed-export retry, merged and GGUF paths and the page binding; D18 still covers a finished run that exports.
- `test_train_preflight_returns_the_trainers_plan_line` mocks the subprocess and asserts the `preflight_report.py` command, the temp config and the returned line. The real script was run by hand for the measured line. The browser showed `About 0.04 h: 40 steps, 0.2M tokens (19.39 passes over the mix); a checkpoint every 50 steps (1 made, 1 kept, 0.20 GB on disk); 1555.1 GB free; mix count used: 8,448 tokens.` Screenshot: `proofs/train-preflight-start-check-20261212c.png`. A refusal is returned unchanged and tested too.
- A 2-step run through this page finished on 2026-12-12; the run record and its files are the proof. No training run was started by this notes pass. mrbubba starts every real run.
- `test_train_resume_passes_the_checkpoint_and_step_through_train_create` creates a complete `step_0000007` checkpoint, posts it through `/train/runs`, and reads the run's `config.json`: `resume_from` is the resolved path and `resume_step` is 7. A checkpoint outside `runs/` is refused with `400 resume_outside_runs`.
- `test_recover_marks_a_dead_run_interrupted_with_its_last_checkpoint_and_never_a_live_one` runs the real script twice. The dead run (pid 999999) becomes `interrupted` with step 25's checkpoint in its message and config. The live run (this test process's pid) stays `running` and the script exits 1 with `alive` in its output.
- `test_the_page_recover_route_marks_an_already_closed_job_interrupted` starts from a job the supervisor already closed while its `status.json` says running at step 31, with a complete step-25 checkpoint. `POST /train/recover` returns the run as dead, the job becomes `interrupted`, and it keeps the reason `the process is gone at step 31` and the step-25 checkpoint. The page renders first, then sends the request; the stall is not left for a person to notice.

Back to [[50 Website]].

## Open

- The export button starts a job only for a finished run. The page shows the blocking state and step for every other state, and the path of an existing export. It does not show live export progress. The Snapshots page calls the app's real rollback and delete paths. Roll back names the snapshot, model and source run, and says later runs stay on disk but stop being the current lineage. Delete removes one snapshot folder and refuses the current lineage's base, naming the dependent run ([[Site Rebuild Results 2026-12-12]]).
- D08's eval consumer and D17's dashboard are other workstreams; they are not built here.
- A resume is a new run with a new id; the old run's job record is never reopened. The page does not offer resume while the run is live; stop it first.
- The doctor job and the trainer-workstream seam are not built here.
- The model list has the base (Bubba1.7b) from `F:/bubba-models/lfm3` (the folder keeps its `lfm3` name); `/api/v2/health` reported 5 datasets on 2026-12-12, so the form has data to choose. The no-model/no-dataset state is not the current state.
