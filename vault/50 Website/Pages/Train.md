---
title: Train
tags: [website, page, train]
status: partial
updated: 2026-12-12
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
- Dataset import by reference or managed copy, preview with format detection, and guarded delete.
- Run records only. A folder without a job record is not a run; legacy folders are counted and hidden.
- Stop, guarded delete, metrics and log readers.
- Resume from a complete checkpoint. The run detail lists the checkpoints with their steps and starts a new run with `RunConfig.resume_from` set; it shows the checkpoint and the step the new run starts at. It never edits the old run.
- Recovery on every page load or refresh: `POST /api/v2/train/recover` runs `trainer/recover.py` for each train run whose `status.json` still says active. That includes a run the startup supervisor already closed as failed; the route puts the trainer's reason, step and last good checkpoint back on the job. A run whose recorded pid is alive is never marked dead. The page renders before the route runs, so a slow subprocess cannot block it.
- The merge policy `finished_only`.

## Calls

`GET /api/v2/train/defaults`, `/train/runs`, `/train/runs/{id}/checkpoints`, `/models`, `/datasets`, `/snapshots`; `POST /api/v2/train/runs` (with optional `resume_from`), `/train/recover`, `/datasets/import`, `/datasets/preview`; `DELETE /datasets/{id}` and `/train/runs/{id}`.

## Tested and seen

- `/train` returns 200 and renders the form in the browser.
- With no model and no dataset the selects and Start are disabled, and the page names the missing part. After LFM3 and the datasets were added, both lists are no longer empty.
- Typing 8,193 shows the warning; the value is not blocked up to 32,768.
- `TrainWebsite/tests/test_site_rebuild.py` is **61 passed, 4 skipped**; the four skips are D05 (no live trim), D12 (export/merge worker), D17 (dashboard) and D29 (export/quantizer). It covers the form shape, the 256k request boundary, import/copy, guarded delete, resume, recover and the error shape.
- A 2-step run through this page finished on 2026-12-12; the run record and its files are the proof. No training run was started by this notes pass. mrbubba starts every real run.
- `test_train_resume_passes_the_checkpoint_and_step_through_train_create` creates a complete `step_0000007` checkpoint, posts it through `/train/runs`, and reads the run's `config.json`: `resume_from` is the resolved path and `resume_step` is 7. A checkpoint outside `runs/` is refused with `400 resume_outside_runs`.
- `test_recover_marks_a_dead_run_failed_with_its_last_checkpoint_and_never_a_live_one` runs the real script twice. The dead run (pid 999999) becomes `failed` with step 25's checkpoint in its message and config. The live run (this test process's pid) stays `running` and the script exits 1 with `alive` in its output.
- `test_the_page_recover_route_fixes_a_job_startup_already_marked_failed` starts from a job the supervisor already marked failed while its `status.json` says running at step 31, with a complete step-25 checkpoint. `POST /train/recover` returns the run as dead and the job keeps the reason `the process is gone at step 31` and the step-25 checkpoint. The page renders first, then sends the request; the stall is not left for a person to notice.

Back to [[50 Website]].

## Open

- Export/merge, snapshot rollback and snapshot delete return `503 not_built`; the buttons are not presented as working.
- A resume is a new run with a new id; the old run's job record is never reopened. The page does not offer resume while the run is live; stop it first.
- The doctor job and the trainer-workstream seam are not built here.
- The model list has LFM3 from `F:/bubba-models/lfm3`; `/api/v2/health` reported 5 datasets on 2026-12-12, so the form has data to choose. The no-model/no-dataset state is not the current state.
