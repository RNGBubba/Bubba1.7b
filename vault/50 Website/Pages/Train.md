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
- The merge policy `finished_only`.

## Calls

`GET /api/v2/train/defaults`, `/train/runs`, `/models`, `/datasets`, `/snapshots`; `POST /api/v2/train/runs`, `/datasets/import`, `/datasets/preview`; `DELETE /datasets/{id}` and `/train/runs/{id}`.

## Tested and seen

- `/train` returns 200 and renders the form in the browser.
- With no model and no dataset the selects and Start are disabled, and the page names the missing part. After LFM3 and the datasets were added, both lists are no longer empty.
- Typing 8,193 shows the warning; the value is not blocked up to 32,768.
- `TrainWebsite/tests/test_site_rebuild.py` is **51 passed, 4 skipped**; the four skips are D05 (no live trim), D12 (export/merge worker), D17 (dashboard) and D29 (export/quantizer). It covers the form shape, the 256k request boundary, import/copy, guarded delete, run recovery and the error shape.
- A 2-step run through this page finished on 2026-12-12; the run record and its files are the proof. No training run was started by this notes pass. mrbubba starts every real run.

Back to [[50 Website]].

## Open

- Export/merge, snapshot rollback and snapshot delete return `503 not_built`; the buttons are not presented as working.
- The doctor job and the trainer-workstream seam are not built here.
- The model list has LFM3 from `F:/bubba-models/lfm3`; `/api/v2/health` reported 5 datasets on 2026-12-12, so the form has data to choose. The no-model/no-dataset state is not the current state.
